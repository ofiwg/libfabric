/*
 * Copyright (c) 2026, Amazon.com, Inc.  All rights reserved.
 *
 * This software is available to you under the BSD license
 * below:
 *
 *     Redistribution and use in source and binary forms, with or
 *     without modification, are permitted provided that the following
 *     conditions are met:
 *
 *      - Redistributions of source code must retain the above
 *        copyright notice, this list of conditions and the following
 *        disclaimer.
 *
 *      - Redistributions in binary form must reproduce the above
 *        copyright notice, this list of conditions and the following
 *        disclaimer in the documentation and/or other materials
 *        provided with the distribution.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
 * BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
 * ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
 * CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * XPU GPU Direct Async (GDA) Test
 *
 * Benchmarks GPU-initiated fabric operations through the fi_xpu API. It
 * exports EPs, the send counter, AV addresses and MR descriptors to device
 * memory, then launches CUDA kernels that call fi_xpu_send/fi_xpu_write/
 * fi_xpu_read directly from the GPU and wait on the XPU send counter, while
 * the host reads the CQs.
 *
 * The default run is bandwidth, as NCCL GIN's ginPutBW: each issuer posts
 * once a round, only the send queue bounds what is in flight, and the kernel's
 * device time is reported. --lat and --lat-local measure write latency.
 */

#include "hmem.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <getopt.h>
#include <inttypes.h>
#include <pthread.h>
#include <rdma/fi_xpu.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_cm.h>
#include <rdma/fi_endpoint.h>
#include <rdma/fi_eq.h>
#include <shared.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "efa_xpu_kernels.h"

/*
 * --eps: how many endpoints each side posts on. Endpoint 0 is the fabtests
 * one; the rest are opened alongside it, bound to the same CQs, counters and
 * AV. Issuers post on the endpoint xpu_ep_of() names, to the peer's endpoint of
 * the same index.
 */
#define XPU_MAX_EPS 16
static int gda_eps = 1;

/*
 * --tx-depth: the send queue depth to ask for, as perftest's --tx-depth and
 * NCCL's GIN tests' --gin_tx_depth. A bandwidth run keeps the queue full and
 * has no window of its own; 0 keeps the provider's default.
 */
static int gda_tx_depth;

static struct fid_ep *xpu_eps[XPU_MAX_EPS];
/* --share: the sharing mode the kernels' posts pass. */
static int gda_share = FI_XPU_SHARE_SAFE;
/*
 * A bandwidth run with --eps: each endpoint reports to a send CQ of its own,
 * which a host thread of its own drains, so the CQ reads scale with the
 * endpoints. Entry 0 is the fabtests txcq.
 */
static struct fid_cq *xpu_txcqs[XPU_MAX_EPS];
static fi_addr_t xpu_peer[XPU_MAX_EPS];

/* XPU context and exported handles */
static struct fid_xpu_ctx *xpu_ctx;
static struct fid_xpu_ep xpu_ep[XPU_MAX_EPS];
static struct fid_xpu_cntr xpu_send_cntr;

/* Device-side copies of exported handles */
static struct fid_xpu_ep *dev_xpu_ep;
static struct fid_xpu_cntr *dev_xpu_send_cntr;

/* Device-side AV address and MR descriptor */
static void *dev_av_addr;
static size_t av_addr_size;
static void *dev_mr_desc;
static size_t mr_desc_size;

/* XPU context query attributes */
static struct fi_xpu_ctx_attr xpu_ctx_attr;

/* Device-side opcode passed to the XPU kernel:
 * 0=send, 1=write, 2=writedata (write with imm), 3=read */
static int gda_op;

/*
 * Cooperative scope the kernels post at, and the block size they run with.
 * A call at a group scope is one operation for the group, so the scope
 * decides how many operations a call by the grid makes: one per thread at
 * FI_XPU_WORK_ITEM, one per warp at FI_XPU_SUBGROUP, one per block at
 * FI_XPU_WORK_GROUP (xpu_issuers()). Counters are waited on at the same
 * scope, as one wait for the group.
 */
static int gda_scope = FI_XPU_WORK_ITEM;
static int gda_threads = 1;

/*
 * --blocks: how many blocks the kernels launch. The totals are split across the
 * issuers of every block, and blocks post into the same queues concurrently -
 * which nothing in a one-block run exercises, since a block's threads can only
 * race each other.
 */
static int gda_blocks = 1;

/*
 * The issuers of the grid: what makes one operation per call, so how many
 * operations one call by the grid makes. The kernels count them the same way
 * (ft_efa_xpu_issuers()).
 */
static int xpu_issuers(void);

/*
 * The endpoint issuer @i posts on. With several blocks, block b posts on
 * endpoint b % gda_eps, a QP per block as NCCL GIN's tests have a context per
 * CTA; within one block issuer i takes endpoint i % gda_eps, so adjacent lanes
 * of a warp post to different QPs, as a proxy warp driving one channel per lane
 * does. The kernels map the same way (ft_efa_xpu_ep_of()).
 */
static int xpu_ep_of(int i)
{
	if (gda_blocks > 1)
		return (i / (xpu_issuers() / gda_blocks)) % gda_eps;
	return i % gda_eps;
}

/* The most issuers any one endpoint has. */
static int xpu_ep_issuers_max(void)
{
	int count[XPU_MAX_EPS] = { 0 }, max = 0, i;

	for (i = 0; i < xpu_issuers(); i++)
		if (++count[xpu_ep_of(i)] > max)
			max = count[xpu_ep_of(i)];
	return max;
}

static int xpu_issuers(void)
{
	switch (gda_scope) {
	case FI_XPU_SUBGROUP:
		return (gda_threads + 31) / 32 * gda_blocks;
	case FI_XPU_WORK_GROUP:
		return gda_blocks;
	default:
		return gda_threads * gda_blocks;
	}
}

/*
 * --lat: run the ping-pong kernel instead of the pipelined one. The two measure
 * different things, so they are separate runs rather than two phases of one: the
 * bandwidth path keeps a window of operations in flight, while this one has a
 * single operation outstanding and waits for the peer's reply before posting
 * again, which is what makes the round trip the thing being timed.
 */
static bool run_latency;

/*
 * --lat -o write: a ping-pong of writes, each side spinning on its buffer for
 * the peer's, as perftest's ib_write_lat. --lat-local: the client's writes
 * alone, each waited on for its own completion, as NCCL GIN's
 * ginPutLatency_ping. One thread runs either. As GIN's does, the kernel waits
 * on the XPU counter and a host thread reads the CQ to free the send queue.
 */
static bool lat_local;
/* The sequence number the last write latency pass ended at. */
static uint32_t lat_write_seq;

/*
 * The CQs are ordinary ones the host reads with fi_cq_read(), the only kind
 * the device path supports; the kernels learn of completions from the XPU
 * send counter.
 */
static bool host_cq = true;

/* A scope no build can make collective, used to check the refusal path. */
#define GDA_SCOPE_UNKNOWN 0x7fff

enum {
	LONG_OPT_SCOPE = 1000,
	LONG_OPT_THREADS,
	LONG_OPT_LAT,
	LONG_OPT_BLOCKS,
	LONG_OPT_EPS,
	LONG_OPT_TX_DEPTH,
	LONG_OPT_SHARE,
	LONG_OPT_LAT_LOCAL,
};

#define XPU_LOG(fmt, ...)						\
	do {								\
		printf("[fi_efa_xpu] " fmt "\n", ##__VA_ARGS__);	\
		fflush(stdout);						\
	} while (0)

static int create_xpu_ctx(void)
{
	int ret;
	struct fi_xpu_attr xpu_attr = {0};

	xpu_attr.iface = FI_HMEM_CUDA;
	xpu_attr.device = opts.device;
	/* ops = NULL means provider manages memory */
	xpu_attr.ops = NULL;

	ret = fi_xpu_ctx(domain, &xpu_attr, &xpu_ctx, NULL);
	if (ret) {
		FT_PRINTERR("fi_xpu_ctx", -ret);
		return ret;
	}

	ret = fi_xpu_ctx_query(xpu_ctx, &xpu_ctx_attr);
	if (ret) {
		FT_PRINTERR("fi_xpu_ctx_query", -ret);
		return ret;
	}

	av_addr_size = xpu_ctx_attr.av_addr_size;
	mr_desc_size = xpu_ctx_attr.mr_desc_size;

	FT_DEBUG("XPU ctx caps=0x%lx av_addr_size=%zu mr_desc_size=%zu\n",
		 xpu_ctx_attr.caps, av_addr_size, mr_desc_size);

	return 0;
}

static int export_ep(void)
{
	int ret, i;

	for (i = 0; i < gda_eps; i++) {
		ret = fi_ep_export_xpu(xpu_eps[i], 0, &xpu_ep[i]);
		if (ret) {
			FT_PRINTERR("fi_ep_export_xpu", -ret);
			return ret;
		}
	}

	/* Copy the exported handles to device memory, one array of them. */
	if (ft_cuda_alloc(opts.device, (void **)&dev_xpu_ep,
			  sizeof(xpu_ep[0]) * gda_eps) != FI_SUCCESS) {
		FT_ERR("cudaMalloc for xpu_ep failed\n");
		return -FI_ENOMEM;
	}
	if (ft_cuda_copy_to_hmem(opts.device, dev_xpu_ep, xpu_ep,
				 sizeof(xpu_ep[0]) * gda_eps) != FI_SUCCESS) {
		FT_ERR("cudaMemcpy for xpu_ep failed\n");
		return -FI_EIO;
	}
	if (ft_efa_xpu_set_eps(gda_eps) || ft_efa_xpu_set_share(gda_share)) {
		FT_ERR("setting the kernels' run parameters failed\n");
		return -FI_EIO;
	}

	XPU_LOG("  dev_xpu_ep=%p x %d", (void *) dev_xpu_ep, gda_eps);
	return 0;
}

static int export_cntr(void)
{
	int ret;

	ret = fi_cntr_export_xpu(txcntr, FI_XPU, &xpu_send_cntr);
	if (ret) {
		FT_PRINTERR("fi_cntr_export_xpu (send)", -ret);
		return ret;
	}

	if (ft_cuda_alloc(opts.device, (void **)&dev_xpu_send_cntr, sizeof(xpu_send_cntr)) != FI_SUCCESS) {
		FT_ERR("cudaMalloc for xpu_send_cntr failed\n");
		return -FI_ENOMEM;
	}
	if (ft_cuda_copy_to_hmem(opts.device, dev_xpu_send_cntr, &xpu_send_cntr, sizeof(xpu_send_cntr)) != FI_SUCCESS) {
		FT_ERR("cudaMemcpy for xpu_send_cntr failed\n");
		return -FI_EIO;
	}

	XPU_LOG("  dev_xpu_send_cntr=%p", (void *) dev_xpu_send_cntr);
	return 0;
}

static int export_av_addr(void)
{
	int ret, i;
	void *addr_buf;
	size_t len, total;

	/*
	 * One entry per issuer, since every issuer of a kernel passes its own
	 * target address and indexes this array with its issuer index. Each
	 * issuer targets the peer's endpoint of its own index (xpu_ep_of()).
	 */
	addr_buf = calloc(xpu_issuers(), av_addr_size);
	if (!addr_buf)
		return -FI_ENOMEM;

	for (i = 0; i < xpu_issuers(); i++) {
		len = av_addr_size;
		ret = fi_av_lookup2(av, xpu_peer[xpu_ep_of(i)],
				    (char *) addr_buf + (size_t) i * av_addr_size,
				    &len, FI_XPU, xpu_ctx);
		if (ret) {
			FT_PRINTERR("fi_av_lookup2", -ret);
			free(addr_buf);
			return ret;
		}
	}

	total = av_addr_size * (size_t) xpu_issuers();
	if (ft_cuda_alloc(opts.device, &dev_av_addr, total) != FI_SUCCESS) {
		FT_ERR("cudaMalloc for av_addr failed\n");
		free(addr_buf);
		return -FI_ENOMEM;
	}
	if (ft_cuda_copy_to_hmem(opts.device, dev_av_addr, addr_buf, total) != FI_SUCCESS) {
		FT_ERR("cudaMemcpy for av_addr failed\n");
		free(addr_buf);
		return -FI_EIO;
	}

	free(addr_buf);
	XPU_LOG("  dev_av_addr=%p size=%zu x %d", dev_av_addr, av_addr_size,
		xpu_issuers());
	return 0;
}

static int export_mr_desc(void)
{
	int ret;
	void *desc_buf;
	size_t len;

	desc_buf = calloc(1, mr_desc_size);
	if (!desc_buf)
		return -FI_ENOMEM;

	len = mr_desc_size;
	ret = fi_mr_get_xpu_desc(mr, desc_buf, &len, FI_XPU, xpu_ctx);
	if (ret) {
		FT_PRINTERR("fi_mr_get_xpu_desc", -ret);
		free(desc_buf);
		return ret;
	}

	if (ft_cuda_alloc(opts.device, &dev_mr_desc, mr_desc_size) != FI_SUCCESS) {
		FT_ERR("cudaMalloc for mr_desc failed\n");
		free(desc_buf);
		return -FI_ENOMEM;
	}
	if (ft_cuda_copy_to_hmem(opts.device, dev_mr_desc, desc_buf, mr_desc_size) != FI_SUCCESS) {
		FT_ERR("cudaMemcpy for mr_desc failed\n");
		free(desc_buf);
		return -FI_EIO;
	}

	free(desc_buf);
	XPU_LOG("  dev_mr_desc=%p size=%zu mr_key=%#lx", dev_mr_desc,
		mr_desc_size, fi_mr_key(mr));
	return 0;
}

static const char *xpu_op_str(void)
{
	switch (gda_op) {
	case 1:
		return "write";
	case 2:
		return "writedata";
	case 3:
		return "read";
	default:
		return "send";
	}
}

static const char *scope_str(int scope)
{
	switch (scope) {
	case FI_XPU_WORK_ITEM:
		return "work_item";
	case FI_XPU_SUBGROUP:
		return "subgroup";
	case FI_XPU_WORK_GROUP:
		return "work_group";
	default:
		return "unknown";
	}
}

/*
 * A value that is not a scope is refused. Check that the refusal
 * reaches the caller. Nothing is transferred, so this runs without the peer's
 * participation.
 */
static int run_scope_reject(void)
{
	cudaStream_t stream;
	int ret;

	ret = ft_cuda_stream_create((void **) &stream);
	if (ret) {
		FT_PRINTERR("ft_cuda_stream_create", -ret);
		return ret;
	}

	/* The refused calls never touch the buffer, so any length will do. */
	ret = ft_efa_xpu_run_scope_reject(dev_xpu_ep, tx_buf, 64,
				      dev_mr_desc, dev_av_addr, GDA_SCOPE_UNKNOWN,
				      stream);

	if (ret)
		FT_ERR("a value that is not a scope was not refused");
	else
		printf("a value that is not a scope is refused with -FI_EOPNOTSUPP\n");

	if (!ret) {
		ret = ft_efa_xpu_run_partition(stream);
		if (ret)
			FT_ERR("lanes were not grouped by the object they name");
		else
			printf("work item lanes batched by endpoint\n");
	}

	ft_cuda_stream_destroy((void *) stream);

	return ret;
}

/*
 * Report a pass by the device time of its kernel when it ran one, rather than
 * by the host's clock around setup, launch, the post-run check and the wait.
 */
static void xpu_use_device_time(void)
{
	uint64_t ns = ft_efa_xpu_last_run_ns();

	if (!ns)
		return;
	start.tv_sec = 0;
	start.tv_nsec = 0;
	end.tv_sec = (time_t) (ns / 1000000000);
	end.tv_nsec = (long) (ns % 1000000000);
}

/*
 * Round the iteration count to something the grid can divide.
 *
 * Every issuer of the grid makes one operation per call, so the grid walks the
 * count in steps of its issuer count: round it down to a multiple of that,
 * since a group-scope call is a collective and every issuer has to make the
 * same number of calls. Both sides round the same way, and show_perf()
 * reports what was run.
 *
 * This runs per transfer size rather than once in main(), because init_test()
 * picks an iteration count for each size.
 */
static void xpu_round_iterations(void)
{
	int round = xpu_issuers();

	if (round <= 1)
		return;

	if (opts.iterations < round)
		opts.iterations = round;
	else
		opts.iterations -= opts.iterations % round;
}

/*
 * Swap the buffer each side's RMA targets over the OOB socket. A target
 * advertises its rx_buf; for a read the initiator advertises its tx_buf, which
 * the target never uses, but the exchange is symmetric so the two sides cannot
 * disagree about who sends first.
 */
static int xpu_exchange_iov(int is_client, struct fi_rma_iov *remote_iov)
{
	struct fi_rma_iov my_iov = {
		.addr = (uintptr_t) ((is_client && gda_op == 3) ?
					     tx_buf : rx_buf),
		.key = fi_mr_key(mr),
	};
	int ret;

	if (is_client) {
		ret = ft_sock_send(oob_sock, &my_iov, sizeof(my_iov));
		if (!ret)
			ret = ft_sock_recv(oob_sock, remote_iov,
					   sizeof(*remote_iov));
	} else {
		ret = ft_sock_recv(oob_sock, remote_iov, sizeof(*remote_iov));
		if (!ret)
			ret = ft_sock_send(oob_sock, &my_iov, sizeof(my_iov));
	}

	return ret;
}

/*
 * The largest transfer the op under test can carry.
 *
 * An XPU operation is one work request, so it is bounded by what the device
 * carries in one: the MTU for a send, the RDMA limit for a write or a read.
 * efa-direct reports ep_attr->max_msg_size as the larger of the two - which is
 * what ft_use_size() bounds the size sweep by - so ask the endpoint for the
 * limit that applies to this op instead.
 */
static size_t xpu_max_op_size(void)
{
	int optname = gda_op ? FI_OPT_MAX_RMA_SIZE : FI_OPT_MAX_MSG_SIZE;
	size_t max_size;
	size_t len = sizeof(max_size);

	if (fi_getopt(&ep->fid, FI_OPT_ENDPOINT, optname, &max_size, &len))
		return fi->ep_attr->max_msg_size;

	return max_size;
}

static int xpu_pt_zero(void *dev_buf, size_t chunk);

static int xpu_host_drain(struct fid_cq *cq, int expected, bool null_ok,
			  const char *what);

/*
 * One write latency pass of @iters, the host reading the send CQ meanwhile.
 * The server of a --lat-local run writes nothing, so it has no kernel to run.
 */
static int xpu_lat_write_pass(int is_client, const struct fi_rma_iov *remote,
			      int iters, cudaStream_t stream)
{
	void *run;
	int ret = 0, fin;

	if (is_client || !lat_local) {
		ret = ft_efa_xpu_lat_write_launch(
			dev_xpu_ep, dev_av_addr, rx_buf,
			tx_buf, opts.transfer_size, dev_mr_desc, remote->addr,
			remote->key, lat_write_seq, iters, is_client,
			lat_local, dev_xpu_send_cntr, stream,
			&run);
		if (ret)
			return ret;
		if (host_cq)
			ret = xpu_host_drain(txcq, iters, false, "send queue");
		fin = ft_efa_xpu_finish(run, stream);
		if (!ret)
			ret = fin;
	}
	lat_write_seq += (uint32_t) iters;
	return ret;
}

static int run_lat_write(void)
{
	struct fi_rma_iov remote_iov = {0};
	int is_client = opts.dst_addr ? 1 : 0;
	cudaStream_t stream;
	int ret, sync_ret;

	/* The peer's writes land here; zero it before either side starts. */
	ret = xpu_pt_zero(rx_buf, opts.transfer_size);
	if (!ret)
		ret = ft_sync();
	if (!ret)
		ret = xpu_exchange_iov(is_client, &remote_iov);
	if (ret)
		return ret;

	ret = ft_cuda_stream_create((void **) &stream);
	if (ret) {
		FT_PRINTERR("ft_cuda_stream_create", -ret);
		return ret;
	}

	if (opts.warmup_iterations > 0) {
		ret = xpu_lat_write_pass(is_client, &remote_iov,
					 opts.warmup_iterations, stream);
		sync_ret = ft_sync();
		if (!ret)
			ret = sync_ret;
		if (ret)
			goto out;
	}

	ft_efa_xpu_last_run_ns();
	ft_start();
	ret = xpu_lat_write_pass(is_client, &remote_iov, opts.iterations,
				 stream);
	ft_stop();
	xpu_use_device_time();
	/* Hold a --lat-local server until the client's writes are done. */
	sync_ret = ft_sync();
	if (!ret)
		ret = sync_ret;
	if (ret) {
		FT_PRINTERR("ft_efa_xpu_run_lat_write", -ret);
		goto out;
	}

	/* A ping-pong iteration is a write each way. */
	if (is_client || !lat_local)
		show_perf(NULL, opts.transfer_size, opts.iterations, &start,
			  &end, lat_local ? 1 : 2);
out:
	ft_cuda_stream_destroy((void *) stream);
	return ret;
}

/*
 * How many bytes of one buffer the issuers have between them.
 *
 * ft_alloc_msgs() lays rx_buf and tx_buf out back to back in one allocation,
 * sized for one message per window entry. Every issuer's chunk has to fit at
 * once, so the issuers are bounded by the smaller of the two spans; the window
 * is at least one entry per issuer, which is what makes the usual sizes fit.
 */
static size_t xpu_pt_capacity(void)
{
	size_t rx_span = (size_t) (tx_buf - rx_buf);

	return MIN(rx_span, buf_size - rx_span);
}

/* Zero a check buffer, so a check that passes means the bytes arrived. */
static int xpu_pt_zero(void *dev_buf, size_t chunk)
{
	int ret;

	ret = ft_cuda_memset(opts.device, dev_buf, 0,
			     chunk * (size_t) xpu_issuers());
	if (ret)
		FT_PRINTERR("ft_cuda_memset", -ret);
	return ret;
}

/*
 * Drain @expected completions from a host CQ, failing on an error completion or
 * on a stretch with no progress at all - which is what a kernel stuck behind a
 * queue it overran, or one that never posted, looks like from here - and then
 * check that nothing more arrives.
 */
/*
 * Account for one completion's context, which the kernel encoded as its issuer
 * and its sequence among that issuer's operations, each plus one (see
 * FT_EFA_XPU_CTX() in efa_xpu_kernels.cu). Every context has to arrive exactly
 * once: one that is no post's, or one seen twice, is a context the provider
 * did not hand back as it was given. An unsolicited write with immediate data
 * completes with no context at all, which @null_ok allows.
 */
static int xpu_ctx_account(void *ctx, uint8_t *seen, int per_issuer,
			   bool null_ok, const char *what)
{
	uint64_t v = (uint64_t) (uintptr_t) ctx;
	uint64_t issuer = v >> 32, seq = v & 0xffffffffu;
	size_t idx;

	if (!ctx && null_ok)
		return 0;
	if (!issuer || issuer > (uint64_t) xpu_issuers() || !seq ||
	    seq > (uint64_t) per_issuer) {
		FT_ERR("%s: completion context %#" PRIx64 " is no post's",
		       what, v);
		return -FI_EIO;
	}
	idx = (size_t) (issuer - 1) * per_issuer + (seq - 1);
	if (seen[idx]) {
		FT_ERR("%s: completion context %#" PRIx64 " arrived twice",
		       what, v);
		return -FI_EIO;
	}
	seen[idx] = 1;
	return 0;
}

static int xpu_host_drain_share(struct fid_cq *cq, int expected, int total,
				bool null_ok, const char *what)
{
	struct fi_cq_msg_entry comp[64];
	struct fi_cq_err_entry err = {0};
	uint64_t idle_since = ft_gettime_ms();
	int per_issuer = total / xpu_issuers();
	uint8_t *seen;
	int got = 0;
	ssize_t ret;

	seen = calloc(total, 1);
	if (!seen)
		return -FI_ENOMEM;

	while (got < expected) {
		ret = fi_cq_read(cq, comp, MIN(64, expected - got));
		if (ret > 0) {
			for (ssize_t k = 0; k < ret; k++) {
				int cret = xpu_ctx_account(comp[k].op_context,
							   seen, per_issuer,
							   null_ok, what);

				if (cret) {
					free(seen);
					return cret;
				}
			}
			got += (int) ret;
			idle_since = ft_gettime_ms();
			continue;
		}
		if (ret == -FI_EAVAIL) {
			fi_cq_readerr(cq, &err, 0);
			FT_ERR("%s: error completion after %d of %d: %s", what,
			       got, expected,
			       fi_cq_strerror(cq, err.prov_errno, err.err_data,
					      NULL, 0));
			free(seen);
			return -FI_EIO;
		}
		if (ret != -FI_EAGAIN) {
			FT_PRINTERR("fi_cq_read", -ret);
			free(seen);
			return (int) ret;
		}
		if (ft_gettime_ms() - idle_since > 10000) {
			FT_ERR("%s: no completion for 10 s after %d of %d",
			       what, got, expected);
			free(seen);
			return -FI_ETIMEDOUT;
		}
	}
	free(seen);

	/* A post that made more operations than it was asked to shows here. */
	for (idle_since = ft_gettime_ms();
	     ft_gettime_ms() - idle_since < 100;) {
		ret = fi_cq_read(cq, comp, 1);
		if (ret != -FI_EAGAIN) {
			FT_ERR("%s: completion left after %d: %zd", what,
			       expected, ret);
			return -FI_EIO;
		}
	}

	return 0;
}

struct xpu_drain_arg {
	struct fid_cq *cq;
	int expected, total, ret;
};

static void *xpu_drain_thread(void *p)
{
	struct xpu_drain_arg *a = p;

	a->ret = xpu_host_drain_share(a->cq, a->expected, a->total, false,
				      "send queue");
	return NULL;
}

/*
 * Drain @expected completions from @cq, or with per-endpoint send CQs, each
 * endpoint's share from its own CQ on a thread of its own.
 */
static int xpu_host_drain(struct fid_cq *cq, int expected, bool null_ok,
			  const char *what)
{
	struct xpu_drain_arg arg[XPU_MAX_EPS];
	pthread_t tid[XPU_MAX_EPS];
	int i, ret = 0;

	if (cq != txcq || !xpu_txcqs[1])
		return xpu_host_drain_share(cq, expected, expected, null_ok,
					    what);

	for (i = 0; i < gda_eps; i++) {
		int issuers = 0;

		for (int k = 0; k < xpu_issuers(); k++)
			issuers += xpu_ep_of(k) == i;
		arg[i] = (struct xpu_drain_arg) { xpu_txcqs[i],
			expected / xpu_issuers() * issuers, expected, 0 };
		if (pthread_create(&tid[i], NULL, xpu_drain_thread, &arg[i]))
			return -FI_EOTHER;
	}
	for (i = 0; i < gda_eps; i++) {
		pthread_join(tid[i], NULL);
		if (!ret)
			ret = arg[i].ret;
	}
	return ret;
}

/*
 * One bandwidth pass of @iters at the initiator: the kernel posts in rounds,
 * bounded only by the send queue, and waits on the XPU send counter while the
 * host drains the send CQs. The kernel's device time is the transfer's.
 */
static int xpu_bw_pass(const struct fi_rma_iov *remote, int iters,
		       cudaStream_t stream)
{
	void *run;
	int ret, fin;

	ret = ft_efa_xpu_bw_launch(dev_xpu_ep, dev_xpu_send_cntr, gda_op,
				   gda_op == 3 ? rx_buf : tx_buf,
				   opts.transfer_size, dev_mr_desc, dev_av_addr,
				   av_addr_size, remote->addr, remote->key,
				   iters, gda_scope, gda_threads, gda_blocks,
				   stream, &run);
	if (ret)
		return ret;
	if (host_cq)
		ret = xpu_host_drain(txcq, iters, false, "send queue");
	fin = ft_efa_xpu_finish(run, stream);
	return ret ? ret : fin;
}

/*
 * The bandwidth run: -w warmup rounds of every issuer, then the timed pass.
 * At the target, a send takes a receive, which a kernel there posts as the
 * host drains the receive CQ and so frees room; a write with immediate data
 * lands as an unsolicited write recv, which takes none, so the host only
 * drains it; a write or a read is silent.
 */
static int run_bw(void)
{
	struct fi_rma_iov remote_iov = {0};
	int is_client = opts.dst_addr ? 1 : 0;
	cudaStream_t stream;
	void *run = NULL;
	int warm, ret, fin;

	ret = ft_sync();
	if (!ret && gda_op != 0)
		ret = xpu_exchange_iov(is_client, &remote_iov);
	if (ret)
		return ret;

	ret = ft_cuda_stream_create((void **) &stream);
	if (ret)
		return ret;

	xpu_round_iterations();
	warm = opts.warmup_iterations * xpu_issuers();

	if (!is_client) {
		if (gda_op == 0) {
			ret = ft_efa_xpu_recv_launch(dev_xpu_ep, rx_buf,
						     opts.transfer_size,
						     dev_mr_desc,
						     warm + opts.iterations,
						     gda_scope, gda_threads,
						     gda_blocks, stream, &run);
			if (ret)
				goto out;
		}
		/* The receives are being posted: let the initiator start. */
		ret = ft_sync();
		if (!ret && (gda_op == 0 || gda_op == 2))
			ret = xpu_host_drain(rxcq, warm + opts.iterations,
					     gda_op == 2, "receive queue");
		/* A kernel still waiting for room would never finish. */
		if (!ret && run)
			ret = ft_efa_xpu_finish(run, stream);
		/* A write or a read is silent here: wait for the pass's end. */
		if (!ret && (gda_op == 1 || gda_op == 3))
			ret = ft_sync();
		goto out;
	}

	ret = ft_sync();
	if (!ret && warm > 0)
		ret = xpu_bw_pass(&remote_iov, warm, stream);
	if (ret)
		goto out;

	ft_efa_xpu_last_run_ns();
	ft_start();
	ret = xpu_bw_pass(&remote_iov, opts.iterations, stream);
	ft_stop();
	xpu_use_device_time();

	if (gda_op == 1 || gda_op == 3) {
		fin = ft_sync();
		if (!ret)
			ret = fin;
	}
	if (!ret)
		show_perf(NULL, opts.transfer_size, opts.iterations, &start,
			  &end, 1);
out:
	ft_cuda_stream_destroy((void *) stream);
	return ret;
}

/* Whether the target posts receives: a write with immediate takes none. */
static bool xpu_posts_receives(void)
{
	return gda_op == 0;
}

static int xpu_run_one(void)
{
	if (run_latency && gda_op == 1)
		return run_lat_write();
	if (host_cq)
		return run_bw();
	return -FI_ENOSYS;
}

/*
 * Split a queue depth across the endpoints of the run, and size the CQ they
 * share to match.
 *
 * A CQ has to hold the completions of every queue bound to it (fi_efa(7)),
 * and the posts of one endpoint wait only for its own queue, so N endpoints
 * can fill N queues' worth of a CQ nobody has read yet. Rather than grow the
 * CQ N times - past what the device can create, which libfabric does not
 * report - each endpoint gets an Nth of the depth one endpoint would have,
 * rounded down to a power of two, and the CQ is that depth times N rounded up
 * to a power of two: never more than the CQ one endpoint would have had.
 */
static size_t xpu_split_depth(size_t depth)
{
	size_t share = depth / (size_t) gda_eps, pow = 1;

	while (pow * 2 <= share)
		pow *= 2;
	return share ? pow : 1;
}

static int xpu_open_cq(struct fi_cq_attr *attr, size_t *depth,
		       struct fid_cq **cq)
{
	size_t need;

	*depth = xpu_split_depth(*depth);
	need = *depth * (size_t) gda_eps;
	for (attr->size = 1; attr->size < need; attr->size *= 2)
		;
	return fi_cq_open(domain, attr, cq, NULL);
}

/*
 * Bind @e to the AV, the CQs and the counters, and enable it. Every endpoint of
 * the run is bound to the same ones, so the host's completion reads and the
 * kernels' counter waits see every endpoint's operations.
 */
static int xpu_bind_enable(struct fid_ep *e, int idx)
{
	struct fid_cq *tx = xpu_txcqs[idx] ? xpu_txcqs[idx] : txcq;
	int ret;

	ret = fi_ep_bind(e, &av->fid, 0);
	if (ret) {
		FT_PRINTERR("fi_ep_bind(av)", -ret);
		return ret;
	}
	/*
	 * Plain FI_TRANSMIT / FI_RECV, not selective completion: the XPU data
	 * path completes every operation it posts, which is what the kernels
	 * count on, and an XPU endpoint refuses the flag for exactly that
	 * reason.
	 */
	ret = fi_ep_bind(e, &tx->fid, FI_TRANSMIT);
	if (ret) {
		FT_PRINTERR("fi_ep_bind(txcq)", -ret);
		return ret;
	}
	ret = fi_ep_bind(e, &rxcq->fid, FI_RECV);
	if (ret) {
		FT_PRINTERR("fi_ep_bind(rxcq)", -ret);
		return ret;
	}
	ret = fi_ep_bind(e, &txcntr->fid, FI_SEND | FI_WRITE | FI_READ);
	if (ret) {
		FT_PRINTERR("fi_ep_bind(txcntr)", -ret);
		return ret;
	}
	ret = fi_enable(e);
	if (ret)
		FT_PRINTERR("fi_enable", -ret);
	return ret;
}

/*
 * Open endpoints 1..gda_eps-1 alongside the fabtests one, then trade their
 * addresses with the peer over the OOB socket and insert the peer's, so that
 * xpu_peer[i] is the peer's endpoint i. Endpoint 0's peer is remote_fi_addr,
 * which ft_init_av_dst_addr() set up. Both sides send their addresses before
 * reading the peer's; a few hundred bytes fit in the socket buffer.
 */
static int xpu_open_extra_eps(void)
{
	char names[XPU_MAX_EPS][FT_MAX_CTRL_MSG];
	char peer[XPU_MAX_EPS][FT_MAX_CTRL_MSG];
	size_t len;
	int ret, i;

	xpu_peer[0] = remote_fi_addr;
	for (i = 1; i < gda_eps; i++) {
		ret = fi_endpoint2(domain, fi, &xpu_eps[i], FI_XPU, NULL);
		if (ret) {
			FT_PRINTERR("fi_endpoint2", -ret);
			return ret;
		}
		ret = xpu_bind_enable(xpu_eps[i], i);
		if (ret)
			return ret;
		memset(names[i], 0, sizeof(names[i]));
		len = sizeof(names[i]);
		ret = fi_getname(&xpu_eps[i]->fid, names[i], &len);
		if (ret) {
			FT_PRINTERR("fi_getname", -ret);
			return ret;
		}
	}

	for (i = 1; i < gda_eps; i++) {
		ret = ft_sock_send(oob_sock, names[i], FT_MAX_CTRL_MSG);
		if (ret)
			return ret;
	}
	for (i = 1; i < gda_eps; i++) {
		ret = ft_sock_recv(oob_sock, peer[i], FT_MAX_CTRL_MSG);
		if (ret)
			return ret;
		ret = fi_av_insert(av, peer[i], 1, &xpu_peer[i], 0, NULL);
		if (ret != 1) {
			FT_PRINTERR("fi_av_insert", ret < 0 ? -ret : -FI_EINVAL);
			return ret < 0 ? ret : -FI_EINVAL;
		}
	}

	XPU_LOG("  %d endpoints per side", gda_eps);
	return 0;
}

/* Close endpoints 1..gda_eps-1; endpoint 0 is the fabtests one. */
static void xpu_close_extra_eps(void)
{
	int i;

	for (i = 1; i < gda_eps; i++)
		if (xpu_eps[i])
			fi_close(&xpu_eps[i]->fid);
	for (i = 1; i < gda_eps; i++)
		if (xpu_txcqs[i])
			fi_close(&xpu_txcqs[i]->fid);
}

int main(int argc, char **argv)
{
	int op, ret, i, cleanup_ret;
	size_t max_op_size;

	opts = INIT_OPTS;
	opts.options |= FT_OPT_OOB_SYNC;
	opts.iface = FI_HMEM_CUDA;
	/* Register the data MR ourselves (device-only), like fi_acc. */
	opts.options |= FT_OPT_SKIP_REG_MR;

	timeout = 5;

	hints = fi_allocinfo();
	if (!hints)
		return EXIT_FAILURE;

	while ((op = getopt_long(argc, argv,
			    "hW:" ADDR_OPTS INFO_OPTS CS_OPTS API_OPTS,
			    (struct option[]){
				{"scope", required_argument, NULL,
				 LONG_OPT_SCOPE},
				{"threads", required_argument, NULL,
				 LONG_OPT_THREADS},
				{"lat", no_argument, NULL, LONG_OPT_LAT},
				{"blocks", required_argument, NULL,
				 LONG_OPT_BLOCKS},
				{"eps", required_argument, NULL,
				 LONG_OPT_EPS},
				{"tx-depth", required_argument, NULL,
				 LONG_OPT_TX_DEPTH},
				{"share", required_argument, NULL,
				 LONG_OPT_SHARE},
				{"lat-local", no_argument, NULL,
				 LONG_OPT_LAT_LOCAL},
				{0, 0, 0, 0}
			    }, NULL)) != -1) {
		switch (op) {
		case LONG_OPT_SCOPE:
			if (!strcasecmp(optarg, "work_item"))
				gda_scope = FI_XPU_WORK_ITEM;
			else if (!strcasecmp(optarg, "subgroup"))
				gda_scope = FI_XPU_SUBGROUP;
			else if (!strcasecmp(optarg, "work_group"))
				gda_scope = FI_XPU_WORK_GROUP;
			else if (!strcasecmp(optarg, "unknown"))
				gda_scope = GDA_SCOPE_UNKNOWN;
			else {
				FT_ERR("unknown scope '%s'", optarg);
				return EXIT_FAILURE;
			}
			break;
		case LONG_OPT_THREADS:
			gda_threads = atoi(optarg);
			break;
		case LONG_OPT_LAT:
			run_latency = true;
			break;
		case LONG_OPT_BLOCKS:
			gda_blocks = atoi(optarg);
			break;
		case LONG_OPT_EPS:
			gda_eps = atoi(optarg);
			break;
		case LONG_OPT_TX_DEPTH:
			gda_tx_depth = atoi(optarg);
			break;
		case LONG_OPT_LAT_LOCAL:
			run_latency = true;
			lat_local = true;
			break;
		case LONG_OPT_SHARE:
			if (!strcasecmp(optarg, "safe"))
				gda_share = FI_XPU_SHARE_SAFE;
			else if (!strcasecmp(optarg, "group"))
				gda_share = FI_XPU_SHARE_GROUP;
			else if (!strcasecmp(optarg, "single"))
				gda_share = FI_XPU_SHARE_SINGLE;
			else {
				FT_ERR("unknown sharing mode '%s'", optarg);
				return EXIT_FAILURE;
			}
			break;
		case 'o':
			/*
			 * Determine the device-side opcode directly from the
			 * -o string (like fi_acc), since opts.rma_op defaults
			 * to FT_RMA_WRITE and "msg" would not reset it.
			 */
			if (!strcasecmp(optarg, "write"))
				gda_op = 1;
			else if (!strcasecmp(optarg, "writedata"))
				gda_op = 2;
			else if (!strcasecmp(optarg, "read"))
				gda_op = 3;
			else
				gda_op = 0; /* msg / send */
			/* Also let the standard parser set hints->caps etc. */
			ret = ft_parse_api_opts(op, optarg, hints, &opts);
			if (ret)
				return ret;
			break;
		default:
			ft_parse_addr_opts(op, optarg, &opts);
			ft_parseinfo(op, optarg, hints, &opts);
			ft_parsecsopts(op, optarg, &opts);
			ret = ft_parse_api_opts(op, optarg, hints, &opts);
			if (ret)
				return ret;
			break;
		case 'W':
			opts.window_size = atoi(optarg);
			break;
		case '?':
		case 'h':
			ft_usage(argv[0], "XPU GPU Direct Async benchmark: "
				 "bandwidth by default");
			FT_PRINT_OPTS_USAGE("-o <op>",
				"op: msg, write, writedata (lands as an "
				"unsolicited write recv), read\n");
			FT_PRINT_OPTS_USAGE("-W <window>",
				"in-flight WQE / tx-rx depth (default 64)");
			FT_PRINT_OPTS_USAGE("--scope <scope>",
				"cooperative scope the kernel posts at; a call "
				"makes one operation per thread at work_item "
				"(default), per warp at subgroup, per block at "
				"work_group; unknown checks the refusal");
			FT_PRINT_OPTS_USAGE("--lat",
				"ping-pong latency instead of bandwidth; one "
				"operation in flight, -o write on one work "
				"item spinning on the written data");
			FT_PRINT_OPTS_USAGE("--threads <n>",
				"threads per block; iterations and window size "
				"are split between the issuers of the scope "
				"(default 1)");
			FT_PRINT_OPTS_USAGE("--blocks <n>",
				"blocks per kernel launch; the split is across "
				"the issuers of every block, and the blocks "
				"post into the same queues (default 1)");
			FT_PRINT_OPTS_USAGE("--tx-depth <n>",
				"send queue depth; a bandwidth run keeps it "
				"full (default: the provider's)");
			FT_PRINT_OPTS_USAGE("--lat-local",
				"write latency to local completion, one write "
				"at a time (-o write, one work item)");
			FT_PRINT_OPTS_USAGE("--share <mode>",
				"sharing mode of the posts: safe (default), "
				"group (each endpoint posted on by one block) "
				"or single (one work item per endpoint)");
			FT_PRINT_OPTS_USAGE("--eps <n>",
				"endpoints per side; issuer i posts on endpoint "
				"i % n to the peer's endpoint i % n, so adjacent "
				"work item lanes post to different QPs (default 1)");
			return EXIT_FAILURE;
		}
	}

	if (optind < argc)
		opts.dst_addr = argv[optind];

	if (gda_threads < 1 || gda_threads > 1024) {
		FT_ERR("--threads must be between 1 and 1024");
		return EXIT_FAILURE;
	}
	if (gda_blocks < 1 || gda_blocks > 1024) {
		FT_ERR("--blocks must be between 1 and 1024");
		return EXIT_FAILURE;
	}
	if (gda_eps < 1 || gda_eps > XPU_MAX_EPS) {
		FT_ERR("--eps must be between 1 and %d", XPU_MAX_EPS);
		return EXIT_FAILURE;
	}
	/* Block b posts on endpoint b % gda_eps (xpu_ep_of()). */
	if (gda_share == FI_XPU_SHARE_GROUP && gda_blocks > gda_eps) {
		FT_ERR("--share group needs an endpoint per block");
		return EXIT_FAILURE;
	}
	if (gda_share == FI_XPU_SHARE_SINGLE &&
	    (gda_scope != FI_XPU_WORK_ITEM || xpu_ep_issuers_max() > 1)) {
		FT_ERR("--share single needs work_item scope and an endpoint "
		       "per thread");
		return EXIT_FAILURE;
	}

	/*
	 * Receives are posted ahead, -W of them shared across the grid's
	 * issuers, so each issuer needs a share of the window: at the target of
	 * a send. The iteration count is rounded by issuers too, but per run,
	 * because init_test() picks one per transfer size.
	 */
	if (xpu_posts_receives() && xpu_issuers() > 1) {
		int round = xpu_issuers();
		int window = opts.window_size - opts.window_size % round;

		if (!window) {
			FT_ERR("%d blocks of %d threads at %s need a window "
			       "(-W) of at least %d entries", gda_blocks,
			       gda_threads, scope_str(gda_scope), round);
			return EXIT_FAILURE;
		}
		if (window != opts.window_size)
			FT_WARN("window rounded down to %d for %d issuers in "
				"the grid", window, round);
		opts.window_size = window;
	}

	/* A writedata target takes no receives: unsolicited write recv. */
	if (gda_op == 2)
		allow_rx_cq_data = false;

	/* Latency runs over writes the peer spins on. */
	if (run_latency && gda_op != 1) {
		FT_ERR("--lat runs over -o write");
		return EXIT_FAILURE;
	}
	if (run_latency && (lat_local || gda_op == 1) &&
	    (gda_op != 1 || xpu_issuers() != 1 ||
	     gda_scope != FI_XPU_WORK_ITEM)) {
		FT_ERR("write latency runs -o write on one work item");
		return EXIT_FAILURE;
	}
	/*
	 * The bandwidth path is the default; FT_OPT_BW is what makes init_test()
	 * pick an iteration count for a windowed run and show_perf() report
	 * bandwidth. The latency path wants neither.
	 */
	if (!run_latency)
		opts.options |= FT_OPT_BW;

	hints->ep_attr->type = FI_EP_RDM;
	hints->caps |= FI_MSG | FI_RMA | FI_HMEM | FI_XPU;
	hints->domain_attr->mr_mode = FI_MR_ALLOCATED | FI_MR_LOCAL |
				      FI_MR_VIRT_ADDR | FI_MR_PROV_KEY |
				      FI_MR_HMEM | FI_MR_XPU_DESC;
	hints->mode |= FI_CONTEXT | FI_CONTEXT2;
	if (gda_tx_depth)
		hints->tx_attr->size = (size_t) gda_tx_depth;

	/*
	 * FI_XPU is only offered from API 2.7 on, which is the first version
	 * that can state an efa-direct endpoint requiring no FI_CONTEXT2 and
	 * offering no inject. (2.5 is separately the floor for hw counters: the
	 * provider only negotiates max_cntr_value down to the NIC limit
	 * from there, and below it counter creation is refused.)
	 */
	ft_fiversion = FI_VERSION(2, 7);

	XPU_LOG("step 1: ft_init + ft_init_oob");
	ret = ft_init();
	if (ret) {
		FT_PRINTERR("ft_init", -ret);
		return ret;
	}
	ret = ft_init_oob();
	if (ret) {
		FT_PRINTERR("ft_init_oob", -ret);
		return ret;
	}

	XPU_LOG("step 2: ft_getinfo (API %u.%u)",
		FI_MAJOR(ft_fiversion), FI_MINOR(ft_fiversion));
	ret = ft_getinfo(hints, &fi);
	if (ret) {
		FT_PRINTERR("ft_getinfo", -ret);
		return ret;
	}
	XPU_LOG("  fabric=%s domain=%s", fi->fabric_attr->name,
		fi->domain_attr->name);
	XPU_LOG("  max_cntr_value=%#lx max_err_cntr_value=%#lx",
		fi->domain_attr->max_cntr_value,
		fi->domain_attr->max_err_cntr_value);

	if (fi->domain_attr->max_cntr_value == UINT64_MAX) {
		FT_ERR("device does not support hw counters "
		       "(max_cntr_value not negotiated)");
		ret = -FI_ENOSYS;
		goto out;
	}

	XPU_LOG("step 3: ft_open_fabric_res (fabric/eq/domain)");
	ret = ft_open_fabric_res();
	if (ret)
		goto out;

	/* Create XPU context */
	XPU_LOG("step 4: fi_xpu_ctx (iface=%d device=%" PRIu64 ")",
		FI_HMEM_CUDA, opts.device);
	ret = create_xpu_ctx();
	if (ret)
		goto out;
	XPU_LOG("  xpu_ctx=%p av_addr_size=%zu mr_desc_size=%zu",
		(void *) xpu_ctx, av_addr_size, mr_desc_size);

	/* Create the CQs, read on the host. */
	XPU_LOG("step 5: fi_cq_open tx/rx");
	cq_attr.format = FI_CQ_FORMAT_MSG;
	cq_attr.wait_obj = FI_WAIT_NONE;

	ret = xpu_open_cq(&cq_attr, &fi->tx_attr->size, &txcq);
	if (ret) {
		FT_PRINTERR("fi_cq_open (tx)", -ret);
		goto out;
	}
	XPU_LOG("  txcq=%p size=%zu, tx depth %zu", (void *) txcq,
		cq_attr.size, fi->tx_attr->size);

	ret = xpu_open_cq(&cq_attr, &fi->rx_attr->size, &rxcq);
	if (ret) {
		FT_PRINTERR("fi_cq_open (rx)", -ret);
		goto out;
	}
	XPU_LOG("  rxcq=%p size=%zu, rx depth %zu", (void *) rxcq,
		cq_attr.size, fi->rx_attr->size);

	if (!run_latency && gda_eps > 1) {
		xpu_txcqs[0] = txcq;
		for (i = 1; i < gda_eps; i++) {
			ret = fi_cq_open(domain, &cq_attr, &xpu_txcqs[i], NULL);
			if (ret) {
				FT_PRINTERR("fi_cq_open (tx, per endpoint)",
					    -ret);
				goto out;
			}
		}
		XPU_LOG("  %d send CQs, one per endpoint", gda_eps);
	}

	/*
	 * The receiver posts the whole window up front, so it must fit the
	 * queues it is spread over: with --eps the depths were split, so cap the
	 * window at their total, in whole rounds of the grid's issuers.
	 */
	if (xpu_posts_receives()) {
		/* Each issuer keeps W / issuers; its endpoint holds all of them. */
		size_t fit = MIN(fi->tx_attr->size, fi->rx_attr->size) *
			     (size_t) xpu_issuers() / (size_t) xpu_ep_issuers_max();
		int round = xpu_issuers();

		if ((size_t) opts.window_size > fit) {
			int window = (int) fit - (int) fit % round;

			if (!window) {
				FT_ERR("%d endpoints leave room for %zu "
				       "operations in flight, fewer than the "
				       "%d issuers", gda_eps, fit, round);
				ret = -FI_EINVAL;
				goto out;
			}
			XPU_LOG("  window %d capped to %d, what %d endpoints' "
				"queues hold", opts.window_size, window,
				gda_eps);
			opts.window_size = window;
		}
	}

	/* The send counter the kernels wait on. */
	{
		struct fi_cntr_attr cntr_attr = {0};
		cntr_attr.events = FI_CNTR_EVENTS_COMP;
		cntr_attr.wait_obj = FI_WAIT_NONE;
		cntr_attr.flags = FI_XPU;
		cntr_attr.xpu_ctx = xpu_ctx;

		XPU_LOG("step 6: fi_cntr_open tx (FI_XPU, hw cntr in device HBM)");
		ret = fi_cntr_open(domain, &cntr_attr, &txcntr, NULL);
		if (ret) {
			FT_PRINTERR("fi_cntr_open (tx)", -ret);
			goto out;
		}
		XPU_LOG("  txcntr=%p", (void *) txcntr);
	}

	/* Open AV. */
	XPU_LOG("step 7: fi_av_open");
	if (fi->domain_attr->av_type != FI_AV_UNSPEC)
		av_attr.type = fi->domain_attr->av_type;
	av_attr.count = opts.av_size;
	ret = fi_av_open(domain, &av_attr, &av, NULL);
	if (ret) {
		FT_PRINTERR("fi_av_open", -ret);
		goto out;
	}

	/* Endpoint with xpu_ctx set on ep_attr for later fi_ep_export_xpu(). */
	XPU_LOG("step 8: fi_endpoint2 FI_XPU (ep_attr->xpu_ctx=%p)",
		(void *) xpu_ctx);
	fi->ep_attr->xpu_ctx = xpu_ctx;
	ret = fi_endpoint2(domain, fi, &ep, FI_XPU, NULL);
	if (ret) {
		FT_PRINTERR("fi_endpoint2", -ret);
		goto out;
	}

	/* Bind av/cq/cntr + enable (no initial recv posted). */
	XPU_LOG("step 9: bind av/cq/cntr + fi_enable");
	ret = xpu_bind_enable(ep, 0);
	if (ret)
		goto out;
	xpu_eps[0] = ep;

	/* Allocate buffers only (device memory); we register the MR below. */
	XPU_LOG("step 10: ft_alloc_msgs (buffers only, MR registered separately)");
	opts.options |= FT_OPT_SKIP_REG_MR;
	ret = ft_alloc_msgs();
	if (ret)
		goto out;

	/*
	 * Register the data MR ourselves (device-only), mirroring fi_acc. The
	 * XPU descriptor is obtained later via fi_mr_get_xpu_desc() (the new-API
	 * equivalent of fi_acc's mr export) — the only difference from fi_acc.
	 */
	XPU_LOG("step 10b: fi_mr_regattr (FI_HMEM_DEVICE_ONLY)");
	{
		struct iovec iov = {
			.iov_base = rx_buf,
			.iov_len = buf_size,
		};
		struct fi_mr_attr mr_attr = {
			.mr_iov = &iov,
			.iov_count = 1,
			.access = ft_info_to_mr_access(fi),
			.requested_key = FT_MR_KEY,
			.iface = opts.iface,
		};
		mr_attr.device.cuda = opts.device;

		ret = fi_mr_regattr(domain, &mr_attr, FI_HMEM_DEVICE_ONLY, &mr);
		if (ret) {
			FT_PRINTERR("fi_mr_regattr", -ret);
			goto out;
		}
		mr_desc = fi_mr_desc(mr);
		XPU_LOG("  mr=%p key=%#lx", (void *) mr, fi_mr_key(mr));
	}

	XPU_LOG("step 11: ft_init_av_dst_addr (address exchange)");
	ret = ft_init_av_dst_addr(av, ep, &remote_fi_addr);
	if (ret)
		goto out;
	XPU_LOG("  peer inserted, remote_fi_addr=%#lx", remote_fi_addr);

	if (gda_eps > 1) {
		XPU_LOG("step 11b: open %d more endpoints and trade addresses",
			gda_eps - 1);
		ret = xpu_open_extra_eps();
		if (ret)
			goto out;
	}

	/* Export XPU handles */
	XPU_LOG("step 12a: export EP to device handle");
	ret = export_ep();
	if (ret)
		goto out;

	XPU_LOG("step 12c: export the send CNTR to a device handle");
	ret = export_cntr();
	if (ret)
		goto out;

	XPU_LOG("step 12d: export AV address to device handle");
	ret = export_av_addr();
	if (ret)
		goto out;

	XPU_LOG("step 12e: export MR descriptor to device handle");
	ret = export_mr_desc();
	if (ret)
		goto out;

	printf("EFA XPU GPU Direct Async Test\n");
	printf("  Operation: %s\n", xpu_op_str());
	printf("  Mode: %s\n", run_latency ? "latency" : "bandwidth");
	printf("  Completions read on: %s\n", host_cq ? "host" : "device");
	printf("  Scope: %s, threads/block: %d, blocks: %d\n",
	       scope_str(gda_scope), gda_threads, gda_blocks);
	if (run_latency && xpu_issuers() > 1)
		printf("  Latency is per call: %d messages in flight per call, "
		       "bytes are all of them\n", xpu_issuers());
	fflush(stdout);

	XPU_LOG("step 13: launch GPU kernel (iters=%d)", opts.iterations);

	/*
	 * A value that is not a scope has no data path to run, so the only
	 * thing to check is that asking for it fails.
	 */
	if (gda_scope == GDA_SCOPE_UNKNOWN) {
		ret = run_scope_reject();
		goto out;
	}

	/* Run the test */
	max_op_size = xpu_max_op_size();
	if (opts.options & FT_OPT_SIZE && opts.transfer_size > max_op_size) {
		FT_ERR("transfer size %zu is larger than the %zu this op can "
		       "carry in one work request", opts.transfer_size,
		       max_op_size);
		ret = -FI_EMSGSIZE;
		goto out;
	}
	if (!(opts.options & FT_OPT_SIZE)) {
		for (i = 0; i < TEST_CNT; i++) {
			if (!ft_use_size(i, opts.sizes_enabled))
				continue;
			if (test_size[i].size > max_op_size)
				continue;
			/*
			 * Every issuer has a chunk of the buffers to itself, so
			 * a size that does not leave room for all of them is
			 * skipped rather than run short.
			 */
			if (test_size[i].size * (size_t) xpu_issuers() >
			    xpu_pt_capacity())
				continue;
			opts.transfer_size = test_size[i].size;
			init_test(&opts, test_name, sizeof(test_name));
			ret = xpu_run_one();
			if (ret)
				break;
		}
	} else {
		if (opts.transfer_size * (size_t) xpu_issuers() >
		    xpu_pt_capacity()) {
			FT_ERR("%d issuers of %zu bytes need %zu bytes of "
			       "buffer, more than the %zu allocated; raise the "
			       "window (-W) or lower the size",
			       xpu_issuers(), opts.transfer_size,
			       opts.transfer_size * (size_t) xpu_issuers(),
			       xpu_pt_capacity());
			ret = -FI_EMSGSIZE;
			goto out;
		}
		init_test(&opts, test_name, sizeof(test_name));
		ret = xpu_run_one();
	}

out:
	/*
	 * The endpoints, CQs and counters were opened with the XPU context, so
	 * they close first, in ft_close_fids() order; the context then closes
	 * before ft_free_res() takes the domain.
	 */
	xpu_close_extra_eps();
	FT_CLOSE_FID(ep);
	FT_CLOSE_FID(rxcq);
	FT_CLOSE_FID(txcq);
	FT_CLOSE_FID(txcntr);
	FT_CLOSE_FID_RET(xpu_ctx, cleanup_ret);
	if (!ret)
		ret = cleanup_ret;
	cleanup_ret = ft_free_res();
	return ft_exit_code(ret ? ret : cleanup_ret);
}
