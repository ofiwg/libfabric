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
 * XPU device post test
 *
 * Exports an endpoint, AV addresses and MR descriptors to the GPU and launches
 * a kernel that posts sends, writes or reads with fi_xpu_send()/fi_xpu_write()/
 * fi_xpu_read(), and receives with fi_xpu_recv(), while the host reads the
 * completions with fi_cq_read(). A run posts many times the queue depth, so the
 * kernel keeps up only if a post to a full queue is refused with -FI_EAGAIN
 * until the host's reads free room.
 */

#include "hmem.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <getopt.h>
#include <inttypes.h>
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
 * --eps: endpoints per side. Endpoint 0 is the fabtests one; the rest are
 * opened alongside it on the same CQs and AV. Issuers post on the endpoint
 * xpu_ep_of() names, to the peer's endpoint of the same index.
 */
#define XPU_MAX_EPS 16
static int gda_eps = 1;
static struct fid_ep *xpu_eps[XPU_MAX_EPS];
static fi_addr_t xpu_peer[XPU_MAX_EPS];

/* --tx-depth: the send queue depth to ask for; 0 keeps the provider's. */
static int gda_tx_depth;

static struct fid_xpu_ctx *xpu_ctx;
static struct fi_xpu_ctx_attr xpu_ctx_attr;
static struct fid_xpu_ep xpu_ep[XPU_MAX_EPS];

/* Device-side copies of what the kernel takes. */
static struct fid_xpu_ep *dev_xpu_ep;
static void *dev_av_addr;
static size_t av_addr_size;
static void *dev_mr_desc;
static size_t mr_desc_size;

/* FT_EFA_XPU_OP_*, from -o. */
static int gda_op = FT_EFA_XPU_OP_SEND;

/*
 * The scope the kernel posts at and its launch shape. A call at a group scope
 * is one operation for the group, so a call by the grid makes one operation
 * per thread at FI_XPU_WORK_ITEM, per warp at FI_XPU_SUBGROUP and per block at
 * FI_XPU_WORK_GROUP (xpu_issuers()). --blocks posts into the same queues from
 * several blocks at once.
 */
static int gda_scope = FI_XPU_WORK_ITEM;
static int gda_threads = 1;
static int gda_blocks = 1;

/* The issuers of the grid; the kernel counts them the same way. */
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
 * The endpoint issuer @i posts on: block b on endpoint b % gda_eps with
 * several blocks, else issuer i on i % gda_eps, so adjacent lanes of a warp
 * post to different QPs. The kernel maps the same way.
 */
static int xpu_ep_of(int i)
{
	if (gda_blocks > 1)
		return (i / (xpu_issuers() / gda_blocks)) % gda_eps;
	return i % gda_eps;
}

/* A value that is not a scope, to check the refusal. */
#define GDA_SCOPE_UNKNOWN 0x7fff

enum {
	LONG_OPT_SCOPE = 1000,
	LONG_OPT_THREADS,
	LONG_OPT_BLOCKS,
	LONG_OPT_EPS,
	LONG_OPT_TX_DEPTH,
};

#define XPU_LOG(fmt, ...)						\
	do {								\
		printf("[fi_efa_xpu] " fmt "\n", ##__VA_ARGS__);	\
		fflush(stdout);						\
	} while (0)

static int create_xpu_ctx(void)
{
	struct fi_xpu_attr xpu_attr = {
		.iface = FI_HMEM_CUDA,
		.device = opts.device,
	};
	int ret;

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
	if (!(xpu_ctx_attr.caps & FI_XPU_CAP_EP)) {
		FT_ERR("the XPU context has no device endpoint calls "
		       "(caps %#" PRIx64 ")", xpu_ctx_attr.caps);
		return -FI_ENOSYS;
	}

	av_addr_size = xpu_ctx_attr.av_addr_size;
	mr_desc_size = xpu_ctx_attr.mr_desc_size;
	XPU_LOG("  xpu_ctx caps=%#" PRIx64 " av_addr_size=%zu mr_desc_size=%zu",
		xpu_ctx_attr.caps, av_addr_size, mr_desc_size);
	return 0;
}

/* Copy @len bytes at @src to new device memory in @dst. */
static int xpu_to_device(void **dst, const void *src, size_t len,
			 const char *what)
{
	if (ft_cuda_alloc(opts.device, dst, len) != FI_SUCCESS) {
		FT_ERR("cudaMalloc for %s failed", what);
		return -FI_ENOMEM;
	}
	if (ft_cuda_copy_to_hmem(opts.device, *dst, src, len) != FI_SUCCESS) {
		FT_ERR("cudaMemcpy for %s failed", what);
		return -FI_EIO;
	}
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

	ret = xpu_to_device((void **) &dev_xpu_ep, xpu_ep,
			    sizeof(xpu_ep[0]) * gda_eps, "xpu_ep");
	if (ret)
		return ret;
	if (ft_efa_xpu_set_eps(gda_eps)) {
		FT_ERR("ft_efa_xpu_set_eps failed");
		return -FI_EIO;
	}
	return 0;
}

/*
 * One address per issuer, each the peer's endpoint of its issuer's own index
 * (xpu_ep_of()), which the kernel indexes by issuer.
 */
static int export_av_addr(void)
{
	size_t total = av_addr_size * (size_t) xpu_issuers(), len;
	char *addr_buf;
	int ret = 0, i;

	addr_buf = calloc(xpu_issuers(), av_addr_size);
	if (!addr_buf)
		return -FI_ENOMEM;

	for (i = 0; i < xpu_issuers() && !ret; i++) {
		len = av_addr_size;
		ret = fi_av_lookup2(av, xpu_peer[xpu_ep_of(i)],
				    addr_buf + (size_t) i * av_addr_size, &len,
				    FI_XPU, xpu_ctx);
		if (ret)
			FT_PRINTERR("fi_av_lookup2", -ret);
	}
	if (!ret)
		ret = xpu_to_device(&dev_av_addr, addr_buf, total, "av_addr");
	free(addr_buf);
	return ret;
}

static int export_mr_desc(void)
{
	size_t len = mr_desc_size;
	void *desc_buf;
	int ret;

	desc_buf = calloc(1, mr_desc_size);
	if (!desc_buf)
		return -FI_ENOMEM;

	ret = fi_mr_get_xpu_desc(mr, desc_buf, &len, FI_XPU, xpu_ctx);
	if (ret)
		FT_PRINTERR("fi_mr_get_xpu_desc", -ret);
	else
		ret = xpu_to_device(&dev_mr_desc, desc_buf, mr_desc_size,
				    "mr_desc");
	free(desc_buf);
	return ret;
}

static const char *xpu_op_str(void)
{
	switch (gda_op) {
	case FT_EFA_XPU_OP_WRITE:
		return "write";
	case FT_EFA_XPU_OP_WRITEDATA:
		return "writedata";
	case FT_EFA_XPU_OP_READ:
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

/* Nothing is transferred, so this runs without the peer. */
static int run_scope_reject(void)
{
	cudaStream_t stream;
	int ret;

	ret = ft_cuda_stream_create((void **) &stream);
	if (ret) {
		FT_PRINTERR("ft_cuda_stream_create", -ret);
		return ret;
	}

	/* The refused calls never touch the buffer. */
	ret = ft_efa_xpu_run_scope_reject(dev_xpu_ep, tx_buf, 64, dev_mr_desc,
					  dev_av_addr, GDA_SCOPE_UNKNOWN,
					  stream);
	if (ret)
		FT_ERR("a value that is not a scope was not refused");
	else
		printf("a value that is not a scope is refused with "
		       "-FI_EOPNOTSUPP\n");

	ft_cuda_stream_destroy((void *) stream);
	return ret;
}

/*
 * Every issuer makes one operation per call and a group-scope call is a
 * collective, so round the count down to a multiple of the issuers. Per
 * transfer size, as init_test() picks a count for each.
 */
static void xpu_round_iterations(void)
{
	int round = xpu_issuers();

	if (opts.iterations < round)
		opts.iterations = round;
	else
		opts.iterations -= opts.iterations % round;
}

/*
 * Trade the buffers each side's RMA targets over the OOB socket: the target's
 * rx_buf, or for a read the initiator's tx_buf, which the target never uses.
 */
static int xpu_exchange_iov(int is_client, struct fi_rma_iov *remote_iov)
{
	struct fi_rma_iov my_iov = {
		.addr = (uintptr_t) ((is_client &&
				      gda_op == FT_EFA_XPU_OP_READ) ?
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
 * The largest transfer one work request of the op carries: the MTU for a
 * send, the RDMA limit for a write or a read. ep_attr->max_msg_size is the
 * larger of the two.
 */
static size_t xpu_max_op_size(void)
{
	int optname = gda_op == FT_EFA_XPU_OP_SEND ? FI_OPT_MAX_MSG_SIZE :
						     FI_OPT_MAX_RMA_SIZE;
	size_t max_size, len = sizeof(max_size);

	if (fi_getopt(&ep->fid, FI_OPT_ENDPOINT, optname, &max_size, &len))
		return fi->ep_attr->max_msg_size;
	return max_size;
}

/*
 * Bytes of one buffer the issuers share: ft_alloc_msgs() lays rx_buf and tx_buf
 * out back to back, and every issuer's chunk has to fit in each.
 */
static size_t xpu_capacity(void)
{
	size_t rx_span = (size_t) (tx_buf - rx_buf);

	return MIN(rx_span, buf_size - rx_span);
}

/*
 * Account for one completion's context, the issuer and sequence the kernel
 * encoded, each plus one. Every context has to arrive exactly once. An
 * unsolicited write with immediate data completes with none, which @null_ok
 * allows.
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

/* Read @expected completions off @cq, then check no more arrive. */
static int xpu_host_drain(struct fid_cq *cq, int expected, bool null_ok,
			  const char *what)
{
	struct fi_cq_msg_entry comp[64];
	struct fi_cq_err_entry err = {0};
	uint64_t idle_since = ft_gettime_ms();
	int per_issuer = expected / xpu_issuers();
	int got = 0, ret = 0;
	uint8_t *seen;
	ssize_t n;

	seen = calloc(expected, 1);
	if (!seen)
		return -FI_ENOMEM;

	while (got < expected && !ret) {
		n = fi_cq_read(cq, comp, MIN(64, expected - got));
		if (n > 0) {
			for (ssize_t k = 0; k < n && !ret; k++)
				ret = xpu_ctx_account(comp[k].op_context, seen,
						      per_issuer, null_ok,
						      what);
			got += (int) n;
			idle_since = ft_gettime_ms();
		} else if (n == -FI_EAVAIL) {
			fi_cq_readerr(cq, &err, 0);
			FT_ERR("%s: error completion after %d of %d: %s", what,
			       got, expected,
			       fi_cq_strerror(cq, err.prov_errno, err.err_data,
					      NULL, 0));
			ret = -FI_EIO;
		} else if (n != -FI_EAGAIN) {
			FT_PRINTERR("fi_cq_read", -n);
			ret = (int) n;
		} else if (ft_gettime_ms() - idle_since > 10000) {
			FT_ERR("%s: no completion for 10 s after %d of %d",
			       what, got, expected);
			ret = -FI_ETIMEDOUT;
		}
	}
	free(seen);
	if (ret)
		return ret;

	/* A call that made more operations than it was asked to shows here. */
	for (idle_since = ft_gettime_ms();
	     ft_gettime_ms() - idle_since < 100;) {
		n = fi_cq_read(cq, comp, 1);
		if (n != -FI_EAGAIN) {
			FT_ERR("%s: completion left after %d: %zd", what,
			       expected, n);
			return -FI_EIO;
		}
	}
	return 0;
}

/*
 * One pass of @iters operations: the initiator's kernel posts them while the
 * host drains its send CQ; for a send or a write with immediate data the
 * target's kernel posts the receives and the target drains its receive CQ.
 * With @stall the host reads nothing at first, so the kernel runs as far ahead
 * as the queue lets it, and a post that did not wait for room would overflow
 * the CQ.
 */
static int xpu_pass(int is_client, const struct fi_rma_iov *remote_iov,
		    int iters, bool stall, cudaStream_t stream)
{
	void *run = NULL;
	int ret, fin;

	ret = ft_efa_xpu_post_launch(
		dev_xpu_ep, is_client ? gda_op : FT_EFA_XPU_OP_RECV,
		(is_client && gda_op != FT_EFA_XPU_OP_READ) ? tx_buf : rx_buf,
		opts.transfer_size, dev_mr_desc, dev_av_addr, av_addr_size,
		remote_iov->addr, remote_iov->key, iters, gda_scope,
		gda_threads, gda_blocks, stream, &run);
	if (ret)
		return ret;

	if (stall)
		usleep(500 * 1000);

	ret = xpu_host_drain(is_client ? txcq : rxcq, iters,
			     !is_client && gda_op == FT_EFA_XPU_OP_WRITEDATA,
			     is_client ? "send queue" : "receive queue");
	fin = ft_efa_xpu_post_finish(run, stream);
	return ret ? ret : fin;
}

/*
 * A stall pass several queue depths long, then the timed pass. Both sides
 * size the stall pass alike, from the depths they negotiated.
 */
static int xpu_run(void)
{
	struct fi_rma_iov remote_iov = {0};
	int is_client = opts.dst_addr ? 1 : 0;
	bool target_posts = gda_op == FT_EFA_XPU_OP_SEND ||
			    gda_op == FT_EFA_XPU_OP_WRITEDATA;
	int round = xpu_issuers();
	int stall = (int) (2 * (fi->tx_attr->size + fi->rx_attr->size) *
			   (size_t) gda_eps);
	cudaStream_t stream;
	int ret, fin;

	stall += round - 1;
	stall -= stall % round;

	ret = ft_sync();
	if (ret)
		return ret;

	if (gda_op != FT_EFA_XPU_OP_SEND) {
		ret = xpu_exchange_iov(is_client, &remote_iov);
		if (ret)
			return ret;
	}

	ret = ft_cuda_stream_create((void **) &stream);
	if (ret)
		return ret;

	xpu_round_iterations();

	/* A write or a read is silent at the target. */
	if (!is_client && !target_posts) {
		ret = ft_sync();
		goto out;
	}

	ret = xpu_pass(is_client, &remote_iov, stall, true, stream);
	if (ret)
		goto out;

	if (is_client)
		ft_start();
	ret = xpu_pass(is_client, &remote_iov, opts.iterations, false, stream);
	if (is_client)
		ft_stop();

	/* A write or a read tells the target it is over. */
	if (!target_posts) {
		fin = ft_sync();
		if (!ret)
			ret = fin;
	}

	if (!ret && is_client)
		show_perf(NULL, opts.transfer_size, opts.iterations, &start,
			  &end, 1);
out:
	ft_cuda_stream_destroy((void *) stream);
	return ret;
}

/*
 * A CQ holds the completions of every queue bound to it (fi_efa(7)), so with N
 * endpoints each gets an Nth of the depth, rounded down to a power of two,
 * and the shared CQ is that times N.
 */
static int xpu_open_cq(struct fi_cq_attr *attr, size_t *depth,
		       struct fid_cq **cq)
{
	size_t share = *depth / (size_t) gda_eps, pow = 1;

	while (pow * 2 <= share)
		pow *= 2;
	*depth = share ? pow : 1;
	attr->size = *depth * (size_t) gda_eps;
	return fi_cq_open(domain, attr, cq, NULL);
}

/*
 * Bind @e to the AV and CQs and enable it. Plain FI_TRANSMIT / FI_RECV: an XPU
 * endpoint completes every operation it posts and refuses selective
 * completion.
 */
static int xpu_bind_enable(struct fid_ep *e)
{
	int ret;

	ret = fi_ep_bind(e, &av->fid, 0);
	if (ret) {
		FT_PRINTERR("fi_ep_bind(av)", -ret);
		return ret;
	}
	ret = fi_ep_bind(e, &txcq->fid, FI_TRANSMIT);
	if (ret) {
		FT_PRINTERR("fi_ep_bind(txcq)", -ret);
		return ret;
	}
	ret = fi_ep_bind(e, &rxcq->fid, FI_RECV);
	if (ret) {
		FT_PRINTERR("fi_ep_bind(rxcq)", -ret);
		return ret;
	}
	ret = fi_enable(e);
	if (ret)
		FT_PRINTERR("fi_enable", -ret);
	return ret;
}

/*
 * Open endpoints 1..gda_eps-1, then trade their addresses with the peer over
 * the OOB socket, so xpu_peer[i] is the peer's endpoint i. Both sides send
 * before reading; a few hundred bytes fit in the socket buffer.
 */
static int xpu_open_extra_eps(void)
{
	char names[XPU_MAX_EPS][FT_MAX_CTRL_MSG];
	char peer[FT_MAX_CTRL_MSG];
	size_t len;
	int ret, i;

	xpu_peer[0] = remote_fi_addr;
	for (i = 1; i < gda_eps; i++) {
		ret = fi_endpoint2(domain, fi, &xpu_eps[i], FI_XPU, NULL);
		if (ret) {
			FT_PRINTERR("fi_endpoint2", -ret);
			return ret;
		}
		ret = xpu_bind_enable(xpu_eps[i]);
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
		ret = ft_sock_recv(oob_sock, peer, FT_MAX_CTRL_MSG);
		if (ret)
			return ret;
		ret = fi_av_insert(av, peer, 1, &xpu_peer[i], 0, NULL);
		if (ret != 1) {
			FT_PRINTERR("fi_av_insert", ret < 0 ? -ret : -FI_EINVAL);
			return ret < 0 ? ret : -FI_EINVAL;
		}
	}
	return 0;
}

static int xpu_reg_mr(void)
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
	int ret;

	mr_attr.device.cuda = opts.device;
	ret = fi_mr_regattr(domain, &mr_attr, FI_HMEM_DEVICE_ONLY, &mr);
	if (ret)
		FT_PRINTERR("fi_mr_regattr", -ret);
	else
		mr_desc = fi_mr_desc(mr);
	return ret;
}

/* Every issuer has a chunk to itself, so a size must leave room for all. */
static bool xpu_size_fits(size_t size)
{
	return size <= xpu_max_op_size() &&
	       size * (size_t) xpu_issuers() <= xpu_capacity();
}

static int xpu_setup(void)
{
	int ret;

	/* FI_XPU is offered from API 2.7 on. */
	ft_fiversion = FI_VERSION(2, 7);

	ret = ft_init();
	if (!ret)
		ret = ft_init_oob();
	if (!ret)
		ret = ft_getinfo(hints, &fi);
	if (!ret)
		ret = ft_open_fabric_res();
	if (ret)
		return ret;
	XPU_LOG("fabric=%s domain=%s", fi->fabric_attr->name,
		fi->domain_attr->name);

	ret = create_xpu_ctx();
	if (ret)
		return ret;

	cq_attr.format = FI_CQ_FORMAT_MSG;
	cq_attr.wait_obj = FI_WAIT_NONE;
	ret = xpu_open_cq(&cq_attr, &fi->tx_attr->size, &txcq);
	if (!ret)
		ret = xpu_open_cq(&cq_attr, &fi->rx_attr->size, &rxcq);
	if (ret) {
		FT_PRINTERR("fi_cq_open", -ret);
		return ret;
	}
	XPU_LOG("tx depth %zu, rx depth %zu per endpoint", fi->tx_attr->size,
		fi->rx_attr->size);

	if (fi->domain_attr->av_type != FI_AV_UNSPEC)
		av_attr.type = fi->domain_attr->av_type;
	av_attr.count = opts.av_size;
	ret = fi_av_open(domain, &av_attr, &av, NULL);
	if (ret) {
		FT_PRINTERR("fi_av_open", -ret);
		return ret;
	}

	/* fi_ep_export_xpu() takes the context from ep_attr. */
	fi->ep_attr->xpu_ctx = xpu_ctx;
	ret = fi_endpoint2(domain, fi, &ep, FI_XPU, NULL);
	if (ret) {
		FT_PRINTERR("fi_endpoint2", -ret);
		return ret;
	}
	ret = xpu_bind_enable(ep);
	if (ret)
		return ret;
	xpu_eps[0] = ep;

	/* Device-only buffers, registered here rather than by ft_alloc_msgs(). */
	ret = ft_alloc_msgs();
	if (!ret)
		ret = xpu_reg_mr();
	if (!ret)
		ret = ft_init_av_dst_addr(av, ep, &remote_fi_addr);
	if (!ret && gda_eps > 1)
		ret = xpu_open_extra_eps();
	if (!ret)
		ret = export_ep();
	if (!ret)
		ret = export_av_addr();
	if (!ret)
		ret = export_mr_desc();
	return ret;
}

int main(int argc, char **argv)
{
	int op, ret, i, cleanup_ret;

	opts = INIT_OPTS;
	opts.options |= FT_OPT_OOB_SYNC | FT_OPT_SKIP_REG_MR | FT_OPT_BW;
	opts.iface = FI_HMEM_CUDA;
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
				{"blocks", required_argument, NULL,
				 LONG_OPT_BLOCKS},
				{"eps", required_argument, NULL,
				 LONG_OPT_EPS},
				{"tx-depth", required_argument, NULL,
				 LONG_OPT_TX_DEPTH},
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
		case LONG_OPT_BLOCKS:
			gda_blocks = atoi(optarg);
			break;
		case LONG_OPT_EPS:
			gda_eps = atoi(optarg);
			break;
		case LONG_OPT_TX_DEPTH:
			gda_tx_depth = atoi(optarg);
			break;
		case 'o':
			/* opts.rma_op defaults to a write, so read -o here. */
			if (!strcasecmp(optarg, "write"))
				gda_op = FT_EFA_XPU_OP_WRITE;
			else if (!strcasecmp(optarg, "writedata"))
				gda_op = FT_EFA_XPU_OP_WRITEDATA;
			else if (!strcasecmp(optarg, "read"))
				gda_op = FT_EFA_XPU_OP_READ;
			else
				gda_op = FT_EFA_XPU_OP_SEND;
			ret = ft_parse_api_opts(op, optarg, hints, &opts);
			if (ret)
				return ret;
			break;
		case 'W':
			opts.window_size = atoi(optarg);
			break;
		default:
			ft_parse_addr_opts(op, optarg, &opts);
			ft_parseinfo(op, optarg, hints, &opts);
			ft_parsecsopts(op, optarg, &opts);
			ret = ft_parse_api_opts(op, optarg, hints, &opts);
			if (ret)
				return ret;
			break;
		case '?':
		case 'h':
			ft_usage(argv[0], "XPU device post test");
			FT_PRINT_OPTS_USAGE("-o <op>",
				"op: msg, write, writedata, read");
			FT_PRINT_OPTS_USAGE("-W <window>",
				"messages per buffer, which bounds the issuers "
				"times the size (default 64)");
			FT_PRINT_OPTS_USAGE("--scope <scope>",
				"scope the kernel posts at; a call makes one "
				"operation per thread at work_item (default), "
				"per warp at subgroup, per block at work_group; "
				"unknown checks the refusal");
			FT_PRINT_OPTS_USAGE("--threads <n>",
				"threads per block (default 1)");
			FT_PRINT_OPTS_USAGE("--blocks <n>",
				"blocks per launch, posting into the same "
				"queues (default 1)");
			FT_PRINT_OPTS_USAGE("--eps <n>",
				"endpoints per side; issuer i posts on endpoint "
				"i % n to the peer's endpoint i % n (default 1)");
			FT_PRINT_OPTS_USAGE("--tx-depth <n>",
				"send queue depth (default: the provider's)");
			return EXIT_FAILURE;
		}
	}

	if (optind < argc)
		opts.dst_addr = argv[optind];

	if (gda_threads < 1 || gda_threads > 1024 || gda_blocks < 1 ||
	    gda_blocks > 1024) {
		FT_ERR("--threads and --blocks must be between 1 and 1024");
		return EXIT_FAILURE;
	}
	if (gda_eps < 1 || gda_eps > XPU_MAX_EPS) {
		FT_ERR("--eps must be between 1 and %d", XPU_MAX_EPS);
		return EXIT_FAILURE;
	}

	hints->ep_attr->type = FI_EP_RDM;
	hints->caps |= FI_MSG | FI_RMA | FI_HMEM | FI_XPU;
	hints->domain_attr->mr_mode = FI_MR_ALLOCATED | FI_MR_LOCAL |
				      FI_MR_VIRT_ADDR | FI_MR_PROV_KEY |
				      FI_MR_HMEM | FI_MR_XPU_DESC;
	hints->mode |= FI_CONTEXT | FI_CONTEXT2;
	if (gda_tx_depth)
		hints->tx_attr->size = (size_t) gda_tx_depth;

	ret = xpu_setup();
	if (ret)
		goto out;

	printf("EFA XPU device post test\n");
	printf("  Operation: %s, scope: %s, threads/block: %d, blocks: %d, "
	       "endpoints: %d\n", xpu_op_str(), scope_str(gda_scope),
	       gda_threads, gda_blocks, gda_eps);
	fflush(stdout);

	if (gda_scope == GDA_SCOPE_UNKNOWN) {
		ret = run_scope_reject();
		goto out;
	}

	if (opts.options & FT_OPT_SIZE) {
		if (!xpu_size_fits(opts.transfer_size)) {
			FT_ERR("%d issuers of %zu bytes do not fit one work "
			       "request each and the %zu-byte buffer; raise "
			       "the window (-W) or lower the size",
			       xpu_issuers(), opts.transfer_size,
			       xpu_capacity());
			ret = -FI_EMSGSIZE;
			goto out;
		}
		init_test(&opts, test_name, sizeof(test_name));
		ret = xpu_run();
	} else {
		for (i = 0; i < TEST_CNT && !ret; i++) {
			if (!ft_use_size(i, opts.sizes_enabled) ||
			    !xpu_size_fits(test_size[i].size))
				continue;
			opts.transfer_size = test_size[i].size;
			init_test(&opts, test_name, sizeof(test_name));
			ret = xpu_run();
		}
	}

out:
	/*
	 * The endpoints and CQs close before the XPU context they were opened
	 * with, and the context before ft_free_res() closes the domain.
	 */
	for (i = gda_eps - 1; i > 0; i--)
		FT_CLOSE_FID(xpu_eps[i]);
	FT_CLOSE_FID(ep);
	FT_CLOSE_FID(rxcq);
	FT_CLOSE_FID(txcq);
	FT_CLOSE_FID_RET(xpu_ctx, cleanup_ret);
	if (!ret)
		ret = cleanup_ret;
	cleanup_ret = ft_free_res();
	return ft_exit_code(ret ? ret : cleanup_ret);
}
