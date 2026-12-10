/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

/*
 * Data transfers with several iovs on each side: a send gathered from N
 * buffers into a receive scattered over M buffers, an RMA write from N local
 * buffers into M remote ones and an RMA read from M remote buffers into N
 * local ones. For every pair of counts the provider allows, up to
 * MI_MAX_IOV, and every message size, the message is split unevenly across
 * the iovs on both sides, so the two splits do not line up. With -v every byte
 * is checked, as is a sentinel in the gap after each buffer.
 *
 * The client initiates every transfer and the server is the target. The two
 * sides exchange their iov limits and buffer keys out of band, and walk the
 * same cases in the same order.
 */

#include <getopt.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <rdma/fi_cm.h>
#include <rdma/fi_errno.h>
#include <rdma/fi_rma.h>

#include <hmem.h>
#include <shared.h>

#define MI_MAX_IOV	4
#define MI_MAX_SIZE	(1 << 20)
#define MI_GAP		64
#define MI_SENTINEL	0xa5
#define MI_CQ_DATA	0x5a5a

enum mi_op { MI_MSG, MI_WRITE, MI_READ };

static const char *mi_op_name[] = { "msg", "write", "read" };

/* What each side tells the other before the first case. */
struct mi_info {
	uint64_t tx_iov;	/* local iovs per send, write or read */
	uint64_t rx_iov;	/* iovs per receive */
	uint64_t rma_iov;	/* remote iovs per write or read */
	uint64_t max_size;
	uint64_t addr;		/* RMA address of the buffer */
	uint64_t key;
};

static enum mi_op mi_op = MI_MSG;
static struct mi_info peer;
static size_t max_size, seg_cap, alloc_len;
/* The iov counts both sides walk: the client's local ones, and the server's
 * receive ones or the remote ones of the client's RMA. */
static int tx_max, rx_max;
static char *mi_buf;		/* MI_MAX_IOV segments, each followed by a gap */
static char *stage;		/* host copy of mi_buf */
static char *data_buf;		/* receives the remote CQ data of a write */
static struct fid_mr *buf_mr, *data_mr;
static void *buf_desc, *data_desc;
static struct fi_context2 tx_ctx2, rx_ctx2;

/* The part of the buffer the cases use, at the stride both sides agreed. */
static size_t buf_len(void)
{
	return MI_MAX_IOV * (seg_cap + MI_GAP);
}

static char *seg_at(char *base, int i)
{
	return base + i * (seg_cap + MI_GAP);
}

/*
 * The length of piece @i when @len bytes are split into @n pieces: unevenly,
 * the first pieces one byte longer, so splits of different counts cross at
 * different offsets.
 */
static size_t piece_len(size_t len, int n, int i)
{
	return len / n + ((size_t) i < len % n);
}

static uint8_t pattern(size_t k, uint64_t seed)
{
	return (uint8_t) (k * 7 + seed * 13 + 1);
}

static int stage_to_buf(void)
{
	return ft_hmem_copy_to(opts.iface, opts.device, mi_buf, stage,
			       buf_len());
}

static int buf_to_stage(void)
{
	return ft_hmem_copy_from(opts.iface, opts.device, stage, mi_buf,
				 buf_len());
}

/* Lay @len bytes of the pattern for @seed into @n pieces, with sentinel gaps. */
static int fill(size_t len, int n, uint64_t seed)
{
	size_t k = 0, l;
	int i;

	if (!ft_check_opts(FT_OPT_VERIFY_DATA))
		return 0;

	memset(stage, MI_SENTINEL, buf_len());
	for (i = 0; i < n; i++) {
		for (l = 0; l < piece_len(len, n, i); l++)
			seg_at(stage, i)[l] = pattern(k++, seed);
	}
	return stage_to_buf();
}

static int clear(void)
{
	if (!ft_check_opts(FT_OPT_VERIFY_DATA))
		return 0;

	memset(stage, MI_SENTINEL, buf_len());
	return stage_to_buf();
}

/*
 * Check that @n pieces hold @len bytes of the pattern for @seed in order, and
 * that nothing was written past any piece.
 */
static int check(size_t len, int n, uint64_t seed, const char *what)
{
	size_t k = 0, l, plen;
	int i, ret;

	if (!ft_check_opts(FT_OPT_VERIFY_DATA))
		return 0;

	ret = buf_to_stage();
	if (ret)
		return ret;

	for (i = 0; i < n; i++) {
		char *s = seg_at(stage, i);

		plen = piece_len(len, n, i);
		for (l = 0; l < plen; l++, k++) {
			if ((uint8_t) s[l] != pattern(k, seed)) {
				FT_ERR("%s: byte %zu (iov %d offset %zu) is 0x%02x, "
				       "expected 0x%02x", what, k, i, l,
				       (uint8_t) s[l], pattern(k, seed));
				return -FI_EIO;
			}
		}
		for (l = plen; l < plen + MI_GAP; l++) {
			if ((uint8_t) s[l] != MI_SENTINEL) {
				FT_ERR("%s: iov %d written past its %zu bytes, at "
				       "offset %zu", what, i, plen, l);
				return -FI_EIO;
			}
		}
	}
	return 0;
}

static void build_iov(struct iovec *iov, void **desc, size_t len, int n)
{
	int i;

	for (i = 0; i < n; i++) {
		iov[i].iov_base = seg_at(mi_buf, i);
		iov[i].iov_len = piece_len(len, n, i);
		desc[i] = buf_desc;
	}
}

static void build_rma_iov(struct fi_rma_iov *rma_iov, size_t len, int n)
{
	int i;

	for (i = 0; i < n; i++) {
		rma_iov[i].addr = peer.addr + i * (seg_cap + MI_GAP);
		rma_iov[i].len = piece_len(len, n, i);
		rma_iov[i].key = peer.key;
	}
}

static int wait_comp(struct fid_cq *cq, void *ctx, size_t len, uint64_t flags)
{
	struct fi_cq_data_entry comp;
	struct fi_cq_err_entry err = { 0 };
	uint64_t start = ft_gettime_ms();
	ssize_t ret;

	do {
		ret = fi_cq_read(cq, &comp, 1);
		if (ret == -FI_EAGAIN && timeout >= 0 &&
		    ft_gettime_ms() - start > (uint64_t) timeout * 1000) {
			FT_ERR("no completion in %d seconds", timeout);
			return -FI_ETIMEDOUT;
		}
	} while (ret == -FI_EAGAIN);

	if (ret == -FI_EAVAIL) {
		fi_cq_readerr(cq, &err, 0);
		FT_ERR("completion error: %s (prov_errno %d, %s)",
		       fi_strerror(err.err), err.prov_errno,
		       fi_cq_strerror(cq, err.prov_errno, err.err_data, NULL,
				      0));
		return -err.err;
	}
	if (ret != 1) {
		FT_PRINTERR("fi_cq_read", ret);
		return (int) ret;
	}
	if (ctx && comp.op_context != ctx) {
		FT_ERR("completion for an unexpected context");
		return -FI_EOTHER;
	}
	if (flags & FI_RECV && comp.len != len) {
		FT_ERR("receive completed %zu bytes, expected %zu", comp.len,
		       len);
		return -FI_EIO;
	}
	if (flags & FI_REMOTE_CQ_DATA &&
	    (!(comp.flags & FI_REMOTE_CQ_DATA) || comp.data != MI_CQ_DATA)) {
		FT_ERR("write completed without its remote CQ data");
		return -FI_EIO;
	}
	return 0;
}

#define MI_POST(call)							\
	do {								\
		ssize_t _ret;						\
		do {							\
			_ret = call;					\
		} while (_ret == -FI_EAGAIN);				\
		if (_ret) {						\
			FT_PRINTERR(#call, _ret);			\
			return (int) _ret;				\
		}							\
	} while (0)

/* One transfer of @len bytes, @tx_n local iovs on the client, @rx_n iovs or
 * remote iovs on the server. */
static int run_one(size_t len, int tx_n, int rx_n, uint64_t seed)
{
	struct iovec iov[MI_MAX_IOV];
	void *desc[MI_MAX_IOV];
	struct fi_rma_iov rma_iov[MI_MAX_IOV];
	struct fi_msg msg = { 0 };
	struct fi_msg_rma rma = { 0 };
	struct iovec data_iov = { 0 };
	int ret;

	if (!opts.dst_addr) {
		/* Server: prepare the target, let the client go, check. */
		if (mi_op == MI_READ)
			ret = fill(len, rx_n, seed);
		else
			ret = clear();
		if (ret)
			return ret;

		if (mi_op == MI_MSG) {
			build_iov(iov, desc, len, rx_n);
			msg.msg_iov = iov;
			msg.desc = desc;
			msg.iov_count = rx_n;
			msg.addr = FI_ADDR_UNSPEC;
			msg.context = &rx_ctx2;
			MI_POST(fi_recvmsg(ep, &msg, 0));
		} else if (mi_op == MI_WRITE &&
			   (fi->rx_attr->mode & FI_RX_CQ_DATA)) {
			data_iov.iov_base = data_buf;
			data_iov.iov_len = 1;
			msg.msg_iov = &data_iov;
			msg.desc = &data_desc;
			msg.iov_count = 1;
			msg.addr = FI_ADDR_UNSPEC;
			msg.context = &rx_ctx2;
			MI_POST(fi_recvmsg(ep, &msg, 0));
		}

		ret = ft_sync();
		if (ret)
			return ret;

		if (mi_op == MI_MSG)
			ret = wait_comp(rxcq, &rx_ctx2, len, FI_RECV);
		else if (mi_op == MI_WRITE)
			ret = wait_comp(rxcq, NULL, len, FI_REMOTE_CQ_DATA);
		if (!ret && mi_op != MI_READ)
			ret = check(len, rx_n, seed, mi_op_name[mi_op]);
		if (ret)
			return ret;

		return ft_sync();
	}

	/* Client: wait for the target, transfer, check a read locally. */
	ret = mi_op == MI_READ ? clear() : fill(len, tx_n, seed);
	if (ret)
		return ret;

	ret = ft_sync();
	if (ret)
		return ret;

	build_iov(iov, desc, len, tx_n);
	if (mi_op == MI_MSG) {
		msg.msg_iov = iov;
		msg.desc = desc;
		msg.iov_count = tx_n;
		msg.addr = remote_fi_addr;
		msg.context = &tx_ctx2;
		MI_POST(fi_sendmsg(ep, &msg, FI_COMPLETION));
	} else {
		build_rma_iov(rma_iov, len, rx_n);
		rma.msg_iov = iov;
		rma.desc = desc;
		rma.iov_count = tx_n;
		rma.addr = remote_fi_addr;
		rma.rma_iov = rma_iov;
		rma.rma_iov_count = rx_n;
		rma.context = &tx_ctx2;
		if (mi_op == MI_WRITE) {
			rma.data = MI_CQ_DATA;
			MI_POST(fi_writemsg(ep, &rma,
					    FI_COMPLETION | FI_REMOTE_CQ_DATA));
		} else {
			MI_POST(fi_readmsg(ep, &rma, FI_COMPLETION));
		}
	}

	ret = wait_comp(txcq, &tx_ctx2, len, 0);
	if (!ret && mi_op == MI_READ)
		ret = check(len, tx_n, seed, "read");
	if (ret)
		return ret;

	return ft_sync();
}

/* Every size that splits into @tx_n and @rx_n pieces of at least one byte. */
static int run_counts(int tx_n, int rx_n, uint64_t *seed)
{
	size_t len;
	int i, it, ret, ran = 0;

	for (i = 0; i < TEST_CNT; i++) {
		if (opts.options & FT_OPT_SIZE)
			len = opts.transfer_size;
		else if (ft_use_size(i, opts.sizes_enabled))
			len = test_size[i].size;
		else
			continue;

		if (len < (size_t) MAX(tx_n, rx_n) || len > max_size)
			goto next;

		for (it = 0; it < opts.iterations; it++) {
			ret = run_one(len, tx_n, rx_n, (*seed)++);
			if (ret) {
				FT_ERR("%s, %d -> %d iovs, %zu bytes, iteration %d "
				       "failed", mi_op_name[mi_op], tx_n, rx_n,
				       len, it);
				return ret;
			}
		}
		ran++;
next:
		if (opts.options & FT_OPT_SIZE)
			break;
	}

	if (!ran) {
		FT_ERR("no message size fits %d and %d iovs", tx_n, rx_n);
		return -FI_EINVAL;
	}
	printf("%s: %d -> %d iovs, %d sizes: pass\n", mi_op_name[mi_op], tx_n,
	       rx_n, ran);
	return 0;
}

static int alloc_bufs(void)
{
	uint64_t access = ft_info_to_mr_access(fi);
	int ret;

	ret = ft_hmem_alloc(opts.iface, opts.device, (void **) &mi_buf,
			    alloc_len);
	if (ret)
		return ret;

	/* The CQ data buffer uses the iov buffer's hmem iface, so -R covers it. */
	ret = ft_hmem_alloc(opts.iface, opts.device, (void **) &data_buf,
			    MI_GAP);
	if (ret)
		return ret;

	stage = malloc(alloc_len);
	if (!stage)
		return -FI_ENOMEM;

	ret = ft_reg_mr(fi, mi_buf, alloc_len, access, FT_MR_KEY, opts.iface,
			opts.device, &buf_mr, &buf_desc);
	if (ret)
		return ret;

	return ft_reg_mr(fi, data_buf, MI_GAP, access, FT_MR_KEY + 1,
			 opts.iface, opts.device, &data_mr, &data_desc);
}

static void free_bufs(void)
{
	FT_CLOSE_FID(data_mr);
	FT_CLOSE_FID(buf_mr);
	if (mi_buf)
		ft_hmem_free(opts.iface, mi_buf);
	if (data_buf)
		ft_hmem_free(opts.iface, data_buf);
	free(stage);
}

static int exchange_info(void)
{
	struct mi_info me = { 0 }, *client, *server;
	int ret;

	me.tx_iov = MIN(fi->tx_attr->iov_limit, MI_MAX_IOV);
	me.rx_iov = MIN(fi->rx_attr->iov_limit, MI_MAX_IOV);
	me.rma_iov = MIN(fi->tx_attr->rma_iov_limit, MI_MAX_IOV);
	me.max_size = max_size;
	me.addr = fi->domain_attr->mr_mode & FI_MR_VIRT_ADDR ?
		  (uint64_t) (uintptr_t) mi_buf : 0;
	me.key = fi_mr_key(buf_mr);

	if (opts.dst_addr) {
		ret = ft_sock_send(oob_sock, &me, sizeof(me));
		if (!ret)
			ret = ft_sock_recv(oob_sock, &peer, sizeof(peer));
	} else {
		ret = ft_sock_recv(oob_sock, &peer, sizeof(peer));
		if (!ret)
			ret = ft_sock_send(oob_sock, &me, sizeof(me));
	}
	if (ret)
		return ret;

	client = opts.dst_addr ? &me : &peer;
	server = opts.dst_addr ? &peer : &me;
	tx_max = (int) client->tx_iov;
	rx_max = (int) (mi_op == MI_MSG ? server->rx_iov : client->rma_iov);
	max_size = MIN(client->max_size, server->max_size);
	seg_cap = max_size;
	return 0;
}

static int run(void)
{
	uint64_t seed = 0;
	int tx_n, rx_n, ret;

	ret = hints->ep_attr->type == FI_EP_MSG ?
	      ft_init_fabric_cm() : ft_init_fabric();
	if (ret)
		return ret;

	if (mi_op != MI_MSG && (fi->domain_attr->mr_mode & FI_MR_RAW)) {
		FT_ERR("raw memory registration keys are not supported");
		return -FI_ENODATA;
	}

	if (mi_op == MI_WRITE && !fi->domain_attr->cq_data_size) {
		FT_ERR("the provider has no remote CQ data to confirm a write");
		return -FI_ENODATA;
	}

	max_size = MIN(fi->ep_attr->max_msg_size, MI_MAX_SIZE);
	if (opts.options & FT_OPT_SIZE)
		max_size = MIN(max_size, opts.transfer_size);
	seg_cap = max_size;
	alloc_len = buf_len();

	ret = alloc_bufs();
	if (ret)
		return ret;

	ret = exchange_info();
	if (ret)
		return ret;

	printf("%s: up to %d local and %d %s iovs, up to %zu bytes\n",
	       mi_op_name[mi_op], tx_max, rx_max,
	       mi_op == MI_MSG ? "receive" : "remote", max_size);

	for (tx_n = 1; tx_n <= tx_max && !ret; tx_n++)
		for (rx_n = 1; rx_n <= rx_max && !ret; rx_n++)
			ret = run_counts(tx_n, rx_n, &seed);

	return ret;
}

int main(int argc, char **argv)
{
	int op, ret, cleanup_ret;

	opts = INIT_OPTS;
	opts.iterations = 2;
	opts.options |= FT_OPT_SKIP_MSG_ALLOC | FT_OPT_OOB_SYNC |
			FT_OPT_OOB_ADDR_EXCH;

	hints = fi_allocinfo();
	if (!hints)
		return EXIT_FAILURE;

	while ((op = getopt_long(argc, argv, "Uhvo:" CS_OPTS INFO_OPTS,
				 long_opts, &lopt_idx)) != -1) {
		switch (op) {
		default:
			if (!ft_parse_long_opts(op, optarg))
				continue;
			ft_parsecsopts(op, optarg, &opts);
			ft_parseinfo(op, optarg, hints, &opts);
			break;
		case 'o':
			if (!strcmp(optarg, "msg")) {
				mi_op = MI_MSG;
			} else if (!strcmp(optarg, "write")) {
				mi_op = MI_WRITE;
			} else if (!strcmp(optarg, "read")) {
				mi_op = MI_READ;
			} else {
				FT_ERR("unknown operation %s", optarg);
				return EXIT_FAILURE;
			}
			break;
		case 'U':
			hints->tx_attr->op_flags |= FI_DELIVERY_COMPLETE;
			break;
		case 'v':
			opts.options |= FT_OPT_VERIFY_DATA;
			break;
		case '?':
		case 'h':
			ft_csusage(argv[0],
				   "Transfers with several iovs on each side.");
			FT_PRINT_OPTS_USAGE("-o <op>", "msg (default), write or read");
			FT_PRINT_OPTS_USAGE("-U", "transmit with FI_DELIVERY_COMPLETE");
			FT_PRINT_OPTS_USAGE("-v", "check every byte and a sentinel after each buffer");
			return EXIT_FAILURE;
		}
	}

	if (optind < argc)
		opts.dst_addr = argv[optind];

	hints->caps = mi_op == MI_MSG ? FI_MSG : FI_MSG | FI_RMA;
	hints->mode = FI_CONTEXT | FI_CONTEXT2;
	if (mi_op == MI_WRITE)
		hints->mode |= FI_RX_CQ_DATA;
	hints->domain_attr->mr_mode = opts.mr_mode;
	hints->addr_format = opts.address_format;
	cq_attr.format = FI_CQ_FORMAT_DATA;

	ret = run();

	/*
	 * Close the endpoint before the MRs, which a failed run can leave in
	 * use by posted operations; ft_free_res() then closes the rest.
	 */
	FT_CLOSE_FID(ep);
	free_bufs();
	cleanup_ret = ft_free_res();
	return ft_exit_code(ret ? ret : cleanup_ret);
}
