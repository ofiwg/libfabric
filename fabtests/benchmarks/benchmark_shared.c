/*
 * Copyright (c) 2015-2017 Cisco Systems, Inc.  All rights reserved.
 * Copyright (c) 2013-2015 Intel Corporation.  All rights reserved.
 *
 * This software is available to you under a choice of one of two
 * licenses.  You may choose to be licensed under the terms of the GNU
 * General Public License (GPL) Version 2, available from the file
 * COPYING in the main directory of this source tree, or the
 * BSD license below:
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
 */

#include <stdio.h>
#include <stdlib.h>

#include <rdma/fi_errno.h>
#include <rdma/fi_tagged.h>

#include "shared.h"
#include "benchmark_shared.h"

/* when the -j option is set, user supplied inject_size must be honored,
 * even if the provider may return a larger value. This flag is used to
 * distinguish between the '-j 0' option and no '-j' option at all. For
 * both cases hints->tx_attr->inject_size is 0.
 */
static int inject_size_set;

/* When performing RMA with validation, READ needs to ensure it deconflicts
 * it's memory access with the messages sent by ft_sync().  Do this by
 * offsetting all RMA operations away from the beginning of the buffer and
 * leave ft_sync to operate in that region.
 */
static int offset_rma_start = 0;

/* Number of additional receive buffers (-x) kept posted during pingpong
 * tests, on top of the single one fabtests normally keeps posted.
 */
static size_t extra_rx;
static size_t extra_rx_posted;

void ft_parse_benchmark_opts(int op, char *optarg)
{
	switch (op) {
	case 'v':
		opts.options |= FT_OPT_VERIFY_DATA;
		break;
	case 'k':
		ft_force_prefix(hints, &opts);
		break;
	case 'j':
		opts.inject_size = atoi(optarg);
		hints->tx_attr->inject_size = opts.inject_size;
		inject_size_set = 1;
		break;
	case 'W':
		opts.window_size = atoi(optarg);
		break;
	case 'r':
		opts.options |= FT_OPT_NO_PRE_POSTED_RX;
		break;
	case 'x':
		extra_rx = strtoul(optarg, NULL, 0);
		break;
	default:
		break;
	}
}

void ft_benchmark_usage(void)
{
	FT_PRINT_OPTS_USAGE("-v", "enables data_integrity checks");
	FT_PRINT_OPTS_USAGE("-k", "force prefix mode");
	FT_PRINT_OPTS_USAGE("-j", "maximum inject message size");
	FT_PRINT_OPTS_USAGE("-W", "window size* (for bandwidth tests)\n\n"
			"* The following condition is required to have at least "
			"one window\nsize # of messsages to be sent: "
			"# of iterations > window size");
	FT_PRINT_OPTS_USAGE("-r", "Do not pre post RX buffers");
	FT_PRINT_OPTS_USAGE("", "Only the following tests support this option for now:");
	FT_PRINT_OPTS_USAGE("", "\tfi_rdm_tagged_pingpong");
	FT_PRINT_OPTS_USAGE("", "\tfi_rdm_pingpong");
	FT_PRINT_OPTS_USAGE("-x <num>", "keep <num> extra RX buffers posted in "
			    "pingpong tests (msg/rdm pingpong, rma pingpong "
			    "writedata; not tagged)");
}

/*
 * Keep extra_rx additional receive buffers posted, so that the receiver
 * always has more than one RX WQE ready when the next message arrives.
 * With only a single, just re-posted RX buffer some NICs (e.g. mlx5) add
 * several microseconds to multi-packet messages, which skews latency.
 *
 * Every message still completes exactly one receive and ft_rx() re-posts
 * exactly one, so the number of outstanding receives stays constant at
 * 1 + extra_rx. rx_seq counts posted receives and is used as the target
 * for ft_get_rx_comp(); it is decremented here so that it keeps
 * representing the receives that are expected to complete.
 */
static int ft_post_extra_rx(void)
{
	size_t target = extra_rx;
	int ret;

	if (extra_rx_posted >= target)
		return 0;

	if (fi->caps & FI_TAGGED) {
		FT_ERR("-x is not supported with tagged receives");
		return -FI_EINVAL;
	}

	if (fi->rx_attr->size && target >= fi->rx_attr->size) {
		target = fi->rx_attr->size - 1;
		FT_WARN("-x %zu exceeds RX queue size %zu, using %zu",
			extra_rx, fi->rx_attr->size, target);
		extra_rx = target;
	}

	while (extra_rx_posted < target) {
		ret = ft_post_rx(ep, rx_size, &rx_ctx);
		if (ret)
			return ret;
		rx_seq--;
		extra_rx_posted++;
	}
	return 0;
}

/* Pingpong latency test with pre-posted receive buffers. */
static int pingpong_pre_posted_rx(size_t inject_size)
{
	int ret, i;

	if (opts.dst_addr) {
		for (i = 0; i < opts.iterations + opts.warmup_iterations; i++) {
			if (i == opts.warmup_iterations)
				ft_start();

			if (opts.transfer_size <= inject_size)
				ret = ft_inject(ep, remote_fi_addr,
						opts.transfer_size);
			else
				ret = ft_tx(ep, remote_fi_addr,
					    opts.transfer_size, &tx_ctx);
			if (ret)
				return ret;

			ret = ft_rx(ep, opts.transfer_size);
			if (ret)
				return ret;
		}
	} else {
		for (i = 0; i < opts.iterations + opts.warmup_iterations; i++) {
			if (i == opts.warmup_iterations)
				ft_start();

			ret = ft_rx(ep, opts.transfer_size);
			if (ret)
				return ret;

			if (opts.transfer_size <= inject_size)
				ret = ft_inject(ep, remote_fi_addr,
						opts.transfer_size);
			else
				ret = ft_tx(ep, remote_fi_addr,
					    opts.transfer_size, &tx_ctx);
			if (ret)
				return ret;
		}
	}
	ft_stop();

	return FI_SUCCESS;
}

/* Pingpong latency test without pre-posted receive buffers. */
static int pingpong_no_pre_posted_rx(size_t inject_size)
{
	int ret, i;

	if (opts.dst_addr) {
		for (i = 0; i < opts.iterations + opts.warmup_iterations; i++) {
			if (i == opts.warmup_iterations)
				ft_start();

			if (opts.transfer_size <= inject_size)
				ret = ft_inject(ep, remote_fi_addr,
						opts.transfer_size);
			else
				ret = ft_tx(ep, remote_fi_addr,
					    opts.transfer_size, &tx_ctx);
			if (ret)
				return ret;

			ret = ft_post_rx(ep, opts.transfer_size, &rx_ctx);
			if (ret)
				return ret;

			ret = ft_get_rx_comp(rx_seq);
			if (ret)
				return ret;
		}
	} else {
		for (i = 0; i < opts.iterations + opts.warmup_iterations; i++) {
			if (i == opts.warmup_iterations)
				ft_start();

			ret = ft_post_rx(ep, opts.transfer_size, &rx_ctx);
			if (ret)
				return ret;

			ret = ft_get_rx_comp(rx_seq);
			if (ret)
				return ret;

			if (ft_check_opts(FT_OPT_VERIFY_DATA | FT_OPT_ACTIVE)) {
				ret = ft_check_buf((char *) rx_buf + ft_rx_prefix_size(),
						   opts.transfer_size);
				if (ret)
					return ret;
			}

			if (opts.transfer_size <= inject_size)
				ret = ft_inject(ep, remote_fi_addr,
						opts.transfer_size);
			else
				ret = ft_tx(ep, remote_fi_addr,
					    opts.transfer_size, &tx_ctx);
			if (ret)
				return ret;
		}
	}
	ft_stop();

	return FI_SUCCESS;
}

int pingpong(void)
{
	int ret;
	size_t inject_size = fi->tx_attr->inject_size;

	ret = fi_getopt(&ep->fid, FI_OPT_ENDPOINT, FI_OPT_INJECT_MSG_SIZE,
			&inject_size, &(size_t){sizeof inject_size});
	if (ret && ret != -FI_ENOPROTOOPT) {
		FT_PRINTERR("fi_getopt(FI_OPT_INJECT_MSG_SIZE)", ret);
		return ret;
	}

	if (inject_size_set)
		inject_size = opts.inject_size;

	if (opts.options & FT_OPT_ENABLE_HMEM)
		inject_size = 0;

	if (ft_check_opts(FT_OPT_NO_PRE_POSTED_RX)) {
		if (ft_check_opts(FT_OPT_OOB_SYNC)) {
			ret = ft_sync_oob();
			if (ret)
				return ret;
		} else {
			/* Repost RX buffers to support inband sync. */
			ret = ft_post_rx(ep, rx_size, &rx_ctx);
			if (ret)
				return ret;

			ret = ft_sync_inband(false);
			if (ret)
				return ret;
		}

		ret = pingpong_no_pre_posted_rx(inject_size);
		if (ret)
			return ret;
	} else {
		ret = ft_sync();
		if (ret)
			return ret;

		ret = ft_post_extra_rx();
		if (ret)
			return ret;

		ret = pingpong_pre_posted_rx(inject_size);
		if (ret)
			return ret;
	}

	if (opts.machr)
		show_perf_mr(opts.transfer_size, opts.iterations, &start, &end, 2,
				opts.argc, opts.argv);
	else
		show_perf(NULL, opts.transfer_size, opts.iterations, &start, &end, 2);

	return 0;
}

int run_pingpong(void)
{
	int i, ret = 0;

	ret = ft_init_fabric();
	if (ret)
		return ret;

	if (!(opts.options & FT_OPT_SIZE)) {
		for (i = 0; i < TEST_CNT; i++) {
			if (!ft_use_size(i, opts.sizes_enabled))
				continue;
			opts.transfer_size = test_size[i].size;
			init_test(&opts, test_name, sizeof(test_name));
			ret = pingpong();
			if (ret)
				return ret;
		}
	} else {
		init_test(&opts, test_name, sizeof(test_name));
		ret = pingpong();
		if (ret)
			return ret;
	}

	/* ft_finalize() needs RX buffer to be posted for proper sync */
	if (ft_check_opts(FT_OPT_NO_PRE_POSTED_RX)) {
		ret = ft_post_rx(ep, rx_size, &rx_ctx);
		if (ret)
			return ret;
	}

	return ft_finalize();
}

int pingpong_rma_write(enum ft_rma_opcodes rma_op, struct fi_rma_iov *remote)
{
	int ret, i;
	size_t inject_size = fi->tx_attr->inject_size;

	ret = fi_getopt(&ep->fid, FI_OPT_ENDPOINT, FI_OPT_INJECT_RMA_SIZE,
			&inject_size, &(size_t){sizeof inject_size});
	if (ret && ret != -FI_ENOPROTOOPT) {
		FT_PRINTERR("fi_getopt(FI_OPT_INJECT_RMA_SIZE)", ret);
		return ret;
	}

	if (inject_size_set)
		inject_size = opts.inject_size;

	if (ft_check_opts(FT_OPT_ENABLE_HMEM))
		inject_size = 0;

	/* for FT_OPT_VERIFY_DATA, we cannot use inject, as we require
	 * completions to indicate delivery has completed. */
	if (ft_check_opts(FT_OPT_VERIFY_DATA))
		inject_size = 0;

	if (opts.transfer_size == 0 && rma_op == FT_RMA_WRITE) {
		FT_ERR("Zero-sized transfers not supported for write op");
		return EXIT_FAILURE;
	}

	/* Init rx_buf with invalid iteration number.
	 * This must be done before the sender sends any data.
	 */
	if (rma_op == FT_RMA_WRITE)
		*(rx_buf + opts.transfer_size - 1) = (char)-1;

	ret = ft_sync();
	if (ret)
		return ret;

	if (rma_op == FT_RMA_WRITEDATA) {
		ret = ft_post_extra_rx();
		if (ret)
			return ret;
	}

	if (opts.dst_addr) {
		for (i = 0; i < opts.iterations + opts.warmup_iterations; i++) {

			if (i == opts.warmup_iterations)
				ft_start();

			if (rma_op == FT_RMA_WRITE)
				*(tx_buf + opts.transfer_size - 1) = (char)i;

			if (opts.transfer_size <= inject_size)
				ret = ft_inject_rma(rma_op, remote, ep,
						    remote_fi_addr,
						    opts.transfer_size);
			else
				ret = ft_tx_rma(rma_op, remote, ep, remote_fi_addr,
						opts.transfer_size, &tx_ctx);
			if (ret)
				return ret;

			ret = ft_rx_rma(i, rma_op, ep, opts.transfer_size);
			if (ret)
				return ret;
		}
	} else {
		for (i = 0; i < opts.iterations + opts.warmup_iterations; i++) {
			if (i == opts.warmup_iterations)
				ft_start();

			ret = ft_rx_rma(i, rma_op, ep, opts.transfer_size);
			if (ret)
				return ret;

			if (rma_op == FT_RMA_WRITE)
				*(tx_buf + opts.transfer_size - 1) = (char)i;

			if (opts.transfer_size <= inject_size)
				ret = ft_inject_rma(rma_op, remote, ep,
						remote_fi_addr,
						opts.transfer_size);
			else
				ret = ft_tx_rma(rma_op, remote, ep, remote_fi_addr,
						opts.transfer_size, &tx_ctx);
			if (ret)
				return ret;
		}
	}
	ft_stop();

	if (opts.machr)
		show_perf_mr(opts.transfer_size, opts.iterations, &start, &end, 2,
				opts.argc, opts.argv);
	else
		show_perf(NULL, opts.transfer_size, opts.iterations, &start, &end, 2);

	return 0;
}

int pingpong_rma_read(struct fi_rma_iov *remote)
{
	int ret, i;

	/* Fill tx_buf with data for peer to read from us */
	if (ft_check_opts(FT_OPT_VERIFY_DATA)) {
		ret = ft_fill_buf((char *) tx_buf, opts.transfer_size);
		if (ret)
			return ret;
	}

	ret = ft_sync();
	if (ret)
		return ret;

	if (opts.dst_addr) {
		/* Client: actively reads from server in a loop */
		for (i = 0; i < opts.iterations + opts.warmup_iterations; i++) {
			if (i == opts.warmup_iterations)
				ft_start();

			ret = ft_post_rma(FT_RMA_READ, rx_buf,
					  opts.transfer_size, remote,
					  &tx_ctx);
			if (ret)
				return ret;

			ret = ft_get_tx_comp(tx_seq);
			if (ret)
				return ret;

			if (ft_check_opts(FT_OPT_VERIFY_DATA)) {
				ret = ft_check_buf((char *) rx_buf,
						   opts.transfer_size);
				if (ret)
					return ret;
			}
		}
		ft_stop();

		/* Signal server that we are done */
		ret = ft_sync_inband(true);
		if (ret)
			return ret;
	} else {
		/* Server: passive, just wait for client to finish */
		ret = ft_sync_inband(true);
		if (ret)
			return ret;
	}

	if (opts.dst_addr) {
		if (opts.machr)
			show_perf_mr(opts.transfer_size, opts.iterations,
				     &start, &end, 1, opts.argc, opts.argv);
		else
			show_perf(NULL, opts.transfer_size, opts.iterations,
				  &start, &end, 1);
	}

	return 0;
}

int rma_tx_completion(enum ft_rma_opcodes rma_op, struct fi_rma_iov *remote)
{
	int ret, i;
	size_t inject_size = fi->tx_attr->inject_size;

	ret = fi_getopt(&ep->fid, FI_OPT_ENDPOINT, FI_OPT_INJECT_RMA_SIZE,
			&inject_size, &(size_t){sizeof inject_size});
	if (ret && ret != -FI_ENOPROTOOPT) {
		FT_PRINTERR("fi_getopt(FI_OPT_INJECT_RMA_SIZE)", ret);
		return ret;
	}

	if (inject_size_set)
		inject_size = opts.inject_size;

	if (ft_check_opts(FT_OPT_ENABLE_HMEM))
		inject_size = 0;

	if (ft_check_opts(FT_OPT_VERIFY_DATA)) {
		FT_ERR("Verify Data Is Not Supported");
		return EXIT_FAILURE;
	}

	ret = ft_sync();
	if (ret)
		return ret;

	if (opts.dst_addr) {
		for (i = 0; i < opts.iterations + opts.warmup_iterations; i++) {
			if (i == opts.warmup_iterations)
				ft_start();

			if (opts.transfer_size <= inject_size)
				ret = ft_inject_rma(rma_op, remote, ep,
						    remote_fi_addr,
						    opts.transfer_size);
			else
				ret = ft_tx_rma(rma_op, remote, ep, remote_fi_addr,
						opts.transfer_size, &tx_ctx);
			if (ret)
				return ret;
		}

		ft_stop();
		if (opts.machr)
			show_perf_mr(opts.transfer_size, opts.iterations, &start, &end, 1,
				opts.argc, opts.argv);
		else
			show_perf(NULL, opts.transfer_size, opts.iterations, &start, &end, 1);

		/* Inform RMA target that the test has ended */
		ret = ft_sync();
		if (ret)
			return ret;
	} else {
		if (rma_op == FT_RMA_WRITEDATA) {
			/* Drain fi_writedata CQEs on the receiver side */
			for (i = 0; i < opts.iterations + opts.warmup_iterations; i++) {
				ret = ft_rx_rma(i, rma_op, ep, opts.transfer_size);
				if (ret)
					return ret;
			}
		}

		/* Wait for writer to complete */
		ret = ft_sync();
		if (ret)
			return ret;
	}

	return 0;
}

static int bw_tx_comp()
{
	int ret;

	ret = ft_get_tx_comp(tx_seq);
	if (ret)
		return ret;
	return ft_rx(ep, FT_RMA_SYNC_MSG_BYTES);
}

static int bw_rx_comp(int window)
{
	int ret, i;

	/* rx_seq is always one ahead */
	ret = ft_get_rx_comp(rx_seq - 1);
	if (ret)
		return ret;

	if (ft_check_opts(FT_OPT_VERIFY_DATA)) {
		for (i = 0; i < window; i++) {
			ret = ft_check_buf((char *) rx_ctx_arr[i].buf +
					ft_rx_prefix_size(),
					opts.transfer_size);
			if (ret)
				return ret;
		}
	}

	return ft_tx(ep, remote_fi_addr, FT_RMA_SYNC_MSG_BYTES, &tx_ctx);
}

/*
 * writedata server: when set, the receives for a window are posted before the
 * client is acked for the previous window (acks are deferred), so the client's
 * writes never hit an empty receive queue (RNR NAK).
 */
static bool rma_bw_prepost;
static int rma_bw_acks_pending;

static int rma_bw_rx_comp(int num_completions)
{
	int ret;

	/* rx_seq is always one ahead */
	if (!rma_bw_prepost || num_completions > 0) {
		ret = ft_get_rx_comp(rx_seq - 1);
		if (ret)
			return ret;
	}

	if (rma_bw_prepost) {
		rma_bw_acks_pending++;
		return 0;
	}

	return ft_tx(ep, remote_fi_addr, FT_RMA_SYNC_MSG_BYTES, &tx_ctx);
}

static int rma_bw_send_acks(void)
{
	int ret;

	for (; rma_bw_acks_pending > 0; rma_bw_acks_pending--) {
		ret = ft_tx(ep, remote_fi_addr, FT_RMA_SYNC_MSG_BYTES, &tx_ctx);
		if (ret)
			return ret;
	}
	return 0;
}

static int rma_bw_post_rx_window(int start)
{
	int ret, k, end;

	end = start < opts.warmup_iterations ? opts.warmup_iterations :
	      opts.iterations + opts.warmup_iterations;
	end = MIN(end, start + opts.window_size);

	for (k = 0; k < end - start; k++) {
		if (fi->rx_attr->mode & FI_RX_CQ_DATA) {
			ret = ft_post_rx(ep, 0, &rx_ctx_arr[k].context);
			if (ret)
				return ret;
		} else {
			rx_seq++;
		}
	}
	return ft_wr_flush_rx_queued(ep);
}

/* Server side of ft_sync_inband() that also preposts the first window. */
static int rma_bw_server_sync(void)
{
	int ret;

	ret = ft_get_rx_comp(rx_seq);
	if (ret)
		return ret;

	ret = ft_post_rx(ep, rx_size, &rx_ctx);
	if (ret)
		return ret;

	ret = rma_bw_post_rx_window(0);
	if (ret)
		return ret;

	return ft_tx_msg(ep, remote_fi_addr, tx_buf, 0, &tx_ctx,
			 opts.sync_comp_flags);
}

static bool fi_more_last_post(int i, int j)
{
	return !(j < opts.window_size - 1 &&
		 i >= opts.warmup_iterations &&
		 i < opts.iterations + opts.warmup_iterations - 1);
}

static uint64_t set_fi_more_flag(int i, int j, uint64_t flags)
{
	/*
	 * With fi_flush, FI_MORE stays set on every post and the queued
	 * work is initiated explicitly via fi_tx_flush/fi_recv_flush.
	 * Otherwise, FI_MORE is cleared on the last post to flush the queue.
	 */
	if (opts.use_fi_flush || !fi_more_last_post(i, j))
		flags |= FI_MORE;
	else
		flags &= ~FI_MORE;
	return flags;
}

static int bw_start(size_t *inject_size)
{
	int ret;

	*inject_size = fi->tx_attr->inject_size;

	ret = fi_getopt(&ep->fid, FI_OPT_ENDPOINT, FI_OPT_INJECT_MSG_SIZE,
			inject_size, &(size_t){sizeof *inject_size});
	if (ret && ret != -FI_ENOPROTOOPT) {
		FT_PRINTERR("fi_getopt(FI_OPT_INJECT_MSG_SIZE)", ret);
		return ret;
	}

	if (inject_size_set)
		*inject_size = opts.inject_size;

	if (opts.options & FT_OPT_ENABLE_HMEM)
		*inject_size = 0;

	ret = ft_sync();
	if (ret)
		return ret;

	ft_wr_batching_enabled = true;

	return 0;
}

static int bw_tx_loop(size_t inject_size)
{
	int ret, i, j;
	uint64_t flags = 0;

	for (i = j = 0; i < opts.iterations + opts.warmup_iterations; i++) {
		if (i == opts.warmup_iterations)
			ft_start();

		if (ft_check_opts(FT_OPT_VERIFY_DATA)) {
			ret = ft_fill_buf(tx_ctx_arr[j].buf,
					  opts.transfer_size);
			if (ret)
				return ret;
		}
		if (opts.transfer_size <= inject_size) {
			ret = ft_post_inject_buf(ep, remote_fi_addr,
					opts.transfer_size, NO_CQ_DATA,
					tx_ctx_arr[j].buf, tx_seq);
		} else if (opts.use_fi_more) {
			flags = set_fi_more_flag(i, j, flags);
			ret = ft_sendmsg(ep, remote_fi_addr,
					tx_ctx_arr[j].buf,
					opts.transfer_size,
					&tx_ctx_arr[j].context, flags);
			if (!ret && opts.use_fi_flush &&
			    fi_more_last_post(i, j)) {
				ret = fi_tx_flush(ep, 0);
				if (ret) {
					FT_PRINTERR("fi_tx_flush", ret);
					return ret;
				}
			}
		} else {
			ret = ft_post_tx_buf(ep, remote_fi_addr,
					opts.transfer_size, NO_CQ_DATA,
					&tx_ctx_arr[j].context,
					tx_ctx_arr[j].buf,
					mr_desc, tx_seq);
		}
		if (ret)
			return ret;

		if (++j == opts.window_size) {
			ret = ft_wr_flush_tx_queued(ep);
			if (ret)
				return ret;
			ret = bw_tx_comp();
			if (ret)
				return ret;
			j = 0;
		}
	}
	ret = ft_wr_flush_tx_queued(ep);
	if (ret)
		return ret;
	ret = bw_tx_comp();
	if (ret)
		return ret;

	return 0;
}

static int bw_rx_loop(void)
{
	int ret, i, j;
	uint64_t flags = 0;

	for (i = j = 0; i < opts.iterations + opts.warmup_iterations; i++) {
		if (i == opts.warmup_iterations)
			ft_start();

		if (opts.use_fi_more) {
			flags = set_fi_more_flag(i, j, flags);
			ret = ft_recvmsg(ep, remote_fi_addr,
					 rx_ctx_arr[j].buf,
					 MAX(opts.transfer_size,
					     FT_MAX_CTRL_MSG) +
						 ft_rx_prefix_size(),
					 &rx_ctx_arr[j].context, flags);
			if (!ret && opts.use_fi_flush &&
			    fi_more_last_post(i, j)) {
				ret = (hints->caps & FI_TAGGED) ?
					fi_trecv_flush(ep, 0) :
					fi_recv_flush(ep, 0);
				if (ret) {
					FT_PRINTERR("fi_recv_flush", ret);
					return ret;
				}
			}
		} else {
			ret = ft_post_rx_buf(ep, remote_fi_addr, opts.transfer_size,
					     &rx_ctx_arr[j].context,
					     rx_ctx_arr[j].buf, mr_desc,
					     ft_tag);
		}
		if (ret)
			return ret;

		if (++j == opts.window_size) {
			ret = ft_wr_flush_rx_queued(ep);
			if (ret)
				return ret;
			ret = bw_rx_comp(j);
			if (ret)
				return ret;
			j = 0;
		}
	}
	ret = ft_wr_flush_rx_queued(ep);
	if (ret)
		return ret;
	ret = bw_rx_comp(j);
	if (ret)
		return ret;

	return 0;
}

static void bw_finish(void)
{
	ft_stop();
	ft_wr_batching_enabled = false;

	if (opts.machr)
		show_perf_mr(opts.transfer_size, opts.iterations, &start, &end, 1,
				opts.argc, opts.argv);
	else
		show_perf(NULL, opts.transfer_size, opts.iterations, &start, &end, 1);
}

int bandwidth(void)
{
	size_t inject_size;
	int ret;

	ret = bw_start(&inject_size);
	if (ret)
		return ret;

	ret = opts.dst_addr ? bw_tx_loop(inject_size) : bw_rx_loop();
	if (ret)
		return ret;

	bw_finish();
	return 0;
}

static int bw_scatter_rx_comp(void)
{
	int ret;

	ret = ft_get_rx_comp(rx_seq);
	if (ret)
		return ret;

	if (ft_check_opts(FT_OPT_VERIFY_DATA)) {
		ret = ft_scatter_check(opts.transfer_size, ft_scatter_alphabet,
				       NULL);
		if (ret)
			return ret;
	}

	return ft_tx(ep, remote_fi_addr, FT_RMA_SYNC_MSG_BYTES, &tx_ctx);
}

static int bw_scatter_rx_loop(void)
{
	int ret, i, j;
	uint64_t flags = 0;

	for (i = j = 0; i < opts.iterations + opts.warmup_iterations; i++) {
		if (i == opts.warmup_iterations)
			ft_start();

		if (opts.use_fi_more) {
			flags = set_fi_more_flag(i, j, flags);
			ret = ft_recvmsg_scatter(ep, remote_fi_addr,
						 &rx_ctx_arr[j].context, flags);
			if (!ret && opts.use_fi_flush &&
			    fi_more_last_post(i, j)) {
				ret = fi_recv_flush(ep, 0);
				if (ret) {
					FT_PRINTERR("fi_recv_flush", ret);
					return ret;
				}
			}
		} else {
			ret = ft_post_rx_scatter(ep, remote_fi_addr,
						 &rx_ctx_arr[j].context);
		}
		if (ret)
			return ret;

		if (++j == opts.window_size) {
			ret = bw_scatter_rx_comp();
			if (ret)
				return ret;
			j = 0;
		}
	}

	return bw_scatter_rx_comp();
}

int bandwidth_scatter(void)
{
	size_t inject_size;
	int ret;

	if (!opts.dst_addr) {
		ft_scatter_set_size(opts.transfer_size);

		if (ft_check_opts(FT_OPT_VERIFY_DATA)) {
			ret = ft_scatter_fill_sentinel();
			if (ret)
				return ret;
		}
	}

	ret = bw_start(&inject_size);
	if (ret)
		return ret;

	ret = opts.dst_addr ? bw_tx_loop(inject_size) : bw_scatter_rx_loop();
	if (ret)
		return ret;

	bw_finish();
	return 0;
}

static int bw_rma_comp(enum ft_rma_opcodes rma_op, int num_completions)
{
	int ret;

	if (num_completions > 0) {
		if (rma_op == FT_RMA_WRITEDATA && !opts.dst_addr)
			ret = ft_wr_flush_rx_queued(ep);
		else
			ret = ft_wr_flush_tx_queued(ep);
		if (ret)
			return ret;
	}

	if (rma_op == FT_RMA_WRITEDATA) {
		/* for writedata, only the client sends,
		 * and only the server verifies. */
		if (opts.dst_addr)
			return bw_tx_comp();
		ret = rma_bw_rx_comp(num_completions);
	} else {
		ret = ft_get_tx_comp(tx_seq);
	}

	if (ret)
		return ret;

	if (ft_check_opts(FT_OPT_VERIFY_DATA)) {
		if (rma_op == FT_RMA_WRITE)
			ft_sync();
		ret = ft_check_buf(rx_buf + offset_rma_start,
			           opts.transfer_size * num_completions);
	}

	return ret;
}

int bandwidth_rma(enum ft_rma_opcodes rma_op, struct fi_rma_iov *remote)
{
	int ret, i, j;
	uint64_t flags = 0;
	size_t offset, inject_size = fi->tx_attr->inject_size;

	ret = fi_getopt(&ep->fid, FI_OPT_ENDPOINT, FI_OPT_INJECT_RMA_SIZE,
			&inject_size, &(size_t){sizeof inject_size});
	if (ret && ret != -FI_ENOPROTOOPT) {
		FT_PRINTERR("fi_getopt(FI_OPT_INJECT_RMA_SIZE)", ret);
		return ret;
	}

	if (inject_size_set)
		inject_size = opts.inject_size;

	if (ft_check_opts(FT_OPT_ENABLE_HMEM))
		inject_size = 0;

	/* for FT_OPT_VERIFY_DATA, we cannot use inject, as we require
	 * completions to indicate delivery has completed. */
	if (ft_check_opts(FT_OPT_VERIFY_DATA))
		inject_size = 0;

	rma_bw_prepost = rma_op == FT_RMA_WRITEDATA && !opts.dst_addr &&
			 !ft_check_opts(FT_OPT_VERIFY_DATA) &&
			 !ft_check_opts(FT_OPT_OOB_SYNC);
	rma_bw_acks_pending = 0;

	ret = rma_bw_prepost ? rma_bw_server_sync() : ft_sync();
	if (ret)
		return ret;

	ft_wr_batching_enabled = true;

	offset_rma_start = FT_RMA_SYNC_MSG_BYTES +
			   MAX(ft_tx_prefix_size(), ft_rx_prefix_size());
	for (i = j = 0; i < opts.iterations + opts.warmup_iterations; i++) {
		if (i == opts.warmup_iterations) {
			ret = bw_rma_comp(rma_op, j);
			if (ret)
				return ret;
			j = 0;
			ft_start();
		}
		if (j == 0) {
			offset = offset_rma_start;
			if (ft_check_opts(FT_OPT_VERIFY_DATA) && opts.transfer_size > 0) {
				ret = ft_fill_buf(tx_buf + offset_rma_start,
					opts.transfer_size * opts.window_size);
				if (ret)
					return ret;

				ret = ft_fill_buf(rx_buf + offset_rma_start + 1,
					opts.transfer_size * opts.window_size - 1);
				if (ret)
					return ret;

				ft_sync();
			}
			if (rma_bw_prepost) {
				if (i > 0) {
					ret = rma_bw_post_rx_window(i);
					if (ret)
						return ret;
				}
				ret = rma_bw_send_acks();
				if (ret)
					return ret;
			}
		}
		switch (rma_op) {
		case FT_RMA_WRITE:
			if (opts.transfer_size <= inject_size) {
				ret = ft_post_rma_inject(FT_RMA_WRITE, tx_buf + offset,
						opts.transfer_size, remote);
			} else if (opts.use_fi_more) {
				flags = set_fi_more_flag(i, j, flags);
				ret = ft_post_rma_writemsg(
						tx_buf + offset,
						opts.transfer_size, remote,
						&tx_ctx_arr[j].context, flags);
				if (!ret && opts.use_fi_flush &&
				    fi_more_last_post(i, j)) {
					ret = fi_tx_flush(ep, 0);
					if (ret)
						FT_PRINTERR("fi_tx_flush", ret);
				}
			} else {
				ret = ft_post_rma(FT_RMA_WRITE, tx_buf + offset,
						opts.transfer_size, remote,
						&tx_ctx_arr[j].context);
			}
			break;
		case FT_RMA_WRITEDATA:
			if (i < opts.warmup_iterations) {
				if (opts.dst_addr)
					ret = ft_post_rx(
						ep,
						FT_RMA_SYNC_MSG_BYTES,
						&rx_ctx_arr[j].context);
				else
					ret = ft_post_tx(
						ep,
						remote_fi_addr,
						FT_RMA_SYNC_MSG_BYTES,
						NO_CQ_DATA,
						&tx_ctx_arr[j].context);
				if (ret)
					return ret;
			}

			if (rma_bw_prepost) {
				ret = 0;
			} else if (!opts.dst_addr) {
				if (fi->rx_attr->mode & FI_RX_CQ_DATA)
					ret = ft_post_rx(ep, 0, &rx_ctx_arr[j].context);
				else
					/* Just increment the seq # instead of
					 * posting recv so that we wait for
					 * remote write completion on the next
					 * iteration */
					rx_seq++;

			} else {
				if (opts.transfer_size <= inject_size) {
					ret = ft_post_rma_inject(FT_RMA_WRITEDATA,
							tx_buf + offset,
							opts.transfer_size,
							remote);
				} else if (opts.use_fi_more) {
					flags = set_fi_more_flag(i, j, flags);
					flags |= FI_REMOTE_CQ_DATA;
					ret = ft_post_rma_writemsg(
							tx_buf + offset,
							opts.transfer_size, remote,
							&tx_ctx_arr[j].context, flags);
					if (!ret && opts.use_fi_flush &&
					    fi_more_last_post(i, j)) {
						ret = fi_tx_flush(ep, 0);
						if (ret)
							FT_PRINTERR("fi_tx_flush", ret);
					}
				} else {
					ret = ft_post_rma(FT_RMA_WRITEDATA,
							tx_buf + offset,
							opts.transfer_size,
							remote,	&tx_ctx_arr[j].context);
				}
			}
			break;
		case FT_RMA_READ:
			ret = ft_post_rma(FT_RMA_READ, rx_buf + offset, opts.transfer_size,
					remote,	&tx_ctx_arr[j].context);
			break;
		default:
			FT_ERR("Unknown RMA op type\n");
			return EXIT_FAILURE;
		}
		if (ret)
			return ret;

		if (++j == opts.window_size) {
			ret = bw_rma_comp(rma_op, j);
			if (ret)
				return ret;
			j = 0;
		}
		offset += opts.transfer_size;
	}
	ret = bw_rma_comp(rma_op, j);
	if (ret)
		return ret;
	ft_stop();
	ret = rma_bw_send_acks();
	if (ret)
		return ret;
	rma_bw_prepost = false;
	ft_wr_batching_enabled = false;

	if (opts.machr)
		show_perf_mr(opts.transfer_size, opts.iterations, &start, &end,	1,
				opts.argc, opts.argv);
	else
		show_perf(NULL, opts.transfer_size, opts.iterations, &start, &end, 1);
	return 0;
}
