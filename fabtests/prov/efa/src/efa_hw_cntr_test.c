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
 * EFA hardware counter test.
 *
 * Runs MSG pingpong or RMA write.
 * Use --external-mem to pass user-allocated memory for hw counters
 * in cntr_open_ext. With -D the counters are in device memory, which
 * needs -E for the out-of-band sync.
 */

#include <stdio.h>
#include <stdlib.h>
#include <getopt.h>

#include <rdma/fi_errno.h>
#include <rdma/fi_ext_efa.h>
#include <shared.h>
#include "hmem.h"
#include "benchmarks/benchmark_shared.h"

static bool use_ext_mem;
static void *tx_cntr_ptr;
static void *rx_cntr_ptr;
static void *tx_err_cntr_ptr;
static void *rx_err_cntr_ptr;

enum {
	LONG_OPT_EXTERNAL_MEM,
};

static bool cntr_in_device_mem(void)
{
	return use_ext_mem && opts.iface != FI_HMEM_SYSTEM;
}

/*
 * Allocate a zeroed counter in the memory type the test runs with. Device
 * memory is passed to the provider as a dmabuf.
 */
static int alloc_cntr_mem(struct fi_efa_memory_location *loc, void **buf)
{
	uint64_t offset;
	int ret, fd;

	ret = ft_hmem_alloc(opts.iface, opts.device, buf, sizeof(uint64_t));
	if (ret)
		return ret;

	ret = ft_hmem_memset(opts.iface, opts.device, *buf, 0, sizeof(uint64_t));
	if (ret)
		goto err_free;

	if (opts.iface == FI_HMEM_SYSTEM) {
		loc->type = FI_EFA_MEMORY_LOCATION_VA;
		loc->ptr = *buf;
		return FI_SUCCESS;
	}

	ret = ft_hmem_get_dmabuf_fd(opts.iface, *buf, sizeof(uint64_t), &fd,
				    &offset);
	if (ret)
		goto err_free;

	loc->type = FI_EFA_MEMORY_LOCATION_DMABUF;
	loc->dmabuf.fd = fd;
	loc->dmabuf.offset = offset;
	return FI_SUCCESS;

err_free:
	ft_hmem_free(opts.iface, *buf);
	*buf = NULL;
	return ret;
}

static void free_cntr_mem(void *buf)
{
	if (buf)
		ft_hmem_free(opts.iface, buf);
}

static void put_cntr_dmabuf(struct fi_efa_memory_location *loc)
{
	if (loc->type == FI_EFA_MEMORY_LOCATION_DMABUF)
		ft_hmem_put_dmabuf_fd(opts.iface, loc->dmabuf.fd);
}

/*
 * Wait until the counter in buf is exactly expected, so a lost or an extra
 * update times out.
 */
static int wait_cntr_mem(void *buf, uint64_t expected)
{
	struct timespec a, b;
	uint64_t val;
	int ret;

	if (timeout >= 0)
		clock_gettime(CLOCK_MONOTONIC, &a);
	while (1) {
		ret = ft_hmem_copy_from(opts.iface, opts.device, &val, buf,
					sizeof(val));
		if (ret)
			return ret;
		if (val == expected)
			return 0;
		ft_force_progress();
		if (timeout >= 0) {
			clock_gettime(CLOCK_MONOTONIC, &b);
			if ((b.tv_sec - a.tv_sec) > timeout) {
				fprintf(stderr, "%ds timeout expired\n",
					timeout);
				return -FI_ENODATA;
			}
		}
	}
}

/*
 * No traffic updates the error counter, so set both counters after the traffic
 * and read them back from their memory.
 */
static int check_cntr_set(struct fid_cntr *cntr, void *cntr_ptr,
			  void *err_cntr_ptr)
{
	int ret;

	ret = fi_cntr_set(cntr, 0x1234);
	if (ret)
		return ret;

	ret = fi_cntr_seterr(cntr, 0x77);
	if (ret)
		return ret;

	ret = wait_cntr_mem(cntr_ptr, 0x1234);
	if (ret)
		return ret;

	return wait_cntr_mem(err_cntr_ptr, 0x77);
}

static int finalize(void)
{
	int ret;

	ret = ft_finalize();
	if (ret || !use_ext_mem)
		return ret;

	ret = check_cntr_set(txcntr, tx_cntr_ptr, tx_err_cntr_ptr);
	if (ret)
		return ret;

	return check_cntr_set(rxcntr, rx_cntr_ptr, rx_err_cntr_ptr);
}

static int open_cntr(struct fid_cntr **cntr, void **cntr_ptr,
		     void **err_cntr_ptr)
{
	struct fi_efa_ops_gda *gda_ops;
	struct fi_cntr_attr attr = {0};
	struct fi_efa_comp_cntr_init_attr efa_attr = {0};
	void *comp_buf = NULL, *err_buf = NULL;
	int ret;

	*cntr_ptr = NULL;
	*err_cntr_ptr = NULL;

	ret = fi_open_ops(&domain->fid, FI_EFA_GDA_OPS, 0,
			  (void **)&gda_ops, NULL);
	if (!ret) {
		attr.events = FI_CNTR_EVENTS_COMP;
		attr.wait_obj = FI_WAIT_UNSPEC;

		if (use_ext_mem) {
			ret = alloc_cntr_mem(&efa_attr.comp_cntr_ext_mem, &comp_buf);
			if (ret)
				return ret;

			ret = alloc_cntr_mem(&efa_attr.err_cntr_ext_mem, &err_buf);
			if (ret) {
				put_cntr_dmabuf(&efa_attr.comp_cntr_ext_mem);
				free_cntr_mem(comp_buf);
				return ret;
			}

			efa_attr.flags = FI_EFA_COMP_CNTR_INIT_WITH_COMP_EXTERNAL_MEM |
					 FI_EFA_COMP_CNTR_INIT_WITH_ERR_EXTERNAL_MEM;

			*cntr_ptr = comp_buf;
			*err_cntr_ptr = err_buf;
		}

		ret = gda_ops->cntr_open_ext(domain, &attr, cntr, NULL,
					     &efa_attr);
		if (use_ext_mem) {
			put_cntr_dmabuf(&efa_attr.comp_cntr_ext_mem);
			put_cntr_dmabuf(&efa_attr.err_cntr_ext_mem);
		}
	}

	if (ret) {
		FT_WARN("hw cntr open failed (%s)\n", fi_strerror(-ret));
		free_cntr_mem(comp_buf);
		free_cntr_mem(err_buf);
		return ret;
	}

	return FI_SUCCESS;
}

/*
 * Custom init that mirrors ft_init_fabric() but opens hw counters
 * and assigns them to the global txcntr/rxcntr before fi_enable.
 * ft_get_tx_comp/ft_get_rx_comp will then wait on hw counters
 * via ft_get_cntr_comp.
 */
static int init_fabric_with_hw_cntr(void)
{
	int ret;

	ret = ft_init();
	if (ret)
		return ret;

	ret = ft_init_oob();
	if (ret)
		return ret;

	if (oob_sock >= 0 && opts.dst_addr) {
		ret = ft_sock_sync(oob_sock, 0);
		if (ret)
			return ret;
	}


	/* hw cntr require API version >= 2.5 */
	ft_fiversion = FI_VERSION(2, 5);
	ret = ft_getinfo(hints, &fi);
	if (ret)
		return ret;

	if (fi->domain_attr->max_cntr_value == UINT64_MAX) {
		FT_INFO("Device does not support hw counters, skipping test");
		return -FI_ENODATA;
	}

	ret = ft_open_fabric_res();
	if (ret)
		return ret;

	ret = ft_alloc_active_res(fi);
	if (ret)
		return ret;

	/* Open counters and assign to globals
	 * so ft_get_tx/rx_comp routes through ft_get_cntr_comp.
	 * Clear CQ opts so completion path uses counters instead of CQs.
	 */
	opts.options |= FT_OPT_TX_CNTR | FT_OPT_RX_CNTR;
	opts.options &= ~(FT_OPT_TX_CQ | FT_OPT_RX_CQ);

	ret = open_cntr(&txcntr, &tx_cntr_ptr, &tx_err_cntr_ptr);
	if (ret) {
		FT_PRINTERR("open_cntr(tx)", ret);
		return ret;
	}

	ret = open_cntr(&rxcntr, &rx_cntr_ptr, &rx_err_cntr_ptr);
	if (ret) {
		FT_PRINTERR("open_cntr(rx)", ret);
		return ret;
	}

	ret = ft_enable_ep_recv();
	if (ret)
		return ret;

	if (oob_sock >= 0 && !opts.dst_addr) {
		ret = ft_sock_sync(oob_sock, 0);
		if (ret)
			return ret;
	}

	ret = ft_init_av();
	if (ret)
		return ret;

	return 0;
}

/*
 * When external memory is passed, read the cntr value directly.
 * Otherwise, fi_cntr_read is called.
 */
static inline int wait_cntr(void *cntr_ptr,
			    struct fid_cntr *cntr, uint64_t total)
{
	if (cntr_ptr)
		return wait_cntr_mem(cntr_ptr, total);

	ft_force_progress();
	return ft_get_cntr_comp(cntr, total, timeout);
}

/*
 * Custom pingpong that waits for completions by reading hw counter
 * pointers (tx_cntr_ptr / rx_cntr_ptr) directly, bypassing fi_cntr_read.
 * Falls back to ft_get_cntr_comp when pointers are not available.
 */
static int msg_pingpong(void)
{
	int ret, i;

	ret = ft_sync();
	if (ret)
		return ret;

	ft_start();
	if (opts.dst_addr) {
		for (i = 0; i < opts.iterations + opts.warmup_iterations; i++) {
			if (i == opts.warmup_iterations)
				ft_start();

			ret = ft_post_tx(ep, remote_fi_addr,
					 opts.transfer_size, NO_CQ_DATA,
					 &tx_ctx);
			if (ret)
				return ret;

			ret = wait_cntr(tx_cntr_ptr, txcntr, tx_seq);
			if (ret)
				return ret;

			ret = wait_cntr(rx_cntr_ptr, rxcntr, rx_seq);
			if (ret)
				return ret;

			ret = ft_post_rx(ep, rx_size, &rx_ctx);
			if (ret)
				return ret;
		}
	} else {
		for (i = 0; i < opts.iterations + opts.warmup_iterations; i++) {
			if (i == opts.warmup_iterations)
				ft_start();

			ret = wait_cntr(rx_cntr_ptr, rxcntr, rx_seq);
			if (ret)
				return ret;

			ret = ft_post_rx(ep, rx_size, &rx_ctx);
			if (ret)
				return ret;

			ret = ft_post_tx(ep, remote_fi_addr,
					 opts.transfer_size, NO_CQ_DATA,
					 &tx_ctx);
			if (ret)
				return ret;

			ret = wait_cntr(tx_cntr_ptr, txcntr, tx_seq);
			if (ret)
				return ret;
		}
	}
	ft_stop();

	show_perf(NULL, opts.transfer_size, opts.iterations, &start, &end, 2);
	return 0;
}

static int run_msg(void)
{
	int i, ret = 0;

	ret = init_fabric_with_hw_cntr();
	if (ret)
		return ret;

	if (!(opts.options & FT_OPT_SIZE)) {
		for (i = 0; i < TEST_CNT; i++) {
			if (!ft_use_size(i, opts.sizes_enabled))
				continue;
			opts.transfer_size = test_size[i].size;
			init_test(&opts, test_name, sizeof(test_name));
			ret = msg_pingpong();
			if (ret)
				goto out;
		}
	} else {
		init_test(&opts, test_name, sizeof(test_name));
		ret = msg_pingpong();
		if (ret)
			goto out;
	}

	ret = finalize();
out:
	return ret;
}

static int rma_write(void)
{
	int i, ret;

	ret = ft_sync();
	if (ret)
		return ret;

	ft_start();
	for (i = 0; i < opts.iterations; i++) {
		ret = fi_write(ep, tx_buf, opts.transfer_size, mr_desc,
			       remote_fi_addr, remote.addr, remote.key,
			       &tx_ctx);
		if (ret) {
			FT_PRINTERR("fi_write", ret);
			return ret;
		}
		tx_seq++;

		ret = wait_cntr(tx_cntr_ptr, txcntr, tx_seq);
		if (ret)
			return ret;
	}
	ft_stop();

	show_perf(NULL, opts.transfer_size, opts.iterations, &start, &end, 1);
	return 0;
}

/*
 * ft_exchange_keys() waits for its messages with fi_cntr_read(), which can't
 * read a counter in device memory. Exchange the keys over the OOB socket then.
 */
static int exchange_keys(void)
{
	char temp[FT_MAX_CTRL_MSG];
	struct fi_rma_iov *rma_iov = (struct fi_rma_iov *)temp;
	size_t key_size, len = FT_MAX_CTRL_MSG;
	int ret;

	if (!cntr_in_device_mem())
		return ft_exchange_keys(&remote);

	ret = ft_fill_rma_info(mr, rx_buf, rma_iov, &key_size, &len);
	if (ret)
		return ret;

	ret = ft_sock_send(oob_sock, temp, len);
	if (ret)
		return ret;

	ret = ft_sock_recv(oob_sock, temp, len);
	if (ret)
		return ret;

	return ft_get_rma_info(rma_iov, &remote, key_size);
}

static int run_rma(void)
{
	int i, ret = 0;

	ret = init_fabric_with_hw_cntr();
	if (ret)
		return ret;

	ret = exchange_keys();
	if (ret)
		return ret;

	if (!(opts.options & FT_OPT_SIZE)) {
		for (i = 0; i < TEST_CNT; i++) {
			if (!ft_use_size(i, opts.sizes_enabled))
				continue;
			opts.transfer_size = test_size[i].size;
			init_test(&opts, test_name, sizeof(test_name));
			ret = rma_write();
			if (ret)
				goto out;
		}
	} else {
		init_test(&opts, test_name, sizeof(test_name));
		ret = rma_write();
		if (ret)
			goto out;
	}

	ret = finalize();
out:
	return ret;
}

int main(int argc, char **argv)
{
	int op, ret;

	opts = INIT_OPTS;
	opts.rma_op = 0;
	opts.comp_method = FT_COMP_SPIN;

	hints = fi_allocinfo();
	if (!hints)
		return EXIT_FAILURE;

	int lopt_idx = 0;
	struct option long_opts[] = {
		{"external-mem", no_argument, NULL, LONG_OPT_EXTERNAL_MEM},
		{0, 0, 0, 0}
	};
	while ((op = getopt_long(argc, argv, "h" CS_OPTS INFO_OPTS BENCHMARK_OPTS
				 API_OPTS, long_opts, &lopt_idx)) != -1) {
		switch (op) {
		case LONG_OPT_EXTERNAL_MEM:
			use_ext_mem = true;
			break;
		default:
			if (!ft_parse_long_opts(op, optarg))
				continue;
			ft_parse_benchmark_opts(op, optarg);
			ft_parseinfo(op, optarg, hints, &opts);
			ft_parsecsopts(op, optarg, &opts);
			ret = ft_parse_api_opts(op, optarg, hints, &opts);
			if (ret)
				return ret;
			break;
		case '?':
		case 'h':
			ft_csusage(argv[0],
				   "Pingpong using EFA hardware counters.");
			ft_benchmark_usage();
			FT_PRINT_OPTS_USAGE("-o <op>",
				"op: msg|write (default: msg)");
			FT_PRINT_OPTS_USAGE("--external-mem",
				"use external user memory for hw counters, device memory with -D (needs -E)");
			ft_longopts_usage();
			return EXIT_FAILURE;
		}
	}

	if (optind < argc)
		opts.dst_addr = argv[optind];

	if (cntr_in_device_mem())
		opts.options |= FT_OPT_OOB_CTRL;

	hints->ep_attr->type = FI_EP_RDM;
	hints->caps |= FI_MSG;
	hints->domain_attr->mr_mode = opts.mr_mode;
	hints->domain_attr->threading = FI_THREAD_DOMAIN;
	hints->tx_attr->tclass = FI_TC_LOW_LATENCY;
	hints->addr_format = opts.address_format;
	hints->mode |= FI_CONTEXT | FI_CONTEXT2;

	if (opts.rma_op) {
		hints->caps |= FI_RMA;
		ret = run_rma();
	} else {
		ret = run_msg();
	}

	ft_free_res();
	return ft_exit_code(ret);
}
