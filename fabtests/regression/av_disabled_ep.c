/*
 * Copyright (c) 2026 Dezhen Lu.  All rights reserved.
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

/*
 * The AV that an endpoint is bound to must accept fi_av_insert() and
 * fi_av_remove() before the endpoint is enabled, and other endpoints bound
 * to it must be able to use it.
 */

#include <stdio.h>
#include <stdlib.h>
#include <getopt.h>

#include <rdma/fi_cm.h>

#include "shared.h"

/* sockets returns -FI_EINVAL for a peer that it never connected to */
static int remove_peer(fi_addr_t addr)
{
	int ret;

	ret = fi_av_remove(av, &addr, 1, 0);
	if (ret == -FI_EINVAL)
		return 0;
	if (ret)
		FT_PRINTERR("fi_av_remove", ret);
	return ret;
}

/* An enabled endpoint on the same AV maps a peer when it first sends to it */
static int send_from_second_ep(void)
{
	struct fid_ep *ep2;
	char name[FT_MAX_CTRL_MSG];
	size_t len = sizeof(name);
	fi_addr_t addr;
	char msg = 0;
	int ret;

	ret = fi_endpoint(domain, fi, &ep2, NULL);
	if (ret) {
		FT_PRINTERR("fi_endpoint", ret);
		return ret;
	}

	FT_EP_BIND(ep2, av, 0);
	FT_EP_BIND(ep2, txcq, FI_TRANSMIT | FI_RECV);

	ret = fi_enable(ep2);
	if (ret) {
		FT_PRINTERR("fi_enable", ret);
		goto close;
	}

	ret = fi_getname(&ep2->fid, name, &len);
	if (ret) {
		FT_PRINTERR("fi_getname", ret);
		goto close;
	}

	ret = fi_av_insert(av, name, 1, &addr, 0, NULL);
	if (ret != 1) {
		FT_ERR("fi_av_insert returned %d", ret);
		ret = -FI_EOTHER;
		goto close;
	}

	/* -FI_EAGAIN is expected while the provider sets up the peer */
	ret = (int) fi_inject(ep2, &msg, sizeof(msg), addr);
	if (ret && ret != -FI_EAGAIN) {
		FT_PRINTERR("fi_inject", ret);
		goto close;
	}

	ret = remove_peer(addr);
close:
	FT_CLOSE_FID(ep2);
	return ret;
}

static int run(void)
{
	fi_addr_t addr;
	int ret;

	ret = ft_getinfo(hints, &fi);
	if (ret)
		return ret;

	/* some providers ignore the node, leaving no address to insert */
	if (!fi->dest_addr)
		return -FI_ENODATA;

	ret = ft_open_fabric_res();
	if (ret)
		return ret;

	av_attr.type = fi->domain_attr->av_type;
	ret = fi_av_open(domain, &av_attr, &av, NULL);
	if (ret) {
		FT_PRINTERR("fi_av_open", ret);
		return ret;
	}

	ret = fi_endpoint(domain, fi, &ep, NULL);
	if (ret) {
		FT_PRINTERR("fi_endpoint", ret);
		return ret;
	}

	FT_EP_BIND(ep, av, 0);

	ret = fi_av_insert(av, fi->dest_addr, 1, &addr, 0, NULL);
	if (ret != 1) {
		FT_ERR("fi_av_insert returned %d", ret);
		return -FI_EOTHER;
	}

	ret = remove_peer(addr);
	if (ret)
		return ret;

	ret = fi_cq_open(domain, &cq_attr, &txcq, NULL);
	if (ret) {
		FT_PRINTERR("fi_cq_open", ret);
		return ret;
	}

	ret = send_from_second_ep();
	if (ret)
		return ret;

	/* The endpoint must still be usable */
	FT_EP_BIND(ep, txcq, FI_TRANSMIT | FI_RECV);

	ret = fi_enable(ep);
	if (ret)
		FT_PRINTERR("fi_enable", ret);

	return ret;
}

int main(int argc, char **argv)
{
	int op, ret;

	opts = INIT_OPTS;
	/* The peer is only inserted, nothing is ever sent to it */
	opts.dst_addr = "127.0.0.1";

	hints = fi_allocinfo();
	if (!hints)
		return EXIT_FAILURE;

	while ((op = getopt(argc, argv, "p:h")) != -1) {
		switch (op) {
		case 'p':
			hints->fabric_attr->prov_name = strdup(optarg);
			break;
		case '?':
		case 'h':
			FT_PRINT_OPTS_USAGE("-p <provider>",
					    "specific provider name eg shm");
			return EXIT_FAILURE;
		}
	}

	hints->ep_attr->type = FI_EP_RDM;
	hints->caps = FI_MSG;
	hints->mode = FI_CONTEXT | FI_CONTEXT2;
	hints->domain_attr->mr_mode = opts.mr_mode;

	ret = run();

	ft_free_res();
	return ft_exit_code(ret);
}
