/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright (c) 2026 IBM Corporation. All rights reserved. */

/*
 * Remote memory tokens, fi_token(3).  The server lends a window of a memory
 * region of its own by sending the client a token for it, and nothing else:
 * no address, no key.  The client resolves the token, writes the first half
 * of the window and reads the second.  The server checks that the write
 * landed in the window and nowhere around it.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <getopt.h>

#include <rdma/fi_errno.h>
#include <rdma/fi_token.h>

#include <shared.h>

#define WIN_OFS		256	/* where the window starts in the region */
#define WIN_LEN		4096
#define HALF		(WIN_LEN / 2)
#define WBUF_LEN	(WIN_OFS + WIN_LEN + 256)
#define FILL		0x5a
#define TOKEN_MR_KEY	(FT_MR_KEY + 0x100)

static char *wbuf;
static struct fid_mr *wmr;
static void *wdesc;
static char token[FI_TOKEN_MAX];

static uint64_t rma_addr(const void *buf, uint64_t ofs)
{
	return (fi->domain_attr->mr_mode & FI_MR_VIRT_ADDR) ?
		(uintptr_t) buf + ofs : ofs;
}

/*
 * The read half holds a pattern of its own.  Its bytes have the high bit
 * set, which ft_fill_buf()'s alphanumerics in the write half and FILL never
 * have, so a read or write of the wrong half cannot pass.
 */
static char read_pattern(size_t i)
{
	return (char) (0x80 | ((i * 7) & 0x7f));
}

static void fill_read_half(char *p)
{
	size_t i;

	for (i = 0; i < HALF; i++)
		p[i] = read_pattern(i);
}

static int check_read_half(const char *p)
{
	size_t i;

	for (i = 0; i < HALF; i++) {
		if (p[i] != read_pattern(i)) {
			FT_ERR("read half, byte %zu: 0x%02x, expected 0x%02x", i,
			       (unsigned char) p[i],
			       (unsigned char) read_pattern(i));
			return -FI_EOTHER;
		}
	}
	return 0;
}

/* Whether this endpoint can make tokens: both sides ask before the test
 * exchanges anything, so that both skip together. */
static int probe(void)
{
	char t[FI_TOKEN_MAX];
	size_t len = sizeof(t);
	int ret;

	ret = fi_mr_token(fi, ep, mr, rma_addr(rx_buf, 0), 1, 0, t, &len);
	if (ret == -FI_EOPNOTSUPP) {
		fprintf(stderr, "%s cannot carry tokens\n",
			fi->fabric_attr->prov_name);
		return -FI_ENOSYS;
	}
	/* only the server lends, so only its endpoint needs a name peers
	 * can reach */
	if (ret == -FI_EADDRNOTAVAIL && opts.dst_addr)
		return 0;
	if (ret == -FI_EADDRNOTAVAIL)
		fprintf(stderr, "the endpoint is bound to a wildcard address; "
			"give the server one with -s\n");
	if (ret) {
		FT_PRINTERR("fi_mr_token", ret);
		return ret;
	}
	ret = fi_token_match(fi, t, strlen(t), 0);
	if (ret) {
		FT_PRINTERR("fi_token_match (own token)", ret);
		return ret;
	}
	return 0;
}

/* Copy tok into out with field idx replaced by val, or, when val is NULL,
 * with the fields from idx on dropped. */
static void edit_field(const char *tok, int idx, const char *val, char *out)
{
	const char *p = tok;
	int i;

	for (i = 0; i < idx; i++)
		p = strchr(p, ':') + 1;
	memcpy(out, tok, p - tok);
	out[p - tok] = '\0';
	if (!val) {
		out[p - tok - 1] = '\0';
		return;
	}
	strcat(out, val);
	p = strchr(p, ':');
	if (p)
		strcat(out, p);
}

static int expect(const char *what, int got, int want)
{
	if (got == want)
		return 0;
	FT_ERR("%s: got %d (%s), expected %d (%s)", what, got,
	       fi_strerror(-got), want, fi_strerror(-want));
	return -FI_EOTHER;
}

/* Tokens an endpoint must turn down. */
static int check_rejects(void)
{
	char bad[FI_TOKEN_MAX + 16];
	fi_addr_t addr;
	struct fi_rma_iov rma;
	int ret;

	ret = fi_token_match(fi, token, strlen(token), 1);
	if (expect("flags", ret, -FI_EBADFLAGS))
		return -FI_EOTHER;

	edit_field(token, 2, "ofi2", bad);
	ret = fi_token_match(fi, bad, strlen(bad), 0);
	if (expect("another tag", ret, -FI_EINVAL))
		return -FI_EOTHER;

	edit_field(token, 3, "none.1", bad);
	ret = fi_token_match(fi, bad, strlen(bad), 0);
	if (expect("another wire", ret, -FI_ENOPROTOOPT))
		return -FI_EOTHER;

	edit_field(token, 5, NULL, bad);
	ret = fi_token_match(fi, bad, strlen(bad), 0);
	if (expect("no key", ret, -FI_EINVAL))
		return -FI_EOTHER;

	snprintf(bad, sizeof(bad), "%s:00", token);
	ret = fi_token_resolve(fi, av, bad, strlen(bad), 0, &addr, &rma);
	if (expect("an auth field", ret, -FI_EOPNOTSUPP))
		return -FI_EOTHER;

	return 0;
}

static int run_server(void)
{
	char shortbuf[8];
	size_t len;
	int ret, i;

	wbuf = calloc(1, WBUF_LEN);
	if (!wbuf)
		return -FI_ENOMEM;
	memset(wbuf, FILL, WBUF_LEN);
	fill_read_half(wbuf + WIN_OFS + HALF);

	ret = ft_reg_mr(fi, wbuf, WBUF_LEN, FI_REMOTE_READ | FI_REMOTE_WRITE,
			TOKEN_MR_KEY, FI_HMEM_SYSTEM, 0, &wmr, &wdesc);
	if (ret)
		return ret;

	if (fi->domain_attr->mr_mode & FI_MR_VIRT_ADDR) {
		len = sizeof(token);
		ret = fi_mr_token(fi, ep, wmr, 0, WIN_LEN, 0, token, &len);
		ret = expect("fi_mr_token with zero virtual address", ret,
			     -FI_EINVAL);
		if (ret)
			return ret;
	}

	len = sizeof(shortbuf);
	ret = fi_mr_token(fi, ep, wmr, rma_addr(wbuf, WIN_OFS), WIN_LEN, 0,
			  shortbuf, &len);
	ret = expect("fi_mr_token into a short buffer", ret, -FI_ETOOSMALL);
	if (ret)
		return ret;
	if (shortbuf[0] || len <= sizeof(shortbuf)) {
		FT_ERR("short buffer: \"%s\", needs %zu", shortbuf, len);
		return -FI_EOTHER;
	}

	len = sizeof(token);
	ret = fi_mr_token(fi, ep, wmr, rma_addr(wbuf, WIN_OFS), WIN_LEN, 0,
			  token, &len);
	if (ret) {
		FT_PRINTERR("fi_mr_token", ret);
		return ret;
	}
	if (len != strlen(token) + 1) {
		FT_ERR("token length %zu, string length %zu", len,
		       strlen(token));
		return -FI_EOTHER;
	}
	printf("token: %s\n", token);

	memcpy(tx_buf + ft_tx_prefix_size(), token, len);
	ret = ft_tx(ep, remote_fi_addr, len + ft_tx_prefix_size(), &tx_ctx);
	if (ret)
		return ret;

	/* the client syncs once its write has completed */
	ret = ft_sync();
	if (ret)
		return ret;

	ret = ft_check_buf(wbuf + WIN_OFS, HALF);
	if (ret) {
		FT_ERR("the write did not land in the window");
		return ret;
	}
	ret = check_read_half(wbuf + WIN_OFS + HALF);
	if (ret) {
		FT_ERR("the read half of the window changed");
		return ret;
	}
	for (i = 0; i < WBUF_LEN; i++) {
		if (i >= WIN_OFS && i < WIN_OFS + WIN_LEN)
			continue;
		if (wbuf[i] != FILL) {
			FT_ERR("byte %d, outside the window, changed", i);
			return -FI_EOTHER;
		}
	}
	printf("the window holds the client's write, and nothing around "
	       "it changed\n");
	return 0;
}

static int run_client(void)
{
	struct fi_rma_iov rma;
	fi_addr_t addr;
	size_t len;
	int ret;

	ret = ft_get_rx_comp(rx_seq);
	if (ret)
		return ret;
	len = strnlen(rx_buf + ft_rx_prefix_size(), sizeof(token) - 1);
	memcpy(token, rx_buf + ft_rx_prefix_size(), len);
	token[len] = '\0';
	ret = ft_post_rx(ep, rx_size, &rx_ctx);
	if (ret)
		return ret;
	printf("token: %s\n", token);

	ret = fi_token_match(fi, token, len, 0);
	if (ret) {
		FT_PRINTERR("fi_token_match", ret);
		return ret;
	}
	ret = check_rejects();
	if (ret)
		return ret;

	ret = fi_token_resolve(fi, av, token, len, 0, &addr, &rma);
	if (ret) {
		FT_PRINTERR("fi_token_resolve", ret);
		return ret;
	}
	if (rma.len != WIN_LEN) {
		FT_ERR("resolved length %zu, expected %d", rma.len, WIN_LEN);
		return -FI_EOTHER;
	}

	ret = ft_fill_buf(tx_buf, HALF);
	if (ret)
		return ret;
	FT_POST(fi_write, ft_progress, txcq, tx_seq, &tx_cq_cntr, "fi_write",
		ep, tx_buf, HALF, mr_desc, addr, rma.addr, rma.key, &tx_ctx);
	ret = ft_get_tx_comp(tx_seq);
	if (ret)
		return ret;
	printf("wrote the first half of the window\n");

	memset(tx_buf, 0, HALF);
	FT_POST(fi_read, ft_progress, txcq, tx_seq, &tx_cq_cntr, "fi_read",
		ep, tx_buf, HALF, mr_desc, addr, rma.addr + HALF, rma.key,
		&tx_ctx);
	ret = ft_get_tx_comp(tx_seq);
	if (ret)
		return ret;
	ret = check_read_half(tx_buf);
	if (ret) {
		FT_ERR("the read returned the wrong data");
		return ret;
	}
	printf("read the second half of the window\n");

	return ft_sync();
}

static int run_test(void)
{
	int ret;

	ret = ft_init_fabric();
	if (ret)
		return ret;

	ret = probe();
	if (ret)
		return ret;

	ret = opts.dst_addr ? run_client() : run_server();
	if (ret)
		return ret;

	return ft_finalize();
}

int main(int argc, char **argv)
{
	int op, ret, cleanup_ret;

	opts = INIT_OPTS;
	opts.options |= FT_OPT_SIZE;
	opts.transfer_size = HALF;

	hints = fi_allocinfo();
	if (!hints)
		return EXIT_FAILURE;

	while ((op = getopt(argc, argv, "h" ADDR_OPTS INFO_OPTS)) != -1) {
		switch (op) {
		default:
			ft_parse_addr_opts(op, optarg, &opts);
			ft_parseinfo(op, optarg, hints, &opts);
			break;
		case '?':
		case 'h':
			ft_usage(argv[0], "Lend a window of memory by token "
				 "and write and read it.");
			return EXIT_FAILURE;
		}
	}

	if (optind < argc)
		opts.dst_addr = argv[optind];

	if (opts.iface != FI_HMEM_SYSTEM) {
		fprintf(stderr, "this test uses system memory only\n");
		return EXIT_FAILURE;
	}

	hints->ep_attr->type = FI_EP_RDM;
	hints->caps = FI_MSG | FI_RMA;
	hints->mode = FI_CONTEXT | FI_CONTEXT2;
	/* the server checks the window once the client's write has completed
	 * and the two have synced, which needs delivery complete (as in
	 * fi_rma_bw) */
	hints->tx_attr->op_flags |= FI_DELIVERY_COMPLETE;
	hints->domain_attr->mr_mode = opts.mr_mode;
	hints->addr_format = opts.address_format;

	ret = run_test();

	if (wmr)
		FT_CLOSE_FID(wmr);
	cleanup_ret = ft_free_res();
	free(wbuf);
	return ft_exit_code(ret ? ret : cleanup_ret);
}
