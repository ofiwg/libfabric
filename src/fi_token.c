/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright (c) 2026 IBM Corporation. All rights reserved. */

/*
 * Remote memory tokens: see fi_token(3).
 *
 *   <base>:<size>:ofi1:<wire>:<address>:<key>[:<auth>]
 *
 * Every field but the tag and the wire is lowercase hex.  The wire is
 * <name>.<version>: a protocol name from the table below and the endpoint's
 * protocol_version in hex.  The address is the owner's fi_getname() bytes.
 * The auth field is reserved for authorization keys: this version neither
 * writes it nor resolves a token that carries one.
 */

#include "config.h"

#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "ofi.h"
#include "ofi_net.h"
#include <rdma/fabric.h>
#include <rdma/fi_cm.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_errno.h>
#include <rdma/fi_token.h>

#define TOKEN_TAG	"ofi1"
#define TOKEN_TAG_LEN	4
#define TOKEN_FIELDS	7
#define TOKEN_U64_MAX	16	/* hex digits of base, size and key */
#define TOKEN_NAME_MAX	31	/* protocol name in a wire */
#define TOKEN_VER_MAX	8	/* hex digits of a protocol version */
#define TOKEN_WIRE_MAX	(TOKEN_NAME_MAX + 1 + TOKEN_VER_MAX + 1)
#define TOKEN_ADDR_MAX	192	/* bytes */
#define TOKEN_AUTH_MAX	64	/* bytes */

/* The longest token, its six colons and its NUL counted. */
#define TOKEN_LEN_MAX	(3 * TOKEN_U64_MAX + TOKEN_TAG_LEN +		\
			 (TOKEN_WIRE_MAX - 1) + 2 * TOKEN_ADDR_MAX +	\
			 2 * TOKEN_AUTH_MAX + 6 + 1)
#if TOKEN_LEN_MAX > FI_TOKEN_MAX
#error "FI_TOKEN_MAX is shorter than the longest token"
#endif

struct ofi_token {
	uint64_t	base;
	uint64_t	size;
	char		wire[TOKEN_WIRE_MAX];
	uint8_t		addr[TOKEN_ADDR_MAX];
	size_t		addr_len;
	uint64_t	key;
	bool		has_auth;
};

/*
 * The protocol names a wire may carry.  They are part of the token format:
 * an entry is added when a protocol is, and never changed.  A protocol
 * without an entry, FI_PROTO_UNSPEC among them, cannot carry tokens.
 */
static const char *const token_proto_names[] = {
	[FI_PROTO_RDMA_CM_IB_RC]	= "rdma_cm_ib_rc",
	[FI_PROTO_IWARP]		= "iwarp",
	[FI_PROTO_IB_UD]		= "ib_ud",
	[FI_PROTO_UDP]			= "udp",
	[FI_PROTO_SOCK_TCP]		= "sock_tcp",
	[FI_PROTO_IWARP_RDM]		= "iwarp_rdm",
	[FI_PROTO_IB_RDM]		= "ib_rdm",
	[FI_PROTO_GNI]			= "gni",
	[FI_PROTO_RXM]			= "rxm",
	[FI_PROTO_RXD]			= "rxd",
	[FI_PROTO_MLX]			= "mlx",
	[FI_PROTO_NETWORKDIRECT]	= "networkdirect",
	[FI_PROTO_PSMX2]		= "psmx2",
	[FI_PROTO_SHM]			= "shm",
	[FI_PROTO_MRAIL]		= "mrail",
	[FI_PROTO_RSTREAM]		= "rstream",
	[FI_PROTO_RDMA_CM_IB_XRC]	= "rdma_cm_ib_xrc",
	[FI_PROTO_EFA]			= "efa",
	[FI_PROTO_PSMX3]		= "psmx3",
	[FI_PROTO_RXM_TCP]		= "rxm_tcp",
	[FI_PROTO_OPX]			= "opx",
	[FI_PROTO_CXI]			= "cxi",
	[FI_PROTO_XNET]			= "xnet",
	[FI_PROTO_COLL]			= "coll",
	[FI_PROTO_UCX]			= "ucx",
	[FI_PROTO_SM2]			= "sm2",
	[FI_PROTO_CXI_RNR]		= "cxi_rnr",
	[FI_PROTO_LPP]			= "lpp",
	[FI_PROTO_LNX]			= "lnx",
};

static int token_wire(const struct fi_info *info, char *wire)
{
	const char *name = NULL;
	uint32_t proto;

	if (!info->ep_attr)
		return -FI_EINVAL;
	/* a writer reaches the owner through an AV, so only reliable
	 * datagram endpoints carry tokens */
	if (info->ep_attr->type != FI_EP_RDM)
		return -FI_EOPNOTSUPP;

	proto = info->ep_attr->protocol;
	if (proto < ARRAY_SIZE(token_proto_names))
		name = token_proto_names[proto];
	if (!name)
		return -FI_EOPNOTSUPP;

	snprintf(wire, TOKEN_WIRE_MAX, "%s.%x", name,
		 info->ep_attr->protocol_version);
	return 0;
}

/* Whether regions are addressed by virtual address rather than by offset. */
static bool token_virt_addr(const struct fi_info *info)
{
	int mode = info->domain_attr->mr_mode;

	/* the pre-1.5 FI_MR_BASIC mode implies FI_MR_VIRT_ADDR */
	if (mode == OFI_MR_BASIC)
		return true;
	return mode & FI_MR_VIRT_ADDR;
}

/*
 * Whether a name can be inserted into an AV of the given format and reached
 * there.  For the sockaddr formats, the name's family must be one the format
 * takes, its length must be that family's, and it must not be a wildcard
 * address, which no peer can send to.  Names in the other formats are
 * opaque here: the wire is what says the owner is reachable.
 */
static bool token_name_usable(uint32_t addr_format, const uint8_t *addr,
			      size_t addr_len)
{
	struct sockaddr_storage ss;
	size_t family_len;
	bool takes;

	switch (addr_format) {
	case FI_SOCKADDR:
	case FI_SOCKADDR_IP:
	case FI_SOCKADDR_IN:
	case FI_SOCKADDR_IN6:
	case FI_SOCKADDR_IB:
		break;
	default:
		return true;
	}

	if (addr_len < sizeof(struct sockaddr) || addr_len > sizeof(ss))
		return false;
	memset(&ss, 0, sizeof(ss));
	memcpy(&ss, addr, addr_len);

	switch (ss.ss_family) {
	case AF_INET:
		family_len = sizeof(struct sockaddr_in);
		takes = addr_format == FI_SOCKADDR ||
			addr_format == FI_SOCKADDR_IP ||
			addr_format == FI_SOCKADDR_IN;
		break;
	case AF_INET6:
		family_len = sizeof(struct sockaddr_in6);
		takes = addr_format == FI_SOCKADDR ||
			addr_format == FI_SOCKADDR_IP ||
			addr_format == FI_SOCKADDR_IN6;
		break;
	case AF_IB:
		family_len = sizeof(struct ofi_sockaddr_ib);
		takes = addr_format == FI_SOCKADDR ||
			addr_format == FI_SOCKADDR_IB;
		break;
	default:
		return false;
	}

	return takes && addr_len == family_len &&
	       !ofi_is_any_addr((struct sockaddr *) &ss);
}

static int token_hexval(char c)
{
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'a' && c <= 'f')
		return c - 'a' + 10;
	return -1;
}

static bool token_parse_u64(const char *s, size_t len, uint64_t *out)
{
	uint64_t v = 0;
	size_t i;
	int d;

	if (len == 0 || len > 16)
		return false;
	for (i = 0; i < len; i++) {
		d = token_hexval(s[i]);
		if (d < 0)
			return false;
		v = (v << 4) | (uint64_t) d;
	}
	*out = v;
	return true;
}

/* Hex digits into bytes: an even, nonzero count, at most max bytes. */
static bool token_parse_bytes(const char *s, size_t len, uint8_t *out,
			      size_t max, size_t *n)
{
	size_t i;
	int hi, lo;

	if (len == 0 || len % 2 || len / 2 > max)
		return false;
	for (i = 0; i < len / 2; i++) {
		hi = token_hexval(s[2 * i]);
		lo = token_hexval(s[2 * i + 1]);
		if (hi < 0 || lo < 0)
			return false;
		out[i] = (uint8_t) ((hi << 4) | lo);
	}
	*n = len / 2;
	return true;
}

/* <name>.<version>: 1 to 31 of [a-z0-9_], a dot, 1 to 8 hex digits. */
static bool token_wire_valid(const char *w, size_t len)
{
	size_t i = 0, j;

	while (i < len && ((w[i] >= 'a' && w[i] <= 'z') ||
			   (w[i] >= '0' && w[i] <= '9') || w[i] == '_'))
		i++;
	if (i == 0 || i > TOKEN_NAME_MAX || i == len || w[i] != '.')
		return false;
	if (len - i - 1 == 0 || len - i - 1 > TOKEN_VER_MAX)
		return false;
	for (j = i + 1; j < len; j++) {
		if (token_hexval(w[j]) < 0)
			return false;
	}
	return true;
}

static int token_parse(const char *s, size_t len, struct ofi_token *tok)
{
	const char *f[TOKEN_FIELDS];
	size_t fl[TOKEN_FIELDS];
	uint8_t auth[TOKEN_AUTH_MAX];
	size_t i, n = 0, start = 0, auth_len;

	len = strnlen(s, len);
	if (len >= FI_TOKEN_MAX)
		return -FI_EINVAL;

	for (i = 0; i <= len; i++) {
		if (i < len && s[i] != ':')
			continue;
		if (n == TOKEN_FIELDS)
			return -FI_EINVAL;
		f[n] = s + start;
		fl[n] = i - start;
		n++;
		start = i + 1;
	}
	if (n != TOKEN_FIELDS - 1 && n != TOKEN_FIELDS)
		return -FI_EINVAL;

	if (fl[2] != TOKEN_TAG_LEN || memcmp(f[2], TOKEN_TAG, fl[2]) ||
	    !token_wire_valid(f[3], fl[3]))
		return -FI_EINVAL;

	memset(tok, 0, sizeof(*tok));
	if (!token_parse_u64(f[0], fl[0], &tok->base) ||
	    !token_parse_u64(f[1], fl[1], &tok->size) ||
	    !token_parse_bytes(f[4], fl[4], tok->addr, TOKEN_ADDR_MAX,
			       &tok->addr_len) ||
	    !token_parse_u64(f[5], fl[5], &tok->key))
		return -FI_EINVAL;

	/* the auth field is only recognized: a well-formed one makes the
	 * token one this version cannot use, a malformed one an invalid one */
	if (n == TOKEN_FIELDS) {
		if (!token_parse_bytes(f[6], fl[6], auth, TOKEN_AUTH_MAX,
				       &auth_len))
			return -FI_EINVAL;
		tok->has_auth = true;
	}

	memcpy(tok->wire, f[3], fl[3]);
	tok->wire[fl[3]] = '\0';
	return 0;
}

static size_t token_put_bytes(char *out, const uint8_t *b, size_t n)
{
	static const char digits[] = "0123456789abcdef";
	size_t i;

	for (i = 0; i < n; i++) {
		out[2 * i] = digits[b[i] >> 4];
		out[2 * i + 1] = digits[b[i] & 0xf];
	}
	return 2 * n;
}

/*
 * Format into out, FI_TOKEN_MAX bytes, which TOKEN_LEN_MAX says is enough
 * for any wire and any address of up to TOKEN_ADDR_MAX bytes.  Returns the
 * length, its NUL not counted.
 */
static size_t token_format(const struct ofi_token *tok, char *out)
{
	size_t pos;

	assert(tok->addr_len <= TOKEN_ADDR_MAX && !tok->has_auth);
	pos = snprintf(out, FI_TOKEN_MAX, "%" PRIx64 ":%" PRIx64 ":%s:%s:",
		       tok->base, tok->size, TOKEN_TAG, tok->wire);
	pos += token_put_bytes(out + pos, tok->addr, tok->addr_len);
	pos += snprintf(out + pos, FI_TOKEN_MAX - pos, ":%" PRIx64, tok->key);
	assert(pos < FI_TOKEN_MAX);
	return pos;
}

__attribute__((visibility ("default"),EXTERNALLY_VISIBLE))
int DEFAULT_SYMVER_PRE(fi_mr_token)(const struct fi_info *info,
		struct fid_ep *ep, struct fid_mr *mr, const void *mr_buf,
		uint64_t offset, uint64_t len, uint64_t flags,
		char *token, size_t *token_len)
{
	struct ofi_token tok;
	char out[FI_TOKEN_MAX];
	size_t addr_len, n;
	int ret;

	if (!info || !info->domain_attr || !ep || !mr || !token_len ||
	    (*token_len && !token))
		return -FI_EINVAL;
	if (flags)
		return -FI_EBADFLAGS;
	if (!len)
		return -FI_EINVAL;

	/* a raw key does not fit the key field */
	if ((info->domain_attr->mr_mode & FI_MR_RAW) ||
	    info->domain_attr->mr_key_size > sizeof(uint64_t))
		return -FI_EOPNOTSUPP;

	memset(&tok, 0, sizeof(tok));
	ret = token_wire(info, tok.wire);
	if (ret)
		return ret;

	if (token_virt_addr(info)) {
		if (!mr_buf || offset > UINT64_MAX - (uintptr_t) mr_buf)
			return -FI_EINVAL;
		tok.base = (uintptr_t) mr_buf + offset;
	} else {
		tok.base = offset;
	}
	if (len > UINT64_MAX - tok.base)
		return -FI_EINVAL;
	tok.size = len;

	tok.key = fi_mr_key(mr);
	if (tok.key == FI_KEY_NOTAVAIL)
		return -FI_ENOKEY;

	addr_len = sizeof(tok.addr);
	ret = fi_getname(&ep->fid, tok.addr, &addr_len);
	if (ret == -FI_ETOOSMALL)
		return -FI_EOPNOTSUPP;	/* longer than a token carries */
	if (ret)
		return ret;
	if (!addr_len ||
	    !token_name_usable(info->addr_format, tok.addr, addr_len))
		return -FI_EADDRNOTAVAIL;
	tok.addr_len = addr_len;

	n = token_format(&tok, out);
	if (n + 1 > *token_len) {
		if (*token_len)
			token[0] = '\0';
		*token_len = n + 1;
		return -FI_ETOOSMALL;
	}
	memcpy(token, out, n + 1);
	*token_len = n + 1;
	return 0;
}
DEFAULT_SYMVER(fi_mr_token_, fi_mr_token, FABRIC_1.12);

/* Parse a token and check that an endpoint described by info can use it. */
static int token_check(const struct fi_info *info, const char *token,
		       size_t token_len, uint64_t flags, struct ofi_token *tok)
{
	char wire[TOKEN_WIRE_MAX];
	int ret;

	if (!info || !token)
		return -FI_EINVAL;
	if (flags)
		return -FI_EBADFLAGS;

	ret = token_parse(token, token_len, tok);
	if (ret)
		return ret;

	ret = token_wire(info, wire);
	if (ret)
		return ret;
	if (strcmp(wire, tok->wire))
		return -FI_ENOPROTOOPT;

	if (!token_name_usable(info->addr_format, tok->addr, tok->addr_len))
		return -FI_EADDRNOTAVAIL;

	/* reserved for authorization keys; see fi_token(3) */
	if (tok->has_auth)
		return -FI_EOPNOTSUPP;

	return 0;
}

__attribute__((visibility ("default"),EXTERNALLY_VISIBLE))
int DEFAULT_SYMVER_PRE(fi_token_match)(const struct fi_info *info,
		const char *token, size_t token_len, uint64_t flags)
{
	struct ofi_token tok;

	return token_check(info, token, token_len, flags, &tok);
}
DEFAULT_SYMVER(fi_token_match_, fi_token_match, FABRIC_1.12);

__attribute__((visibility ("default"),EXTERNALLY_VISIBLE))
int DEFAULT_SYMVER_PRE(fi_token_resolve)(const struct fi_info *info,
		struct fid_av *av, const char *token, size_t token_len,
		uint64_t flags, fi_addr_t *fi_addr, struct fi_rma_iov *rma_iov)
{
	struct ofi_token tok;
	int ret;

	if (!av || !fi_addr || !rma_iov)
		return -FI_EINVAL;

	ret = token_check(info, token, token_len, flags, &tok);
	if (ret)
		return ret;
	if (tok.size > SIZE_MAX)
		return -FI_EINVAL;

	/* tok.addr is zero past addr_len, so a provider that reads a fixed
	 * size never reads past it */
	ret = fi_av_insert(av, tok.addr, 1, fi_addr, 0, NULL);
	if (ret < 0)
		return ret;
	if (ret != 1)
		return -FI_EADDRNOTAVAIL;

	rma_iov->addr = tok.base;
	rma_iov->len = (size_t) tok.size;
	rma_iov->key = tok.key;
	return 0;
}
DEFAULT_SYMVER(fi_token_resolve_, fi_token_resolve, FABRIC_1.12);
