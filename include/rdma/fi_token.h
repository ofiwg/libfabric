/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright (c) 2026 IBM Corporation. All rights reserved. */

#ifndef FI_TOKEN_H
#define FI_TOKEN_H

#include <rdma/fabric.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_rma.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Remote memory tokens.  See fi_token(3).
 *
 * A token names a range of a registered memory region as a printable string
 * that one process hands to another, possibly through processes that only
 * forward it, so that the receiver can write or read the range with the RMA
 * calls.  It carries everything the receiver needs: the owner's endpoint
 * name, the protocol the owner's endpoint speaks, the region's key, and the
 * range's address as the owner's provider interprets it.
 *
 *   <base>:<size>:ofi1:<wire>:<address>:<key>[:<auth>]
 *
 * A receiver whose endpoint speaks the same protocol resolves the token into
 * an fi_addr_t and a struct fi_rma_iov, which it passes to fi_write() or
 * fi_read() unchanged.
 */

/* The longest token, with its terminating NUL. */
#define FI_TOKEN_MAX	640

int fi_mr_token(const struct fi_info *info, struct fid_ep *ep,
		struct fid_mr *mr, const void *mr_buf, uint64_t offset,
		uint64_t len, uint64_t flags, char *token, size_t *token_len);

int fi_token_match(const struct fi_info *info, const char *token,
		   size_t token_len, uint64_t flags);

int fi_token_resolve(const struct fi_info *info, struct fid_av *av,
		     const char *token, size_t token_len, uint64_t flags,
		     fi_addr_t *fi_addr, struct fi_rma_iov *rma_iov);

#ifdef __cplusplus
}
#endif

#endif /* FI_TOKEN_H */
