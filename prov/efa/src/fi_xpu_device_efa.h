/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. */

#ifndef FI_XPU_DEVICE_EFA_H
#define FI_XPU_DEVICE_EFA_H

/*
 * EFA provider - XPU device-side layouts.
 *
 * The host export calls fill in the endpoint, CQ and counter handles below
 * and copy them to device memory. The structs are defined only so the device
 * functions inline; consumers MUST treat handles as opaque and call only the
 * fi_xpu_* dispatch functions.
 *
 * The peer and MR descriptor are values, not handles: the host gets each with
 * an fi_*() call and copies it to the device, and the kernel passes it to the
 * data transfer calls. Their sizes are fi_xpu_ctx_query()'s av_addr_size and
 * mr_desc_size.
 */

#include <stdint.h>
#include <stddef.h>
#include <rdma/fi_xpu.h>

/*
 * Opaque device handle layouts — exported by the host-side functions
 */
/*
 * One NIC work queue. The cursors are 32-bit slot numbers that only move
 * forwards and wrap with the queue. ctx and slot_done are NULL where the
 * request ID carries the context.
 */
struct efa_xpu_wq {
	uint32_t  pc;		/* slots claimed by posters */
	uint32_t  released;	/* slots handed off to the next poster */
	uint32_t  db_rung;	/* last value written to the doorbell */
	int32_t   init_phase;	/* phase bit of the first pass */
	uint32_t  queue_mask;	/* entries - 1 */
	uint32_t  queue_size_shift; /* log2(entries) */
	uint32_t  max_batch;	/* descriptors staged between doorbells */
	uint32_t  entry_size;	/* descriptor size in bytes */
	uint8_t  *buf;		/* ring, mapped for the device */
	uint32_t *db;		/* doorbell, mapped for the device */
	const uint32_t *done;	/* completions consumed */
	uint32_t  depth;	/* descriptors the queue may hold at once */
	uint32_t  done_seen;	/* last value read through done */
	uint64_t *ctx;		/* context per slot, or NULL */
	const uint32_t *slot_done; /* completions consumed per slot, with ctx */
	uint32_t  shifted_gen;	/* QP generation, above the slot bits of req_id */
	uint32_t  pad0;
};

struct efa_xpu_ep {
	uint32_t		version;	/* FI_VERSION() of the exporter */
	uint32_t		pad0;
	struct efa_xpu_wq	sq;
	struct efa_xpu_wq	rq;
	uint32_t		sq_size;
	uint32_t		pad1;
};

/*
 * A peer, as fi_av_lookup2() with FI_XPU returns it: the address handle
 * number and the remote QP number and QKEY an EFA send queue descriptor
 * addresses a peer with.
 */
struct efa_xpu_peer {
	uint16_t ahn;
	uint16_t remote_qpn;
	uint32_t remote_qkey;
};

/*
 * A memory registration, as fi_mr_get_xpu_desc() with FI_XPU returns it: the
 * local key an EFA descriptor names the registered buffer with. The reserved
 * word is always zero; it keeps the descriptor 8 bytes, so it can carry more
 * without mr_desc_size changing.
 */
struct efa_xpu_desc {
	uint32_t lkey;
	uint32_t reserved;
};

#endif /* FI_XPU_DEVICE_EFA_H */
