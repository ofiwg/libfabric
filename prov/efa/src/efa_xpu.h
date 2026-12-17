/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef EFA_XPU_H
#define EFA_XPU_H

#include <ofi_atom.h>
#include <rdma/fi_xpu.h>
#include <stdbool.h>
#include <stdint.h>

struct efa_base_ep;
struct efa_cq;
struct efa_domain;

/* The XPU contexts an EFA domain supports: one, for its one device. */
#define EFA_XPU_MAX_CTX_CNT 1

/*
 * The NIC queues an endpoint export maps for the device: SQ buffer, SQ
 * doorbell, RQ buffer, RQ doorbell.
 */
#define EFA_XPU_EP_MAX_IMPORTS 4

/*
 * Per-endpoint XPU state. Holds what fi_ep_export_xpu() obtained from the XPU
 * so that closing the endpoint gives it back.
 */
enum {
	EFA_XPU_SQ_DONE,
	EFA_XPU_RQ_DONE,
	EFA_XPU_DONE_CNT,
};

struct efa_xpu_ep_state {
	struct fid_xpu_ctx *xpu_ctx;
	void *dev_ep;
	/* Host addresses of the queue regions mapped for the device. */
	void *imported[EFA_XPU_EP_MAX_IMPORTS];
	size_t imported_cnt;

	/*
	 * Done cursors: per queue, how many descriptors have had completions
	 * consumed by a host CQ read (efa_xpu_ep_note_done()); the device
	 * waits on them before reusing a slot. In device memory registered for
	 * host stores, else a host page mapped for the device. Queues the
	 * device reads have none.
	 */
	struct efa_cq *done_cq[EFA_XPU_DONE_CNT];	/* NULL: not published */
	bool done_bound[EFA_XPU_DONE_CNT];		/* done is published */
	bool done_listed[EFA_XPU_DONE_CNT];		/* on its CQ's flush list */
	uint32_t done[EFA_XPU_DONE_CNT];		/* host copy */
	void *done_dev;					/* device address */
	void *done_host;				/* mapped host memory */
	uint64_t done_handle;				/* registration */
	bool done_registered;

	/*
	 * Per-slot completion counts of queues with a context table
	 * (efa_xpu_wq_slot_free()). Host-read: in the done cursors' memory at
	 * slot_off, slot_cnt being the host copy. Device-read: slot_dev,
	 * advanced by the device CQ read.
	 */
	uint32_t *slot_cnt[EFA_XPU_DONE_CNT];		/* host copy */
	size_t slot_off[EFA_XPU_DONE_CNT];		/* in done_dev */
	uint32_t slot_mask[EFA_XPU_DONE_CNT];
	void *slot_dev[EFA_XPU_DONE_CNT];

	/*
	 * Context tables (efa_xpu_ep_ctx_setup()): a host page mapped for the
	 * device if the host reads completions, device memory otherwise.
	 */
	void *ctx_host[EFA_XPU_DONE_CNT];
	struct efa_cq *ctx_host_cq[EFA_XPU_DONE_CNT];	/* polls ctx_host */
	void *ctx_dev[EFA_XPU_DONE_CNT];

	/*
	 * Done cursors of device-read queues, advanced by the device CQ read.
	 * One allocation per queue so each can outlive the endpoint on its own
	 * CQ (efa_xpu_cq_retire()); plus the XPU CQ each queue reports to.
	 */
	void *ddone_dev[EFA_XPU_DONE_CNT];
	uint32_t queue_mask[EFA_XPU_DONE_CNT];	/* ring slots - 1 */
	struct efa_cq *dev_cq[EFA_XPU_DONE_CNT];
	uint32_t qpn;				/* the QP its rows name */
};

/* Per-CQ XPU state */
struct efa_xpu_cq_state {
	struct fid_xpu_ctx *xpu_ctx;
	void *cq_buf_dev;
	/* Device-side descriptor handed out by fi_cq_export_xpu() */
	void *dev_cq;
	/*
	 * QP map through which a device read finds each QP's done cursors and
	 * context tables, and its host copy (struct efa_xpu_cq_qp). Rows are
	 * added at fi_ep_export_xpu() and removed at endpoint close
	 * (efa_xpu_cq_map_insert()).
	 */
	void *qp_map_dev;
	void *qp_map_host;
	/*
	 * Device memory of closed endpoints still reachable through cleared
	 * rows; freed when the CQ closes.
	 */
	void **retired;
	size_t retired_cnt;
	size_t retired_cap;
};

/* Per-counter XPU state */
struct efa_xpu_cntr_state {
	struct fid_xpu_ctx *xpu_ctx;
	void *cntr_value_dev;
	void *cntr_err_dev;
	void *cntr_alloc_addr;
	void *cntr_err_alloc_addr;
	/* Device-side descriptor handed out by fi_cntr_export_xpu() */
	void *dev_cntr;
};

/*
 * An XPU context: the accelerator the application named, and the memory
 * callbacks it supplied, for the objects of one efa-direct domain.
 *
 * The context holds a reference on its domain, so the domain cannot be closed
 * under it.
 */
struct efa_xpu_ctx {
	struct fid_xpu_ctx	ctx;		/* must be first */
	struct fi_xpu_attr	attr;		/* copy of the application's */
	struct efa_domain	*domain;
	ofi_atomic32_t		ref;		/* objects opened with this context */
};

/*
 * Export implementations. The caller allocates struct fid_xpu_ep/cq/cntr;
 * the provider fills fclass, prov_id and prov_ctx: the device address of the
 * provider state (struct efa_xpu_ep/cq/cntr, allocated via the XPU memory
 * ops), which device-side dispatch uses.
 */
int efa_ep_export_xpu(struct fid_ep *ep, uint64_t flags,
                      struct fid_xpu_ep *xpu_ep);
int efa_cq_export_xpu(struct fid_cq *cq, uint64_t flags,
                      struct fid_xpu_cq *xpu_cq);
int efa_cntr_export_xpu(struct fid_cntr *cntr, uint64_t flags,
                        struct fid_xpu_cntr *xpu_cntr);

/* Domain op: create XPU context */
int efa_xpu_ctx_open(struct fid_domain *domain, struct fi_xpu_attr *attr,
                     struct fid_xpu_ctx **ctx, void *context);

/*
 * Device memory and device mappings of an XPU context, through the
 * application's fi_xpu_ops where it supplied them and the HMEM layer otherwise.
 */
int efa_xpu_alloc(struct efa_xpu_ctx *xctx, uint64_t size,
		  uint64_t alignment, uint64_t flags,
		  void **addr, int *fd, uint64_t *offset);
void efa_xpu_free(struct efa_xpu_ctx *xctx, void *addr);
int efa_xpu_import(struct efa_xpu_ctx *xctx, void *host_addr,
		   uint64_t size, uint64_t flags, void **dev_addr);
void efa_xpu_unimport(struct efa_xpu_ctx *xctx, void *host_addr);
void efa_xpu_put_fd(struct efa_xpu_ctx *xctx, int fd);

/*
 * Each destroy releases the XPU resources its object took: the export's
 * device descriptor, the device mappings of an endpoint's queues, and the
 * device buffers the NIC writes completions and counters into.
 */
int efa_xpu_mem_alloc(struct fid_xpu_ctx *ctx, uint64_t size,
		      uint64_t alignment, uint64_t flags, void **addr, int *fd,
		      uint64_t *offset);
void efa_xpu_mem_free(struct fid_xpu_ctx *ctx, void *addr);
void efa_xpu_mem_put_fd(struct fid_xpu_ctx *ctx, int fd);

struct efa_xpu_ep_state *efa_xpu_ep_state_create(struct fid_xpu_ctx *ctx);
struct efa_xpu_cq_state *efa_xpu_cq_state_create(struct fid_xpu_ctx *ctx);
struct efa_xpu_cntr_state *efa_xpu_cntr_state_create(struct fid_xpu_ctx *ctx);
void efa_xpu_ep_state_destroy(struct efa_xpu_ep_state *state);
void efa_xpu_ep_detach(struct efa_base_ep *base_ep);
void efa_xpu_ep_note_done(struct efa_xpu_ep_state *state, int queue,
			  uint16_t req_id);
void efa_xpu_ep_publish_done(struct efa_xpu_ep_state *state, int queue);
void efa_xpu_cq_state_destroy(struct efa_xpu_cq_state *state);
void efa_xpu_cntr_state_destroy(struct efa_xpu_cntr_state *state);

/**
 * @brief The EFA XPU context @ctx names, if it is one of @domain's.
 *
 * @return the context, or NULL if @ctx is not an XPU context or belongs to
 * another domain.
 */
static inline struct efa_xpu_ctx *
efa_xpu_ctx_of(struct fid_xpu_ctx *ctx, struct efa_domain *domain)
{
	struct efa_xpu_ctx *xctx;

	if (!ctx || ctx->fid.fclass != FI_CLASS_XPU_CTX)
		return NULL;

	xctx = container_of(ctx, struct efa_xpu_ctx, ctx);
	return xctx->domain == domain ? xctx : NULL;
}

#endif /* EFA_XPU_H */
