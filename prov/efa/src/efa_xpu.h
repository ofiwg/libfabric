/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef EFA_XPU_H
#define EFA_XPU_H

#include <ofi_atom.h>
#include <ofi_list.h>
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

/* The work queues of an endpoint, as indexes of its per-queue arrays. */
enum efa_xpu_wq_idx {
	EFA_XPU_SQ,
	EFA_XPU_RQ,
	EFA_XPU_WQ_CNT,
};

/*
 * Per-endpoint XPU state. Holds what fi_ep_export_xpu() obtained from the XPU
 * so that closing the endpoint gives it back. Per-queue arrays are indexed by
 * enum efa_xpu_wq_idx.
 *
 * WQ credit: what host CQ reads give back to the device by consuming
 * completions of its queues. It comes in two kinds: the done cursor per queue,
 * which bounds a post's room (efa_xpu_wq_room()), and the slot count per
 * context table entry, which frees the entry for a new context
 * (efa_xpu_wq_slot_free()). Both live in the WQ credit memory: the done
 * cursors at offset 0, then the slot counts at ctx_slot_off.
 */
struct efa_xpu_ep_state {
	struct fid_xpu_ctx *xpu_ctx;
	void *dev_ep;
	/* Host addresses of the queue regions mapped for the device. */
	void *imported[EFA_XPU_EP_MAX_IMPORTS];
	size_t imported_cnt;

	/*
	 * The CQ each queue reports to, whose host reads publish the queue's
	 * WQ credit. NULL until publishing starts.
	 */
	struct efa_cq *cq[EFA_XPU_WQ_CNT];
	/* The endpoint, whose EQ gets an error if publishing fails. */
	struct efa_base_ep *base_ep;
	/*
	 * Host copy of the done cursors: per queue, the completions host CQ
	 * reads have consumed (efa_xpu_ep_update_wq_credit()).
	 */
	uint32_t done[EFA_XPU_WQ_CNT];
	/*
	 * Entries of the queues on a CQ read's flush list, through which the
	 * read publishes the done cursors it advanced
	 * (efa_cq_xpu_flush_done()).
	 */
	struct efa_xpu_done_entry {
		struct slist_entry entry;
		/* The endpoint state and queue of the entry. */
		struct efa_xpu_ep_state *state;
		int wq_idx;
		/*
		 * On the flush list of the read now running: set when the read
		 * first advances this queue's done cursor, so the queue joins
		 * the list once per read, and cleared when it is published.
		 */
		bool listed;
	} done_entry[EFA_XPU_WQ_CNT];

	/*
	 * Device address of the WQ credit memory, which the device reads: at
	 * offset 0 the done cursors, one 32-bit word per queue, then the slot
	 * counts of each queue with a context table, at ctx_slot_off.
	 */
	void *wq_credit_dev;
	/*
	 * NULL if the WQ credit memory is device memory, registered for host
	 * stores (gdrcopy for CUDA). Otherwise, when that registration is not
	 * available, the host page that backs it instead, mapped for the
	 * device, which the host stores to directly.
	 */
	void *wq_credit_host;
	/* The registration for host stores; unused with wq_credit_host. */
	uint64_t wq_credit_handle;

	/*
	 * Host copy of the context table slot counts: per slot of the queue's
	 * context table, the completions of that slot host CQ reads have
	 * consumed. A post reuses a slot only once its count shows the earlier
	 * context was taken (efa_xpu_wq_slot_free()). NULL for a queue without
	 * a context table.
	 */
	uint32_t *ctx_slot_cnt[EFA_XPU_WQ_CNT];
	/* Byte offset of the queue's slot counts in the WQ credit memory. */
	size_t ctx_slot_off[EFA_XPU_WQ_CNT];

	/* The context tables (see efa_xpu_ep_ctx_setup()), host pages mapped
	 * for the device. */
	void *ctx_table[EFA_XPU_WQ_CNT];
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
 * Export implementations. The caller allocates struct fid_xpu_ep/cntr; the
 * provider fills fclass, prov_id and prov_ctx: the device address of the
 * provider state (struct efa_xpu_ep/cntr, allocated via the XPU memory ops),
 * which device-side dispatch uses.
 */
int efa_ep_export_xpu(struct fid_ep *ep, uint64_t flags,
                      struct fid_xpu_ep *xpu_ep);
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
struct efa_xpu_ep_state *efa_xpu_ep_state_create(struct fid_xpu_ctx *ctx);
struct efa_xpu_cntr_state *efa_xpu_cntr_state_create(struct fid_xpu_ctx *ctx);
void efa_xpu_ep_state_destroy(struct efa_xpu_ep_state *state);
void efa_xpu_cntr_state_destroy(struct efa_xpu_cntr_state *state);
void efa_xpu_ep_detach(struct efa_base_ep *base_ep);
void efa_xpu_ep_update_wq_credit(struct efa_xpu_ep_state *state, int wq_idx,
				 uint32_t slot, struct slist *flush);
void efa_xpu_ep_publish_done(struct efa_xpu_ep_state *state, int wq_idx);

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
