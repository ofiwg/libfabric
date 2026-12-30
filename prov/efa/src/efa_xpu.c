/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "config.h"

#include <ofi_util.h>
#include "fi_xpu_device_efa.h"

#include "efa.h"
#include "efa_domain.h"
#include "efa_base_ep.h"
#include "efa_cq.h"
#include "efa_cntr.h"
#include "efa_av.h"
#include "efa_mr.h"
#include "efa_xpu.h"

/*
 * The XPU data path needs efadv_query_qp_wqs() and efadv_query_cq() to find
 * the NIC queues. Without them the provider still builds, but every
 * entry point below reports no XPU support.
 */
/*
 * The resources whose device calls exist, where the direct data path they run
 * on is in use. The sizes are those of fi_av_lookup2() and
 * fi_mr_get_xpu_desc() results.
 */
static int efa_xpu_ctx_query(struct fid_xpu_ctx *ctx,
			     struct fi_xpu_ctx_attr *attr)
{
	struct efa_xpu_ctx *xctx;
	struct efa_domain *domain;

	if (!ctx || !attr)
		return -FI_EINVAL;

	xctx = container_of(ctx, struct efa_xpu_ctx, ctx);
	domain = xctx->domain;
	attr->caps = efa_device_support_data_path_direct(domain->device) ?
		     FI_XPU_CAP_EP : 0;
#if HAVE_EFADV_CREATE_COMP_CNTR
	/*
	 * An FI_XPU counter is a hardware counter, which opens only where the
	 * domain's counter limits fit the device's (efa_hw_cntr_check_attr()).
	 * Below API 2.5 the domain keeps UINT64_MAX, so they never fit.
	 */
	if (attr->caps && efa_env.use_hw_cntr &&
	    domain->info->domain_attr->max_cntr_value <=
		    domain->device->comp_count_max_value &&
	    domain->info->domain_attr->max_err_cntr_value <=
		    domain->device->err_count_max_value)
		attr->caps |= FI_XPU_CAP_CNTR;
#endif
	attr->av_addr_size = sizeof(struct efa_xpu_peer);
	attr->mr_desc_size = sizeof(struct efa_xpu_desc);
	return 0;
}

static int efa_xpu_ctx_close(struct fid *fid)
{
	struct efa_xpu_ctx *xctx = container_of(fid, struct efa_xpu_ctx,
						ctx.fid);
	struct efa_domain *domain = xctx->domain;

	if (ofi_atomic_get32(&xctx->ref)) {
		EFA_WARN(FI_LOG_DOMAIN,
			 "XPU context still has objects opened with it\n");
		return -FI_EBUSY;
	}

	ofi_atomic_dec32(&domain->xpu_ctx_cnt);
	ofi_atomic_dec32(&domain->util_domain.ref);

	free(xctx);
	return 0;
}

static struct fi_ops efa_xpu_ctx_fi_ops = {
	.size = sizeof(struct fi_ops),
	.close = efa_xpu_ctx_close,
	.bind = fi_no_bind,
	.control = fi_no_control,
	.ops_open = fi_no_ops_open,
};

static struct fi_ops_xpu_ctx efa_xpu_ctx_ops = {
	.size = sizeof(struct fi_ops_xpu_ctx),
	.query = efa_xpu_ctx_query,
};

/*
 * The memory callbacks an application supplies must be complete enough to be
 * used: each allocation must have a way back, and so must each import.
 */
static int efa_xpu_ops_valid(const struct fi_xpu_ops *ops)
{
	if (ops->size < sizeof(struct fi_xpu_ops)) {
		EFA_WARN(FI_LOG_DOMAIN,
			 "fi_xpu_ops size %zu is smaller than the %zu its "
			 "callbacks need\n", ops->size,
			 sizeof(struct fi_xpu_ops));
		return 0;
	}
	if (!ops->alloc != !ops->free) {
		EFA_WARN(FI_LOG_DOMAIN,
			 "fi_xpu_ops must supply alloc and free together\n");
		return 0;
	}
	if (ops->unimport && !ops->import) {
		EFA_WARN(FI_LOG_DOMAIN,
			 "fi_xpu_ops supplies unimport without import\n");
		return 0;
	}
	return 1;
}

/**
 * @brief Open an XPU context on an efa-direct domain.
 *
 * Checks that the memory callbacks in @attr are complete, claims one of the
 * domain's EFA_XPU_MAX_CTX_CNT context slots, records @attr, and takes a
 * reference on the domain so that it cannot close while the context is open.
 *
 * @return 0, -FI_EINVAL for a missing argument or incomplete memory
 * callbacks, -FI_EOPNOTSUPP on a domain other than efa-direct, -FI_EBUSY if
 * the domain already has its context, or -FI_ENOMEM.
 */
int efa_xpu_ctx_open(struct fid_domain *domain_fid, struct fi_xpu_attr *attr,
		     struct fid_xpu_ctx **ctx, void *context)
{
	struct efa_domain *domain;
	struct efa_xpu_ctx *xctx;

	if (!domain_fid || !attr || !ctx)
		return -FI_EINVAL;
	if (attr->ops && !efa_xpu_ops_valid(attr->ops))
		return -FI_EINVAL;
	/* Copies, and allocations without fi_xpu_ops, go through HMEM. */
	if (!ofi_hmem_is_initialized(attr->iface)) {
		EFA_WARN(FI_LOG_DOMAIN, "HMEM iface %d is not initialized\n",
			 attr->iface);
		return -FI_EOPNOTSUPP;
	}

	domain = container_of(domain_fid, struct efa_domain,
			      util_domain.domain_fid);
	if (domain->info_type != EFA_INFO_DIRECT) {
		EFA_WARN(FI_LOG_DOMAIN,
			 "FI_XPU is only supported on an efa-direct domain\n");
		return -FI_EOPNOTSUPP;
	}

	/*
	 * Claim a context slot, and give it back if that took the count past
	 * the limit: of two opens racing for the last slot, the second to
	 * count backs out.
	 */
	if (ofi_atomic_inc32(&domain->xpu_ctx_cnt) > EFA_XPU_MAX_CTX_CNT) {
		ofi_atomic_dec32(&domain->xpu_ctx_cnt);
		EFA_WARN(FI_LOG_DOMAIN,
			 "the domain already has its %d XPU context(s)\n",
			 EFA_XPU_MAX_CTX_CNT);
		return -FI_EBUSY;
	}

	xctx = calloc(1, sizeof(*xctx));
	if (!xctx) {
		ofi_atomic_dec32(&domain->xpu_ctx_cnt);
		return -FI_ENOMEM;
	}

	xctx->ctx.fid.fclass = FI_CLASS_XPU_CTX;
	xctx->ctx.fid.context = context;
	xctx->ctx.fid.ops = &efa_xpu_ctx_fi_ops;
	xctx->ctx.ops = &efa_xpu_ctx_ops;
	xctx->attr = *attr;
	xctx->domain = domain;
	ofi_atomic_initialize32(&xctx->ref, 0);
	ofi_atomic_inc32(&domain->util_domain.ref);

	*ctx = &xctx->ctx;
	return 0;
}

#if HAVE_EFA_DATA_PATH_DIRECT

/* ----------------------------------------------------------------
 * Memory allocation / import helpers
 * ---------------------------------------------------------------- */

/**
 * efa_xpu_alloc - allocate device memory via ops->alloc if set, else HMEM.
 */
int efa_xpu_alloc(struct efa_xpu_ctx *xctx, uint64_t size,
		  uint64_t alignment, uint64_t flags,
		  void **addr, int *fd, uint64_t *offset)
{
	struct fi_xpu_attr *attr = &xctx->attr;
	int ret;

	if (!(attr->ops && attr->ops->alloc))
		return ofi_hmem_dev_alloc(attr->iface, attr->device, size,
					  alignment, flags, addr, fd, offset);

	ret = attr->ops->alloc(attr->device, size, alignment, flags, addr, fd,
			       offset);
	if (ret)
		return ret;

	/*
	 * Check the application allocator's result now: a misaligned buffer or
	 * a missing dmabuf fd would only surface later as the NIC or a kernel
	 * misreading the memory. Give it back and fail.
	 */
	if (!*addr ||
	    (alignment && ((uintptr_t) *addr & (alignment - 1))) ||
	    ((flags & FI_XPU_ALLOC_DMABUF) && (!fd || *fd < 0))) {
		EFA_WARN(FI_LOG_DOMAIN,
			 "fi_xpu_ops alloc returned %p, fd %d for a %" PRIu64
			 "-byte allocation aligned to %" PRIu64
			 "%s; refusing it\n", *addr, fd ? *fd : -1, size,
			 alignment,
			 (flags & FI_XPU_ALLOC_DMABUF) ? " with a dmabuf" : "");
		if (fd && *fd >= 0) {
			efa_xpu_put_fd(xctx, *fd);
			*fd = -1;
		}
		if (*addr)
			attr->ops->free(attr->device, *addr);
		*addr = NULL;
		return -FI_EINVAL;
	}

	return 0;
}

/**
 * efa_xpu_import - map host address into device address space.
 */
int efa_xpu_import(struct efa_xpu_ctx *xctx, void *host_addr,
		   uint64_t size, uint64_t flags, void **dev_addr)
{
	struct fi_xpu_attr *attr = &xctx->attr;

	/* EFA imports by address, never via dmabuf, so no fd is passed. */
	if (attr->ops && attr->ops->import)
		return attr->ops->import(attr->device, host_addr,
					 size, -1, flags, dev_addr);

	/* Provider-managed: map the host/MMIO region via HMEM. */
	return ofi_hmem_dev_import(attr->iface, attr->device, host_addr, size,
				   -1, flags, dev_addr);
}

/**
 * efa_xpu_unimport - release a mapping made by efa_xpu_import.
 *
 * If the application supplied ->import but no ->unimport, the mapping is
 * left alone: the provider did not make it and cannot release it.
 */
void efa_xpu_unimport(struct efa_xpu_ctx *xctx, void *host_addr)
{
	struct fi_xpu_attr *attr = &xctx->attr;
	int ret;

	if (!host_addr)
		return;

	if (attr->ops && attr->ops->import) {
		if (!attr->ops->unimport)
			return;
		ret = attr->ops->unimport(attr->device, host_addr);
	} else {
		ret = ofi_hmem_dev_unimport(attr->iface, attr->device,
					    host_addr);
	}

	if (ret)
		EFA_WARN(FI_LOG_EP_CTRL,
			 "Failed to release XPU mapping of %p: %d\n",
			 host_addr, ret);
}

/**
 * efa_xpu_free - free device memory via user-provided ops or HMEM.
 */
void efa_xpu_free(struct efa_xpu_ctx *xctx, void *addr)
{
	struct fi_xpu_attr *attr = &xctx->attr;

	if (attr->ops && attr->ops->free) {
		attr->ops->free(attr->device, addr);
		return;
	}

	if (!addr)
		return;

	/* Provider-managed: release the device allocation via HMEM ops. */
	ofi_hmem_dev_free(attr->iface, attr->device, addr);
}

/**
 * efa_xpu_put_fd - release a dmabuf fd efa_xpu_alloc exported.
 *
 * Called once the NIC object created over the dmabuf holds its own
 * reference, not at free time. Released via the context iface whichever
 * side allocated the memory.
 */
void efa_xpu_put_fd(struct efa_xpu_ctx *xctx, int fd)
{
	int ret;

	if (fd < 0)
		return;

	ret = ofi_hmem_put_dmabuf_fd(xctx->attr.iface, fd);
	if (ret)
		EFA_WARN(FI_LOG_EP_CTRL,
			 "Failed to release dmabuf fd %d: %d\n", fd, ret);
}

/* ----------------------------------------------------------------
 * State lifecycle
 * ---------------------------------------------------------------- */

struct efa_xpu_ep_state *efa_xpu_ep_state_create(struct fid_xpu_ctx *ctx)
{
	struct efa_xpu_ep_state *state;

	state = calloc(1, sizeof(*state));
	if (!state)
		return NULL;

	state->xpu_ctx = ctx;
	return state;
}

struct efa_xpu_cntr_state *efa_xpu_cntr_state_create(struct fid_xpu_ctx *ctx)
{
	struct efa_xpu_cntr_state *state;

	state = calloc(1, sizeof(*state));
	if (!state)
		return NULL;

	state->xpu_ctx = ctx;
	ofi_atomic_inc32(&container_of(ctx, struct efa_xpu_ctx, ctx)->ref);
	return state;
}

void efa_xpu_ep_state_destroy(struct efa_xpu_ep_state *state)
{
	struct efa_xpu_ctx *xctx;
	size_t i;

	if (!state)
		return;

	xctx = container_of(state->xpu_ctx, struct efa_xpu_ctx, ctx);

	/* Unmap the NIC queues before the QP they belong to goes away. */
	for (i = 0; i < state->imported_cnt; i++)
		efa_xpu_unimport(xctx, state->imported[i]);

	if (state->dev_ep)
		efa_xpu_free(xctx, state->dev_ep);

	if (state->wq_credit_host) {
		efa_xpu_unimport(xctx, state->wq_credit_host);
		free(state->wq_credit_host);
	} else if (state->wq_credit_dev) {
		ofi_hmem_dev_unregister(xctx->attr.iface,
					state->wq_credit_handle);
		efa_xpu_free(xctx, state->wq_credit_dev);
	}

	for (i = 0; i < EFA_XPU_WQ_CNT; i++) {
		if (state->ctx_table[i]) {
			efa_xpu_unimport(xctx, state->ctx_table[i]);
			free(state->ctx_table[i]);
		}
		free(state->ctx_slot_cnt[i]);
	}

	free(state);
}

/*
 * Copy @nwords consecutive 32-bit host copies, starting at @src, to the
 * WQ credit memory starting at byte offset @off, through the registration
 * for host stores or straight to the host page. Called with the CQ's
 * ep_list_lock held, so two readers never advance a host copy. A failed copy
 * leaves the device waiting on a stale count, so it goes to the endpoint's
 * EQ.
 */
static void efa_xpu_publish(struct efa_xpu_ep_state *state, size_t off,
			    const uint32_t *src, size_t nwords)
{
	struct efa_xpu_ctx *xctx = container_of(state->xpu_ctx,
						struct efa_xpu_ctx, ctx);
	uint32_t *dst;
	size_t i;
	int ret;

	if (state->wq_credit_host) {
		dst = (uint32_t *) ((char *) state->wq_credit_host + off);
		for (i = 0; i < nwords; i++)
			__atomic_store_n(&dst[i], src[i], __ATOMIC_RELEASE);
		return;
	}

	dst = (uint32_t *) ((char *) state->wq_credit_dev + off);
	ret = ofi_hmem_dev_reg_copy_to_hmem(xctx->attr.iface,
					    state->wq_credit_handle, dst, src,
					    nwords * sizeof(uint32_t));
	if (OFI_UNLIKELY(ret))
		efa_base_ep_write_eq_error(state->base_ep, -ret,
					   FI_EFA_ERR_OTHER);
}

/*
 * Publish @wq_idx's done cursor, which the CQ read now ending has advanced,
 * and take it off the read's flush list (see efa_cq_xpu_flush_done()).
 */
void efa_xpu_ep_publish_done(struct efa_xpu_ep_state *state, int wq_idx)
{
	/* The endpoint's other work queue: the RQ for the SQ, and back. */
	int other_wq_idx = wq_idx == EFA_XPU_SQ ? EFA_XPU_RQ : EFA_XPU_SQ;

	/*
	 * The entry is still on the list, but earlier in this flush the other
	 * queue's entry published both cursors in one copy and cleared it.
	 */
	if (!state->done_entry[wq_idx].listed)
		return;
	state->done_entry[wq_idx].listed = false;

	/*
	 * The SQ and RQ cursors are adjacent words at offset 0. When the
	 * endpoint has one CQ for both queues, a read that advanced both
	 * finds both entries listed, and one copy of the two words publishes
	 * both, saving a PCIe write. When the queues have separate CQs,
	 * this read advanced only this queue and copies only its word; the
	 * other word belongs to the other CQ's reads, which hold another lock,
	 * and copying it could publish a stale value.
	 */
	if (state->done_entry[other_wq_idx].listed &&
	    state->cq[other_wq_idx] == state->cq[wq_idx]) {
		state->done_entry[other_wq_idx].listed = false;
		efa_xpu_publish(state, 0, state->done, EFA_XPU_WQ_CNT);
		return;
	}

	efa_xpu_publish(state, wq_idx * sizeof(uint32_t), &state->done[wq_idx],
			1);
}

/*
 * Update the WQ credit of @wq_idx for a CQE a host CQ read consumed, whose
 * ring slot is @slot: both the queue's slot count and its done cursor.
 * The slot count, where the queue has a context table, is published at once:
 * the context is already out of the table, so the slot may be reused. The
 * done cursor goes on the read's list @flush and is published once per read.
 */
void efa_xpu_ep_update_wq_credit(struct efa_xpu_ep_state *state, int wq_idx,
				 uint32_t slot, struct slist *flush)
{
	if (state->ctx_slot_cnt[wq_idx]) {
		state->ctx_slot_cnt[wq_idx][slot]++;
		efa_xpu_publish(state, state->ctx_slot_off[wq_idx] +
				slot * sizeof(uint32_t),
				&state->ctx_slot_cnt[wq_idx][slot], 1);
	}

	state->done[wq_idx]++;
	if (!state->done_entry[wq_idx].listed) {
		state->done_entry[wq_idx].listed = true;
		slist_insert_tail(&state->done_entry[wq_idx].entry, flush);
	}
}

/*
 * Point the host poll of the QP's work queue @wq_idx at a context table, or
 * at none. Under the CQ locks, which the host poll holds.
 */
static void efa_xpu_qp_set_ctx(struct efa_base_ep *base_ep, int wq_idx,
			       const uint64_t *ctx)
{
	struct efa_data_path_direct_qp *dqp = &base_ep->qp->data_path_direct_qp;
	const uint64_t **slot = wq_idx == EFA_XPU_SQ ?
				&dqp->sq_xpu_ctx : &dqp->rq_xpu_ctx;

	efa_cq_lock_ep_list(base_ep);
	*slot = ctx;
	base_ep->qp->has_xpu_ctx = dqp->sq_xpu_ctx || dqp->rq_xpu_ctx;
	efa_cq_unlock_ep_list(base_ep);
}

/*
 * Give the queues whose descriptors cannot carry the context a context table:
 * always the RQ (16-bit request ID), and the SQ when !@support_sq_req_id_64.
 * A post stores the context at its slot and puts the slot in the request ID;
 * the completion takes it back out. One 8-byte entry per ring slot; the 16-bit
 * request ID limits the ring to 64Ki entries.
 *
 * The table is a host page mapped for the device, where the host CQ read
 * finds it (device stores are posted PCIe writes, coherent for the host poll).
 * Completions can return out of order, so a poster also checks a per-slot
 * count of consumed completions before reusing an entry
 * (efa_xpu_wq_slot_free()); the counts share the WQ credit memory with the
 * done cursors (efa_xpu_ep_wq_credit_setup()).
 */
static int efa_xpu_ep_ctx_setup(struct efa_xpu_ctx *xctx,
				struct efa_base_ep *base_ep,
				struct efa_xpu_ep_state *state,
				struct efa_xpu_ep *h_ep,
				bool support_sq_req_id_64)
{
	struct efa_xpu_wq *wq[EFA_XPU_WQ_CNT] = {
		[EFA_XPU_SQ] = &h_ep->sq,
		[EFA_XPU_RQ] = &h_ep->rq,
	};
	bool need_ctx_table[EFA_XPU_WQ_CNT] = {
		[EFA_XPU_SQ] = !support_sq_req_id_64,
		[EFA_XPU_RQ] = true,
	};
	size_t page = ofi_get_page_size();
	int i, ret;

	for (i = 0; i < EFA_XPU_WQ_CNT; i++) {
		uint32_t entries = wq[i]->queue_mask + 1;
		size_t ctx_table_size = (size_t) entries * sizeof(uint64_t);
		void *dev = NULL;

		if (!need_ctx_table[i])
			continue;

		if (entries > (1u << 16)) {
			EFA_WARN(FI_LOG_EP_CTRL,
				 "XPU queue %d of %u entries is too deep for a "
				 "16-bit request ID to name its slots\n", i,
				 entries);
			return -FI_EOPNOTSUPP;
		}

		ctx_table_size = ofi_get_aligned_size(ctx_table_size, page);
		ret = ofi_memalign(&state->ctx_table[i], page, ctx_table_size);
		if (ret)
			return -FI_ENOMEM;
		memset(state->ctx_table[i], 0, ctx_table_size);
		ret = efa_xpu_import(xctx, state->ctx_table[i], ctx_table_size,
				     FI_XPU_IMPORT_DEVICEMAP, &dev);
		if (ret) {
			free(state->ctx_table[i]);
			state->ctx_table[i] = NULL;
			return ret;
		}
		efa_xpu_qp_set_ctx(base_ep, i, state->ctx_table[i]);
		wq[i]->ctx = dev;
	}

	return 0;
}

/*
 * Give the endpoint's queues their WQ credit memory, which the host CQ read
 * publishes to: device memory registered for host stores (gdrcopy for CUDA),
 * so waiting posters read locally; failing that, a host page mapped for the
 * device, read by a poster only when its cached view says the queue is full.
 * If neither works the export fails: every exported queue has a done cursor.
 *
 * Depths are the endpoint's advertised ones, so a CQ sized for tx + rx depth
 * cannot overflow. A post gets -FI_EAGAIN until descriptors older than the
 * depth complete, and only those older than the staging limit are known to
 * be rung (efa_xpu_wq_room()), so a staging limit not below the depth is
 * lowered to half the depth.
 *
 * Queues with a context table also get slot counts here, after the cursors,
 * so a late completion's context is not overwritten.
 */
static int efa_xpu_ep_wq_credit_setup(struct efa_xpu_ctx *xctx,
				      struct efa_base_ep *base_ep,
				      struct efa_xpu_ep_state *state,
				      struct efa_xpu_ep *h_ep)
{
	struct efa_cq *cq[EFA_XPU_WQ_CNT];
	struct efa_xpu_wq *wq[EFA_XPU_WQ_CNT] = {
		[EFA_XPU_SQ] = &h_ep->sq,
		[EFA_XPU_RQ] = &h_ep->rq,
	};
	uint32_t depth[EFA_XPU_WQ_CNT];
	bool slots = false;
	size_t page = ofi_get_page_size();
	size_t size = 64;	/* the cursors, then the slot counts */
	void *dev = NULL, *zero;
	int i, ret;

	/* Never NULL: an enabled endpoint is bound to at least one CQ. */
	efa_base_ep_get_qp_cqs(base_ep, &cq[EFA_XPU_SQ], &cq[EFA_XPU_RQ]);
	/*
	 * Use the advertised depths (what the QP was created with and what
	 * applications size CQs from), not the possibly larger rings, or a
	 * kernel could overflow a CQ sized for tx + rx depth.
	 */
	depth[EFA_XPU_SQ] = MIN(h_ep->sq.queue_mask + 1,
				(uint32_t) efa_base_ep_get_tx_pool_size(base_ep));
	depth[EFA_XPU_RQ] = MIN(h_ep->rq.queue_mask + 1,
				(uint32_t) efa_base_ep_get_rx_pool_size(base_ep));

	/*
	 * Ringing early is always safe, so a queue whose depth is within its
	 * staging limit (max_batch) rings at least every half queue.
	 */
	for (i = 0; i < EFA_XPU_WQ_CNT; i++) {
		if (depth[i] <= wq[i]->max_batch)
			wq[i]->max_batch = depth[i] / 2;

		if (state->ctx_table[i]) {
			uint32_t entries = wq[i]->queue_mask + 1;

			state->ctx_slot_cnt[i] = calloc(entries,
							sizeof(uint32_t));
			if (!state->ctx_slot_cnt[i])
				return -FI_ENOMEM;
			state->ctx_slot_off[i] = size;
			size += ofi_get_aligned_size(entries * sizeof(uint32_t),
						     64);
			slots = true;
		}
	}
	zero = calloc(1, size);
	if (!zero)
		return -FI_ENOMEM;
	ret = efa_xpu_alloc(xctx, size, 64, 0, &dev, NULL, NULL);
	if (!ret)
		ret = ofi_copy_to_hmem(xctx->attr.iface, xctx->attr.device,
				       dev, zero, size);
	free(zero);
	if (!ret)
		ret = ofi_hmem_dev_register(xctx->attr.iface, dev, size,
					    &state->wq_credit_handle);
	if (!ret) {
		state->wq_credit_dev = dev;
	} else {
		if (dev)
			efa_xpu_free(xctx, dev);
		dev = NULL;

		size = ofi_get_aligned_size(size, page);
		ret = ofi_memalign(&state->wq_credit_host, page, size);
		if (!ret) {
			memset(state->wq_credit_host, 0, size);
			ret = efa_xpu_import(xctx, state->wq_credit_host, size,
					     FI_XPU_IMPORT_DEVICEMAP, &dev);
		}
		if (ret) {
			free(state->wq_credit_host);
			state->wq_credit_host = NULL;
			EFA_WARN(FI_LOG_EP_CTRL,
				 "no device memory for the XPU done cursors%s: "
				 "%d\n", slots ? " and slot counts" : "", ret);
			return ret;
		}
		state->wq_credit_dev = dev;
	}

	for (i = 0; i < EFA_XPU_WQ_CNT; i++) {
		if (state->ctx_slot_cnt[i])
			wq[i]->slot_done = (uint32_t *)
				((char *) state->wq_credit_dev +
				 state->ctx_slot_off[i]);
		wq[i]->done = (uint32_t *) state->wq_credit_dev + i;
		wq[i]->depth = depth[i];
		wq[i]->done_seen = 0;
	}

	/*
	 * Start publishing under the CQs' lock, so a read in progress never
	 * sees half of it.
	 */
	efa_cq_lock_ep_list(base_ep);
	for (i = 0; i < EFA_XPU_WQ_CNT; i++) {
		state->done_entry[i].state = state;
		state->done_entry[i].wq_idx = i;
		state->cq[i] = cq[i];
		cq[i]->xpu.publishers++;
		cq[i]->ibv_cq.need_xpu_publish = true;
	}
	efa_cq_unlock_ep_list(base_ep);
	return 0;
}

/*
 * Release the endpoint's XPU state, first taking it out of reach of a host CQ
 * read that may be using it.
 */
void efa_xpu_ep_detach(struct efa_base_ep *base_ep)
{
	struct efa_xpu_ep_state *state = base_ep->xpu_state;
	int i;

	if (!state)
		return;

	efa_cq_lock_ep_list(base_ep);
	for (i = 0; i < EFA_XPU_WQ_CNT; i++) {
		struct efa_cq *cq = state->cq[i];

		if (!cq)
			continue;
		cq->xpu.publishers--;
		cq->ibv_cq.need_xpu_publish = cq->xpu.publishers > 0;
		state->cq[i] = NULL;
	}
	base_ep->xpu_state = NULL;
	efa_cq_unlock_ep_list(base_ep);

	/* Take the context tables out of the host poll's reach before they are
	 * freed. */
	for (i = 0; i < EFA_XPU_WQ_CNT; i++) {
		if (state->ctx_table[i] && base_ep->qp)
			efa_xpu_qp_set_ctx(base_ep, i, NULL);
	}

	efa_xpu_ep_state_destroy(state);
}

void efa_xpu_cntr_state_destroy(struct efa_xpu_cntr_state *state)
{
	struct efa_xpu_ctx *xctx;

	if (!state)
		return;

	xctx = container_of(state->xpu_ctx, struct efa_xpu_ctx, ctx);

	if (state->dev_cntr)
		efa_xpu_free(xctx, state->dev_cntr);

	if (state->cntr_value_dev)
		efa_xpu_free(xctx, state->cntr_value_dev);
	if (state->cntr_err_dev)
		efa_xpu_free(xctx, state->cntr_err_dev);

	ofi_atomic_dec32(&xctx->ref);
	free(state);
}

/* ----------------------------------------------------------------
 * EP export
 * ---------------------------------------------------------------- */

int efa_ep_export_xpu(struct fid_ep *ep, uint64_t flags,
		      struct fid_xpu_ep *xpu_ep)
{
	struct efa_base_ep *base_ep;
	struct efa_xpu_ctx *xctx;
	struct efa_xpu_ep *dev_ep;
	struct fid_xpu_ctx *fid_ctx;
	struct efa_xpu_ep_state *state;
	void *dev_buf = NULL;
	int ret;

	if (!ep || !xpu_ep)
		return -FI_EINVAL;

	base_ep = container_of(ep, struct efa_base_ep, util_ep.ep_fid);

	/*
	 * Only an endpoint opened with fi_endpoint2(FI_XPU) can be exported.
	 * Its context is info->ep_attr->xpu_ctx (not the endpoint context),
	 * kept in base_ep->info by efa_base_ep_construct().
	 */
	if (!(base_ep->util_ep.flags & FI_XPU))
		return -FI_EINVAL;

	fid_ctx = (base_ep->info && base_ep->info->ep_attr) ?
		  base_ep->info->ep_attr->xpu_ctx : NULL;
	if (!fid_ctx)
		return -FI_EINVAL;

	xctx = container_of(fid_ctx, struct efa_xpu_ctx, ctx);

	/*
	 * Export once: later calls return the same handle, which a kernel may
	 * already be using, rather than remapping under it.
	 */
	if (base_ep->xpu_state) {
		xpu_ep->fid.fclass = FI_CLASS_EP;
		xpu_ep->fid.prov_id = FI_XPU_PROV_EFA;
		xpu_ep->fid.prov_ctx =
			(uint64_t) (uintptr_t) base_ep->xpu_state->dev_ep;
		return FI_SUCCESS;
	}

#if HAVE_EFADV_QUERY_QP_WQS
	{
		struct efadv_wq_attr qp_sq_attr = {0};
		struct efadv_wq_attr qp_rq_attr = {0};
		struct efa_xpu_ep h_ep = {0};
		bool support_sq_req_id_64;

		if (!base_ep->qp || !base_ep->qp->ibv_qp)
			return -FI_EINVAL;

		/*
		 * Check the QP, not the fi_getinfo() negotiation: if the host
		 * posts through rdma-core, a kernel driving the same SQ would
		 * follow different rules.
		 */
		if (!base_ep->qp->data_path_direct_enabled) {
			EFA_WARN(FI_LOG_EP_CTRL,
				 "FI_XPU requires an endpoint using EFA's direct "
				 "data path\n");
			return -FI_EOPNOTSUPP;
		}

		/* Query NIC queue geometry for this QP. */
		ret = efadv_query_qp_wqs(base_ep->qp->ibv_qp, &qp_sq_attr,
					 &qp_rq_attr, sizeof(qp_sq_attr));
		if (ret) {
			EFA_WARN(FI_LOG_EP_CTRL,
				 "efadv_query_qp_wqs failed: %d\n", ret);
			return (ret == EOPNOTSUPP) ? -FI_EOPNOTSUPP : -FI_EINVAL;
		}
		/* EFA creates every QP with a send and a receive queue. */
		if (!qp_sq_attr.num_entries || !qp_sq_attr.buffer ||
		    !qp_rq_attr.num_entries || !qp_rq_attr.buffer) {
			EFA_WARN(FI_LOG_EP_CTRL,
				 "QP has no send or receive queue\n");
			return -FI_EINVAL;
		}

		/*
		 * With 64-bit SQ request IDs (device support and
		 * FI_EFA_USE_SQ_REQ_ID_64_BIT, which the host path also
		 * follows), a device WQE carries the context in its request ID.
		 * Otherwise the 16-bit ID carries the SQ slot and the context
		 * goes in a context table (efa_xpu_ep_ctx_setup()).
		 */
#if HAVE_EFADV_WQ_ATTR_CAPS
		support_sq_req_id_64 =
			(qp_sq_attr.caps & EFADV_WQ_CAPS_64_BIT_REQ_ID) &&
			efa_env.use_sq_req_id_64_bit;
#else
		support_sq_req_id_64 = false;
#endif

		state = efa_xpu_ep_state_create(fid_ctx);
		if (!state)
			return -FI_ENOMEM;
		state->base_ep = base_ep;

		/*
		 * Device-side EP state: plain device memory read only by the
		 * kernel, so no dmabuf fd. Never dereference dev_buf on the
		 * host; build h_ep and copy it over.
		 */
		ret = efa_xpu_alloc(xctx, sizeof(struct efa_xpu_ep), 64, 0,
				    &dev_buf, NULL, NULL);
		if (ret)
			goto err_destroy_state;
		state->dev_ep = dev_buf;
		dev_ep = (struct efa_xpu_ep *)dev_buf;

		/* Populate the XPU header (host side). prov_ctx points at the
		 * device-accessible copy of this struct. The version lets a
		 * kernel built against a newer header refuse, or adapt to, a
		 * handle exported by an older library. */
		h_ep.version = fi_version();

		/* SQ geometry */
		h_ep.sq.queue_mask = qp_sq_attr.num_entries - 1;
		h_ep.sq.queue_size_shift = __builtin_ctz(qp_sq_attr.num_entries);
		h_ep.sq.max_batch = qp_sq_attr.max_batch;
		h_ep.sq.entry_size = qp_sq_attr.entry_size;
		h_ep.sq.pc = 0;
		h_ep.sq.released = 0;
		h_ep.sq.db_rung = 0;
		h_ep.sq.init_phase = 0;
		/*
		 * A 16-bit request ID carries the QP generation above the slot
		 * bits, so a host CQ read can drop completions of an earlier QP
		 * with the same number
		 * (efa_data_path_direct_is_valid_wrid_qp_gen()).
		 */
		h_ep.sq.shifted_gen =
			base_ep->qp->data_path_direct_qp.sq.wq.shifted_gen;

		/* RQ geometry */
		h_ep.rq.queue_mask = qp_rq_attr.num_entries - 1;
		h_ep.rq.queue_size_shift = __builtin_ctz(qp_rq_attr.num_entries);
		h_ep.rq.max_batch = qp_rq_attr.max_batch;
		h_ep.rq.entry_size = qp_rq_attr.entry_size;
		h_ep.rq.pc = 0;
		h_ep.rq.released = 0;
		h_ep.rq.db_rung = 0;
		h_ep.rq.init_phase = 0;
		h_ep.rq.shifted_gen =
			base_ep->qp->data_path_direct_qp.rq.wq.shifted_gen;

		/*
		 * Map the SQ ring buffer (BAR MMIO) into device-accessible
		 * memory so the XPU kernel can build WQEs directly.
		 */
		{
			void *sq_buf_dev = NULL;

			ret = efa_xpu_import(xctx, qp_sq_attr.buffer,
					     (size_t) qp_sq_attr.num_entries *
						     qp_sq_attr.entry_size,
					     FI_XPU_IMPORT_IOMEMORY |
						     FI_XPU_IMPORT_DEVICEMAP,
					     &sq_buf_dev);
			if (ret) {
				EFA_WARN(FI_LOG_EP_CTRL,
					 "map SQ buffer failed: %d\n", ret);
				goto err_destroy_state;
			}
			state->imported[state->imported_cnt++] =
				qp_sq_attr.buffer;
			h_ep.sq.buf = (uint8_t *) sq_buf_dev;
		}

		/*
		 * Map only the 4-byte SQ doorbell: its VA is not page aligned,
		 * and a full page could cross into an unmapped one.
		 */
		{
			void *sq_db_dev = NULL;

			ret = efa_xpu_import(xctx, qp_sq_attr.doorbell,
					     sizeof(uint32_t),
					     FI_XPU_IMPORT_IOMEMORY |
						     FI_XPU_IMPORT_DEVICEMAP,
					     &sq_db_dev);
			if (ret) {
				EFA_WARN(FI_LOG_EP_CTRL,
					 "map SQ doorbell failed: %d\n", ret);
				goto err_destroy_state;
			}
			state->imported[state->imported_cnt++] =
				qp_sq_attr.doorbell;
			h_ep.sq.db = (uint32_t *) sq_db_dev;
		}

		/* Map the RQ buffer (host RAM) and doorbell (BAR MMIO). */
		{
			void *rq_buf_dev = NULL;
			void *rq_db_dev = NULL;

			ret = efa_xpu_import(xctx, qp_rq_attr.buffer,
					     (size_t) qp_rq_attr.num_entries *
						     qp_rq_attr.entry_size,
					     FI_XPU_IMPORT_DEVICEMAP,
					     &rq_buf_dev);
			if (ret) {
				EFA_WARN(FI_LOG_EP_CTRL,
					 "map RQ buffer failed: %d\n", ret);
				goto err_destroy_state;
			}
			state->imported[state->imported_cnt++] =
				qp_rq_attr.buffer;
			h_ep.rq.buf = (uint8_t *) rq_buf_dev;

			ret = efa_xpu_import(xctx, qp_rq_attr.doorbell,
					     sizeof(uint32_t),
					     FI_XPU_IMPORT_IOMEMORY |
						     FI_XPU_IMPORT_DEVICEMAP,
					     &rq_db_dev);
			if (ret) {
				EFA_WARN(FI_LOG_EP_CTRL,
					 "map RQ doorbell failed: %d\n", ret);
				goto err_destroy_state;
			}
			state->imported[state->imported_cnt++] =
				qp_rq_attr.doorbell;
			h_ep.rq.db = (uint32_t *) rq_db_dev;
		}

		ret = efa_xpu_ep_ctx_setup(xctx, base_ep, state, &h_ep,
					   support_sq_req_id_64);
		if (ret)
			goto err_destroy_state;

		ret = efa_xpu_ep_wq_credit_setup(xctx, base_ep, state, &h_ep);
		if (ret)
			goto err_destroy_state;

		/* Transfer the fully-populated host struct to device memory. */
		ret = ofi_copy_to_hmem(xctx->attr.iface, xctx->attr.device,
				       dev_ep, &h_ep, sizeof(h_ep));
		if (ret) {
			EFA_WARN(FI_LOG_EP_CTRL,
				 "ofi_copy_to_hmem failed for XPU ep: %d\n",
				 ret);
			goto err_destroy_state;
		}

		xpu_ep->fid.fclass = FI_CLASS_EP;
		xpu_ep->fid.prov_id = FI_XPU_PROV_EFA;
		xpu_ep->fid.prov_ctx = (uint64_t)(uintptr_t)dev_ep;

		/* The endpoint owns these resources until it is closed. */
		base_ep->xpu_state = state;

		return FI_SUCCESS;

err_destroy_state:
		/*
		 * Nothing leaks: detach frees all of the state, as closing the
		 * endpoint does. It is not just destroyed because the setup may
		 * already have put the context tables in the QP, where a host
		 * CQ read takes completion contexts from, and detach takes them
		 * out first.
		 */
		base_ep->xpu_state = state;
		efa_xpu_ep_detach(base_ep);
		return ret;
	}
#else
	return -FI_ENOSYS;
#endif
}

/* ----------------------------------------------------------------
 * Counter export
 * ---------------------------------------------------------------- */

int efa_cntr_export_xpu(struct fid_cntr *cntr, uint64_t flags,
			struct fid_xpu_cntr *xpu_cntr)
{
	struct efa_cntr *efa_cntr;
	struct efa_xpu_cntr_state *state;
	struct efa_xpu_ctx *xctx;
	struct efa_xpu_cntr h_cntr = {0};
	void *dev_buf = NULL;
	int ret = FI_SUCCESS;

	if (!cntr || !xpu_cntr)
		return -FI_EINVAL;

	efa_cntr = container_of(cntr, struct efa_cntr,
				util_cntr.cntr_fid);
	state = efa_cntr->xpu_state;
	if (!state || !state->cntr_value_dev)
		return -FI_ENODATA;
	if (!state->xpu_ctx)
		return -FI_EINVAL;

	xctx = container_of(state->xpu_ctx, struct efa_xpu_ctx, ctx);

	/*
	 * A counter is exported once: a later call hands back the same handle,
	 * which a kernel may already be reading. The lock keeps concurrent
	 * first exports from both building one.
	 */
	ofi_genlock_lock(&efa_cntr->util_cntr.ep_list_lock);
	if (state->dev_cntr)
		goto out;

	/* Device-side counter descriptor: plain device memory. */
	ret = efa_xpu_alloc(xctx, sizeof(struct efa_xpu_cntr), 64, 0,
			    &dev_buf, NULL, NULL);
	if (ret)
		goto unlock;

	/*
	 * Build the descriptor on the host; the values are the dmabuf buffers
	 * allocated at open, written by the NIC and read by the kernel.
	 */
	h_cntr.version = fi_version();
	h_cntr.value = (volatile uint64_t *) state->cntr_value_dev;
	h_cntr.err_value = (volatile uint64_t *) state->cntr_err_dev;

	ret = ofi_copy_to_hmem(xctx->attr.iface, xctx->attr.device,
			       dev_buf, &h_cntr, sizeof(h_cntr));
	if (ret) {
		EFA_WARN(FI_LOG_CNTR,
			 "ofi_copy_to_hmem failed for XPU cntr: %d\n", ret);
		efa_xpu_free(xctx, dev_buf);
		goto unlock;
	}
	state->dev_cntr = dev_buf;
out:
	xpu_cntr->fid.fclass = FI_CLASS_CNTR;
	xpu_cntr->fid.prov_id = FI_XPU_PROV_EFA;
	xpu_cntr->fid.prov_ctx = (uint64_t) (uintptr_t) state->dev_cntr;
unlock:
	ofi_genlock_unlock(&efa_cntr->util_cntr.ep_list_lock);
	return ret;
}

#else /* !HAVE_EFA_DATA_PATH_DIRECT */

int efa_ep_export_xpu(struct fid_ep *ep, uint64_t flags,
		      struct fid_xpu_ep *xpu_ep)
{
	return -FI_ENOSYS;
}

int efa_cntr_export_xpu(struct fid_cntr *cntr, uint64_t flags,
			struct fid_xpu_cntr *xpu_cntr)
{
	return -FI_ENOSYS;
}

/*
 * An XPU context can never be created, so no object can ever hold XPU state:
 * the creates always fail and the destroys always get NULL.
 */
struct efa_xpu_ep_state *efa_xpu_ep_state_create(struct fid_xpu_ctx *ctx)
{
	return NULL;
}

struct efa_xpu_cntr_state *efa_xpu_cntr_state_create(struct fid_xpu_ctx *ctx)
{
	return NULL;
}

void efa_xpu_ep_state_destroy(struct efa_xpu_ep_state *state)
{
}

void efa_xpu_ep_detach(struct efa_base_ep *base_ep)
{
	base_ep->xpu_state = NULL;
}

void efa_xpu_ep_update_wq_credit(struct efa_xpu_ep_state *state, int wq_idx,
				 uint32_t slot, struct slist *flush)
{
}

void efa_xpu_ep_publish_done(struct efa_xpu_ep_state *state, int wq_idx)
{
}

void efa_xpu_cntr_state_destroy(struct efa_xpu_cntr_state *state)
{
}

#endif /* HAVE_EFA_DATA_PATH_DIRECT */
