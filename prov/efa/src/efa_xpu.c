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

	if (!ctx || !attr)
		return -FI_EINVAL;

	xctx = container_of(ctx, struct efa_xpu_ctx, ctx);
	attr->caps = 0;
#if HAVE_EFA_DATA_PATH_DIRECT
	if (efa_env.use_data_path_direct &&
	    efa_device_support_data_path_direct(xctx->domain->device))
		attr->caps = FI_XPU_CAP_EP | FI_XPU_CAP_CQ | FI_XPU_CAP_CNTR;
#else
	(void) xctx;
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

/*
 * The CQ ring and counters are allocated at open, since the NIC needs their
 * dmabuf fd at creation; these let those paths use the context's allocator.
 */
int efa_xpu_mem_alloc(struct fid_xpu_ctx *ctx, uint64_t size,
		      uint64_t alignment, uint64_t flags, void **addr, int *fd,
		      uint64_t *offset)
{
	return efa_xpu_alloc(container_of(ctx, struct efa_xpu_ctx, ctx), size,
			     alignment, flags, addr, fd, offset);
}

void efa_xpu_mem_free(struct fid_xpu_ctx *ctx, void *addr)
{
	efa_xpu_free(container_of(ctx, struct efa_xpu_ctx, ctx), addr);
}

void efa_xpu_mem_put_fd(struct fid_xpu_ctx *ctx, int fd)
{
	if (fd < 0)
		return;

	efa_xpu_put_fd(container_of(ctx, struct efa_xpu_ctx, ctx), fd);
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

struct efa_xpu_cq_state *efa_xpu_cq_state_create(struct fid_xpu_ctx *ctx)
{
	struct efa_xpu_cq_state *state;

	state = calloc(1, sizeof(*state));
	if (!state)
		return NULL;

	state->xpu_ctx = ctx;
	ofi_atomic_inc32(&container_of(ctx, struct efa_xpu_ctx, ctx)->ref);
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

	if (state->done_registered)
		ofi_hmem_dev_unregister(xctx->attr.iface, state->done_handle);
	if (state->done_host) {
		efa_xpu_unimport(xctx, state->done_host);
		free(state->done_host);
	} else if (state->done_dev) {
		efa_xpu_free(xctx, state->done_dev);
	}

	for (i = 0; i < EFA_XPU_DONE_CNT; i++) {
		if (state->ctx_host[i]) {
			efa_xpu_unimport(xctx, state->ctx_host[i]);
			free(state->ctx_host[i]);
		}
		if (state->ctx_dev[i])
			efa_xpu_free(xctx, state->ctx_dev[i]);
		if (state->slot_dev[i])
			efa_xpu_free(xctx, state->slot_dev[i]);
		free(state->slot_cnt[i]);
	}
	for (i = 0; i < EFA_XPU_DONE_CNT; i++) {
		if (state->ddone_dev[i])
			efa_xpu_free(xctx, state->ddone_dev[i]);
	}

	free(state);
}

/*
 * Publish the host copy @val of the done-memory word at byte offset @off,
 * via the device-memory registration or the mapped host page. Called with
 * the CQ's ep_list_lock held, so two readers never advance a host copy.
 */
static void efa_xpu_publish(struct efa_xpu_ep_state *state, size_t off,
			    const uint32_t *val, size_t cnt)
{
	struct efa_xpu_ctx *xctx = container_of(state->xpu_ctx,
						struct efa_xpu_ctx, ctx);
	size_t i;
	int ret;

	if (state->done_host) {
		for (i = 0; i < cnt; i++)
			__atomic_store_n((uint32_t *) ((char *) state->done_host +
						       off) + i,
					 val[i], __ATOMIC_RELEASE);
		return;
	}

	ret = ofi_hmem_dev_reg_copy_to_hmem(xctx->attr.iface,
					    state->done_handle,
					    (char *) state->done_dev + off,
					    val, cnt * sizeof(uint32_t));
	if (OFI_UNLIKELY(ret))
		EFA_WARN(FI_LOG_CQ, "publishing an XPU done cursor failed: %d\n",
			 ret);
}

/*
 * Publish @queue's done cursor, which the CQ read now ending has advanced, and
 * take it off the read's flush list (see efa_cq_xpu_flush()).
 */
void efa_xpu_ep_publish_done(struct efa_xpu_ep_state *state, int queue)
{
	int other = !queue;

	/* Already published along with the other queue's cursor. */
	if (!state->done_listed[queue])
		return;
	state->done_listed[queue] = false;

	/*
	 * The two cursors are adjacent: if both queues report to this CQ,
	 * one copy publishes both. Otherwise copy only this queue's word;
	 * another CQ's read holds another lock, and copying its word could
	 * publish a stale value.
	 */
	if (state->done_listed[other] &&
	    state->done_cq[other] == state->done_cq[queue]) {
		state->done_listed[other] = false;
		efa_xpu_publish(state, 0, state->done, EFA_XPU_DONE_CNT);
		return;
	}

	efa_xpu_publish(state, queue * sizeof(uint32_t), &state->done[queue],
			1);
}

/*
 * Count a CQE a host CQ read consumed against @queue (descriptor @req_id).
 * The slot count, where the queue has a context table, is published at once:
 * the context is already out of the table, so the slot may be reused. The
 * done cursor goes on the CQ's flush list and is published once per read;
 * queues beyond the list's capacity are published at once.
 */
void efa_xpu_ep_note_done(struct efa_xpu_ep_state *state, int queue,
			  uint16_t req_id)
{
	if (!state->done_cq[queue])
		return;

	if (state->slot_cnt[queue]) {
		uint32_t slot = req_id & state->slot_mask[queue];

		state->slot_cnt[queue][slot]++;
		efa_xpu_publish(state, state->slot_off[queue] +
				slot * sizeof(uint32_t),
				&state->slot_cnt[queue][slot], 1);
	}

	if (state->done_bound[queue]) {
		struct efa_cq *cq = state->done_cq[queue];

		state->done[queue]++;
		if (state->done_listed[queue])
			return;
		if (cq->xpu->dirty_cnt == EFA_CQ_XPU_DIRTY_MAX) {
			efa_xpu_publish(state, queue * sizeof(uint32_t),
					&state->done[queue], 1);
			return;
		}
		cq->xpu->dirty[cq->xpu->dirty_cnt].state = state;
		cq->xpu->dirty[cq->xpu->dirty_cnt].queue = queue;
		cq->xpu->dirty_cnt++;
		state->done_listed[queue] = true;
	}
}

/*
 * Take or drop the ep_list_lock of each distinct CQ in @cq. A host CQ read
 * publishes under these, so holding them hides half set up or torn down
 * done cursors. Taken from the CQs, not the endpoint: its util_ep has
 * already let go of them by the time close detaches it.
 */
static void efa_xpu_done_lock(struct efa_cq **cq, bool lock)
	/* No lock analysis: clang cannot reason about conditional locking. */
	OFI_TSA_NO_ANALYSIS
{
	int i;

	for (i = 0; i < EFA_XPU_DONE_CNT; i++) {
		if (!cq[i] || (i && cq[i] == cq[0]))
			continue;
		if (lock)
			ofi_genlock_lock(&cq[i]->util_cq.ep_list_lock);
		else
			ofi_genlock_unlock(&cq[i]->util_cq.ep_list_lock);
	}
}

/*
 * The CQ a queue reports to, if the host reads it; NULL for an XPU CQ,
 * which only the device reads.
 */
static struct efa_cq *efa_xpu_host_cq(struct util_cq *util_cq)
{
	struct efa_cq *cq;

	if (!util_cq)
		return NULL;

	cq = container_of(util_cq, struct efa_cq, util_cq);
	return cq->xpu && cq->xpu->state ? NULL : cq;
}

/* The CQ a queue's completions go to, if the device reads it. */
static struct efa_cq *efa_xpu_dev_cq(struct util_cq *util_cq)
{
	struct efa_cq *cq;

	if (!util_cq)
		return NULL;

	cq = container_of(util_cq, struct efa_cq, util_cq);
	return cq->xpu && cq->xpu->state ? cq : NULL;
}

/* Point the host poll of the QP's @queue at a context table, or at none. */
static void efa_xpu_qp_set_ctx(struct efa_base_ep *base_ep, struct efa_cq *cq,
			       int queue, const uint64_t *ctx, uint32_t mask)
{
	struct efa_data_path_direct_qp *dqp = &base_ep->qp->data_path_direct_qp;
	struct efa_cq *lock[EFA_XPU_DONE_CNT] = { cq, NULL };

	efa_xpu_done_lock(lock, true);
	if (queue == EFA_XPU_SQ_DONE) {
		dqp->sq.xpu_ctx = ctx;
		dqp->sq.xpu_ctx_mask = mask;
	} else {
		dqp->rq.xpu_ctx = ctx;
		dqp->rq.xpu_ctx_mask = mask;
	}
	efa_xpu_done_lock(lock, false);
}

/*
 * The CQ a queue reports to: the one bound for its direction, else the other,
 * as efa_base_ep_create_and_enable_qp() created the QP. fi_enable() ensures
 * every queue of an enabled endpoint has one.
 */
static struct util_cq *efa_xpu_queue_cq(struct efa_base_ep *base_ep, int queue)
{
	struct util_cq *tx = base_ep->util_ep.tx_cq;
	struct util_cq *rx = base_ep->util_ep.rx_cq;

	if (queue == EFA_XPU_SQ_DONE)
		return tx ? tx : rx;
	return rx ? rx : tx;
}

/*
 * Give the queues whose descriptors cannot carry the context a context table:
 * always the RQ (16-bit request ID), and the SQ when !@sq_req_id_64. A post
 * stores the context at its slot and puts the slot in the request ID; the
 * completion takes it back out. One 8-byte entry per ring slot; the 16-bit
 * request ID limits the ring to 64Ki entries.
 *
 * Each table has one copy, where the completions are read. For a host-read
 * CQ it is a host page mapped for the device (device stores are posted PCIe
 * writes, coherent for the host poll); for a device-read CQ it is device
 * memory, found through the CQ's QP map.
 *
 * Completions can return out of order, so a poster checks a per-slot count of
 * consumed completions before reusing an entry (efa_xpu_wq_slot_free()). For
 * a device-read CQ the counts are allocated here and advanced by the device
 * CQ read; for a host-read CQ they share the done cursors' memory
 * (efa_xpu_ep_done_setup()).
 */
static int efa_xpu_ep_ctx_setup(struct efa_xpu_ctx *xctx,
				struct efa_base_ep *base_ep,
				struct efa_xpu_ep_state *state,
				struct efa_xpu_ep *h_ep, bool sq_req_id_64)
{
	struct util_cq *ucq[EFA_XPU_DONE_CNT] = {
		efa_xpu_queue_cq(base_ep, EFA_XPU_SQ_DONE),
		efa_xpu_queue_cq(base_ep, EFA_XPU_RQ_DONE),
	};
	struct efa_xpu_wq *wq[EFA_XPU_DONE_CNT] = { &h_ep->sq, &h_ep->rq };
	bool need[EFA_XPU_DONE_CNT] = { !sq_req_id_64, h_ep->rq.buf != NULL };
	size_t page = ofi_get_page_size();
	int i, ret;

	for (i = 0; i < EFA_XPU_DONE_CNT; i++)
		state->queue_mask[i] = wq[i]->queue_mask;

	for (i = 0; i < EFA_XPU_DONE_CNT; i++) {
		uint32_t entries = wq[i]->queue_mask + 1;
		size_t size = (size_t) entries * sizeof(uint64_t);
		struct efa_cq *cq;
		void *dev = NULL;

		if (!need[i] || !ucq[i])
			continue;

		if (entries > (1u << 16)) {
			EFA_WARN(FI_LOG_EP_CTRL,
				 "XPU queue %d of %u entries is too deep for a "
				 "16-bit request ID to name its slots\n", i,
				 entries);
			return -FI_EOPNOTSUPP;
		}

		cq = container_of(ucq[i], struct efa_cq, util_cq);
		if (!(cq->xpu && cq->xpu->state)) {
			size = ofi_get_aligned_size(size, page);
			ret = ofi_memalign(&state->ctx_host[i], page, size);
			if (ret)
				return -FI_ENOMEM;
			memset(state->ctx_host[i], 0, size);
			ret = efa_xpu_import(xctx, state->ctx_host[i], size,
					     FI_XPU_IMPORT_DEVICEMAP, &dev);
			if (ret) {
				free(state->ctx_host[i]);
				state->ctx_host[i] = NULL;
				return ret;
			}
			state->ctx_host_cq[i] = cq;
			efa_xpu_qp_set_ctx(base_ep, cq, i, state->ctx_host[i],
					   wq[i]->queue_mask);
		} else {
			size_t slot_size = (size_t) entries * sizeof(uint32_t);
			uint32_t *zero;

			ret = efa_xpu_alloc(xctx, size, 64, 0, &dev, NULL, NULL);
			if (ret)
				return ret;
			state->ctx_dev[i] = dev;

			zero = calloc(1, slot_size);
			if (!zero)
				return -FI_ENOMEM;
			ret = efa_xpu_alloc(xctx, slot_size, 64, 0,
					    &state->slot_dev[i], NULL, NULL);
			if (!ret)
				ret = ofi_copy_to_hmem(xctx->attr.iface,
						       xctx->attr.device,
						       state->slot_dev[i], zero,
						       slot_size);
			free(zero);
			if (ret)
				return ret;
			wq[i]->slot_done = state->slot_dev[i];
		}
		wq[i]->ctx = dev;
	}

	return 0;
}

/*
 * Give the endpoint's queues done cursors.
 *
 * Device-read CQ: plain device memory, advanced by the device CQ read through
 * the CQ's QP map (efa_xpu_cq_map_insert()). Host-read CQ: device memory
 * registered for host stores (gdrcopy for CUDA), so waiting posters read
 * locally; failing that, a host page mapped for the device, read by a poster
 * only when its cached view says the queue is full. If neither works the
 * export fails: every exported queue has a done cursor.
 *
 * Depths are the endpoint's advertised ones, so a CQ sized for tx + rx depth
 * cannot overflow. A post gets -FI_EAGAIN until descriptors older than the
 * depth complete, and only those older than the staging limit are known to
 * be rung (efa_xpu_wq_room()), so a staging limit not below the depth is
 * lowered to half the depth.
 *
 * Host-read queues with a context table also get per-slot completion counts
 * here, after the cursors, so a late completion's context is not overwritten.
 */
static int efa_xpu_ep_done_setup(struct efa_xpu_ctx *xctx,
				 struct efa_base_ep *base_ep,
				 struct efa_xpu_ep_state *state,
				 struct efa_xpu_ep *h_ep)
{
	struct efa_cq *cq[EFA_XPU_DONE_CNT];
	struct efa_xpu_wq *wq[EFA_XPU_DONE_CNT] = { &h_ep->sq, &h_ep->rq };
	uint32_t depth[EFA_XPU_DONE_CNT];
	bool bound[EFA_XPU_DONE_CNT], slots = false;
	size_t page = ofi_get_page_size();
	size_t size = 64;	/* the cursors, then the slot counts */
	void *dev = NULL, *zero;
	int i, ret;

	struct efa_cq *dcq[EFA_XPU_DONE_CNT];
	bool dbound[EFA_XPU_DONE_CNT];

	for (i = 0; i < EFA_XPU_DONE_CNT; i++) {
		struct util_cq *ucq = efa_xpu_queue_cq(base_ep, i);

		/* The receive queue may not exist; the send queue always does. */
		if (i == EFA_XPU_RQ_DONE && !h_ep->rq.buf) {
			cq[i] = dcq[i] = NULL;
			continue;
		}
		if (!ucq) {
			EFA_WARN(FI_LOG_EP_CTRL,
				 "XPU endpoint queue %d reports to no CQ\n", i);
			return -FI_ENOCQ;
		}
		cq[i] = efa_xpu_host_cq(ucq);
		dcq[i] = efa_xpu_dev_cq(ucq);
	}
	/*
	 * Use the advertised depths (what the QP was created with and what
	 * applications size CQs from), not the possibly larger rings, or a
	 * kernel could overflow a CQ sized for tx + rx depth.
	 */
	depth[EFA_XPU_SQ_DONE] = MIN(h_ep->sq.queue_mask + 1,
				     (uint32_t) efa_base_ep_get_tx_pool_size(base_ep));
	depth[EFA_XPU_RQ_DONE] = MIN(h_ep->rq.queue_mask + 1,
				     (uint32_t) efa_base_ep_get_rx_pool_size(base_ep));

	/*
	 * Ringing early is always safe, so a queue whose depth is within its
	 * staging limit (max_batch) rings at least every half queue.
	 */
	for (i = 0; i < EFA_XPU_DONE_CNT; i++) {
		if ((cq[i] || dcq[i]) && depth[i] <= wq[i]->max_batch)
			wq[i]->max_batch = depth[i] / 2;
		bound[i] = cq[i] != NULL;
		dbound[i] = dcq[i] != NULL;

		if (state->ctx_host[i]) {
			uint32_t entries = wq[i]->queue_mask + 1;

			state->slot_cnt[i] = calloc(entries, sizeof(uint32_t));
			if (!state->slot_cnt[i])
				return -FI_ENOMEM;
			state->slot_mask[i] = wq[i]->queue_mask;
			state->slot_off[i] = size;
			size += ofi_get_aligned_size(entries * sizeof(uint32_t),
						     64);
			cq[i] = state->ctx_host_cq[i];
			slots = true;
		} else if (!bound[i]) {
			cq[i] = NULL;
		}
	}
	for (i = 0; i < EFA_XPU_DONE_CNT; i++) {
		uint32_t dzero = 0;

		if (!dbound[i])
			continue;
		ret = efa_xpu_alloc(xctx, 64, 64, 0, &state->ddone_dev[i],
				    NULL, NULL);
		if (!ret)
			ret = ofi_copy_to_hmem(xctx->attr.iface,
					       xctx->attr.device,
					       state->ddone_dev[i], &dzero,
					       sizeof(dzero));
		if (ret) {
			EFA_WARN(FI_LOG_EP_CTRL,
				 "no device memory for the XPU done cursors: "
				 "%d\n", ret);
			return ret;
		}
		wq[i]->done = state->ddone_dev[i];
		wq[i]->depth = depth[i];
		wq[i]->done_seen = 0;
		state->dev_cq[i] = dcq[i];
	}

	if (!cq[EFA_XPU_SQ_DONE] && !cq[EFA_XPU_RQ_DONE])
		return 0;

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
					    &state->done_handle);
	if (!ret) {
		state->done_registered = true;
		state->done_dev = dev;
	} else {
		if (dev)
			efa_xpu_free(xctx, dev);
		dev = NULL;

		size = ofi_get_aligned_size(size, page);
		ret = ofi_memalign(&state->done_host, page, size);
		if (!ret) {
			memset(state->done_host, 0, size);
			ret = efa_xpu_import(xctx, state->done_host, size,
					     FI_XPU_IMPORT_DEVICEMAP, &dev);
		}
		if (ret) {
			free(state->done_host);
			state->done_host = NULL;
			EFA_WARN(FI_LOG_EP_CTRL,
				 "no device memory for the XPU done cursors%s: "
				 "%d\n", slots ? " and slot counts" : "", ret);
			return ret;
		}
		state->done_dev = dev;
	}

	for (i = 0; i < EFA_XPU_DONE_CNT; i++) {
		if (state->slot_cnt[i])
			wq[i]->slot_done = (uint32_t *)
				((char *) state->done_dev + state->slot_off[i]);
		if (!bound[i])
			continue;
		wq[i]->done = (uint32_t *) state->done_dev + i;
		wq[i]->depth = depth[i];
		wq[i]->done_seen = 0;
	}

	/*
	 * Start publishing under the CQs' lock, so a read in progress never
	 * sees half of it.
	 */
	efa_xpu_done_lock(cq, true);
	for (i = 0; i < EFA_XPU_DONE_CNT; i++) {
		if (!cq[i] || cq[i]->xpu)
			continue;
		cq[i]->xpu = calloc(1, sizeof(*cq[i]->xpu));
		if (!cq[i]->xpu) {
			efa_xpu_done_lock(cq, false);
			return -FI_ENOMEM;
		}
	}
	for (i = 0; i < EFA_XPU_DONE_CNT; i++) {
		if (!cq[i])
			continue;
		state->done_bound[i] = bound[i];
		state->done_cq[i] = cq[i];
		cq[i]->xpu->publishers++;
		cq[i]->ibv_cq.xpu_publish = true;
	}
	efa_xpu_done_lock(cq, false);
	return 0;
}

/* ----------------------------------------------------------------
 * XPU CQ QP map
 * ---------------------------------------------------------------- */

/*
 * The XPU CQ's QP map is live (struct efa_xpu_cq_qp). A row is inserted when
 * an endpoint with a queue on this CQ is exported, before or after the CQ
 * export, and removed when the endpoint closes. A row is written with its
 * state empty, then made live and later cleared by a store of the state
 * alone, so a kernel sees it whole or not at all. Memory a cleared row names
 * is kept until the CQ closes (efa_xpu_cq_retire()), so a reader that found
 * the row earlier finishes safely.
 *
 * The map and its host copy are allocated by the first endpoint or CQ export.
 * Called with the CQ's ep_list_lock held.
 */
static int efa_xpu_cq_map_get(struct efa_xpu_ctx *xctx,
			      struct efa_xpu_cq_state *cs)
{
	size_t size = ((size_t) xctx->domain->device->qp_table_sz_m1 + 1) *
		      sizeof(struct efa_xpu_cq_qp);
	void *dev = NULL;
	int ret;

	if (cs->qp_map_dev)
		return 0;

	cs->qp_map_host = calloc(1, size);
	if (!cs->qp_map_host)
		return -FI_ENOMEM;
	ret = efa_xpu_alloc(xctx, size, 64, 0, &dev, NULL, NULL);
	if (!ret)
		ret = ofi_copy_to_hmem(xctx->attr.iface, xctx->attr.device,
				       dev, cs->qp_map_host, size);
	if (ret) {
		EFA_WARN(FI_LOG_CQ,
			 "no device memory for the XPU CQ's QP map: %d\n", ret);
		if (dev)
			efa_xpu_free(xctx, dev);
		free(cs->qp_map_host);
		cs->qp_map_host = NULL;
		return ret;
	}
	cs->qp_map_dev = dev;
	return 0;
}

/* Store the state of row @idx on the device, alone. */
static int efa_xpu_cq_row_state(struct efa_xpu_ctx *xctx,
				struct efa_xpu_cq_state *cs, uint32_t idx,
				uint32_t val)
{
	struct efa_xpu_cq_qp *row = (struct efa_xpu_cq_qp *) cs->qp_map_host +
				    idx;
	struct efa_xpu_cq_qp *dev = (struct efa_xpu_cq_qp *) cs->qp_map_dev +
				    idx;

	row->state = val;
	return ofi_copy_to_hmem(xctx->attr.iface, xctx->attr.device,
				&dev->state, &row->state, sizeof(row->state));
}

/*
 * Insert the endpoint QP's row in @efa_cq's map: the done cursor of each
 * queue reporting to the CQ, plus the context table, slot counts and QP
 * generation where the queue has a table.
 */
static int efa_xpu_cq_map_insert(struct efa_cq *efa_cq,
				 struct efa_base_ep *base_ep,
				 struct efa_xpu_ep_state *state)
	/* No lock analysis: the CQ's ep_list_lock is taken by hand. */
	OFI_TSA_NO_ANALYSIS
{
	struct efa_xpu_cq_state *cs = efa_cq->xpu->state;
	struct efa_xpu_ctx *xctx = container_of(cs->xpu_ctx, struct efa_xpu_ctx,
						ctx);
	struct efa_data_path_direct_qp *dqp = &base_ep->qp->data_path_direct_qp;
	struct util_cq *ucq[EFA_XPU_DONE_CNT] = { base_ep->util_ep.tx_cq,
						  base_ep->util_ep.rx_cq };
	struct efa_xpu_cq_qp tmp = { 0 }, *row, *dev;
	uint32_t idx;
	int q, ret;

	ofi_genlock_lock(&efa_cq->util_cq.ep_list_lock);
	ret = efa_xpu_cq_map_get(xctx, cs);
	if (ret)
		goto out;

	idx = state->qpn & xctx->domain->device->qp_table_sz_m1;
	row = (struct efa_xpu_cq_qp *) cs->qp_map_host + idx;
	dev = (struct efa_xpu_cq_qp *) cs->qp_map_dev + idx;
	if (row->state == EFA_XPU_CQ_QP_LIVE && row->qpn != state->qpn) {
		EFA_WARN(FI_LOG_CQ, "QP %u and QP %u share an XPU CQ map row\n",
			 row->qpn, state->qpn);
		ret = -FI_EBUSY;
		goto out;
	}

	tmp.qpn = state->qpn;
	tmp.state = EFA_XPU_CQ_QP_EMPTY;
	for (q = 0; q < EFA_XPU_DONE_CNT; q++) {
		uint32_t *done = NULL;

		if (ucq[q] != &efa_cq->util_cq)
			continue;
		if (state->dev_cq[q] == efa_cq)
			done = state->ddone_dev[q];
		if (q == EFA_XPU_SQ_DONE) {
			tmp.sq_done = done;
			tmp.sq_ctx = state->ctx_dev[q];
			tmp.sq_slot_done = state->slot_dev[q];
			tmp.sq_mask = state->queue_mask[q];
			tmp.sq_gen = dqp->sq.wq.shifted_gen;
		} else {
			tmp.rq_done = done;
			tmp.rq_ctx = state->ctx_dev[q];
			tmp.rq_slot_done = state->slot_dev[q];
			tmp.rq_mask = state->queue_mask[q];
			tmp.rq_gen = dqp->rq.wq.shifted_gen;
		}
	}
	*row = tmp;
	ret = ofi_copy_to_hmem(xctx->attr.iface, xctx->attr.device, dev, row,
			       sizeof(*row));
	if (!ret)
		ret = efa_xpu_cq_row_state(xctx, cs, idx, EFA_XPU_CQ_QP_LIVE);
	if (ret)
		EFA_WARN(FI_LOG_CQ,
			 "could not publish QP %u to the XPU CQ: %d\n",
			 state->qpn, ret);
out:
	ofi_genlock_unlock(&efa_cq->util_cq.ep_list_lock);
	return ret;
}

/* Take the row of QP @qpn out of the map of @efa_cq, if it is there. */
static void efa_xpu_cq_map_remove(struct efa_cq *efa_cq, uint32_t qpn)
	/* No lock analysis: the CQ's ep_list_lock is taken by hand. */
	OFI_TSA_NO_ANALYSIS
{
	struct efa_xpu_cq_state *cs = efa_cq->xpu->state;
	struct efa_xpu_ctx *xctx = container_of(cs->xpu_ctx, struct efa_xpu_ctx,
						ctx);
	struct efa_xpu_cq_qp *row;
	uint32_t idx;

	ofi_genlock_lock(&efa_cq->util_cq.ep_list_lock);
	if (cs->qp_map_host) {
		idx = qpn & xctx->domain->device->qp_table_sz_m1;
		row = (struct efa_xpu_cq_qp *) cs->qp_map_host + idx;
		if (row->state == EFA_XPU_CQ_QP_LIVE && row->qpn == qpn &&
		    efa_xpu_cq_row_state(xctx, cs, idx, EFA_XPU_CQ_QP_EMPTY))
			EFA_WARN(FI_LOG_CQ,
				 "could not clear QP %u from the XPU CQ\n", qpn);
	}
	ofi_genlock_unlock(&efa_cq->util_cq.ep_list_lock);
}

/*
 * Hand @addr, device memory a kernel may still reach through a cleared row,
 * to @efa_cq to free at close. If the list cannot grow, leak it rather than
 * free it under a reader.
 */
static void efa_xpu_cq_retire(struct efa_cq *efa_cq, void *addr)
	/* No lock analysis: the CQ's ep_list_lock is taken by hand. */
	OFI_TSA_NO_ANALYSIS
{
	struct efa_xpu_cq_state *cs = efa_cq->xpu->state;

	if (!addr)
		return;

	ofi_genlock_lock(&efa_cq->util_cq.ep_list_lock);
	if (cs->retired_cnt == cs->retired_cap) {
		size_t cap = cs->retired_cap ? cs->retired_cap * 2 : 8;
		void **r = realloc(cs->retired, cap * sizeof(*r));

		if (!r) {
			EFA_WARN(FI_LOG_CQ, "leaking %p, still reachable from "
				 "the XPU CQ\n", addr);
			goto out;
		}
		cs->retired = r;
		cs->retired_cap = cap;
	}
	cs->retired[cs->retired_cnt++] = addr;
out:
	ofi_genlock_unlock(&efa_cq->util_cq.ep_list_lock);
}

/*
 * Release the endpoint's XPU state, first taking it out of reach of a host CQ
 * read that may be publishing through it.
 */
void efa_xpu_ep_detach(struct efa_base_ep *base_ep)
{
	struct efa_xpu_ep_state *state = base_ep->xpu_state;
	struct efa_cq *cq[EFA_XPU_DONE_CNT];
	int i;

	if (!state)
		return;

	memcpy(cq, state->done_cq, sizeof(cq));
	efa_xpu_done_lock(cq, true);
	for (i = 0; i < EFA_XPU_DONE_CNT; i++) {
		if (cq[i]) {
			cq[i]->xpu->publishers--;
			cq[i]->ibv_cq.xpu_publish = cq[i]->xpu->publishers > 0;
		}
		state->done_cq[i] = NULL;
	}
	base_ep->xpu_state = NULL;
	efa_xpu_done_lock(cq, false);

	/* Take the context tables out of the host poll's reach before they are
	 * freed. */
	for (i = 0; i < EFA_XPU_DONE_CNT; i++) {
		if (state->ctx_host[i] && base_ep->qp)
			efa_xpu_qp_set_ctx(base_ep, state->ctx_host_cq[i], i,
					   NULL, 0);
	}

	/*
	 * Clear the endpoint's rows from device-read CQ maps and hand those
	 * CQs the memory the rows name: a kernel that found a row earlier may
	 * still be using it.
	 */
	for (i = 0; i < EFA_XPU_DONE_CNT; i++) {
		struct efa_cq *dcq = state->dev_cq[i];

		if (!dcq)
			continue;
		efa_xpu_cq_map_remove(dcq, state->qpn);
		efa_xpu_cq_retire(dcq, state->ctx_dev[i]);
		efa_xpu_cq_retire(dcq, state->slot_dev[i]);
		efa_xpu_cq_retire(dcq, state->ddone_dev[i]);
		state->ctx_dev[i] = NULL;
		state->slot_dev[i] = NULL;
		state->ddone_dev[i] = NULL;
	}

	efa_xpu_ep_state_destroy(state);
}

void efa_xpu_cq_state_destroy(struct efa_xpu_cq_state *state)
{
	struct efa_xpu_ctx *xctx;

	if (!state)
		return;

	xctx = container_of(state->xpu_ctx, struct efa_xpu_ctx, ctx);

	if (state->dev_cq)
		efa_xpu_free(xctx, state->dev_cq);

	if (state->cq_buf_dev)
		efa_xpu_free(xctx, state->cq_buf_dev);

	if (state->qp_map_dev)
		efa_xpu_free(xctx, state->qp_map_dev);
	free(state->qp_map_host);

	for (size_t i = 0; i < state->retired_cnt; i++)
		efa_xpu_free(xctx, state->retired[i]);
	free(state->retired);

	ofi_atomic_dec32(&xctx->ref);
	free(state);
}

void efa_xpu_cntr_state_destroy(struct efa_xpu_cntr_state *state)
{
	struct efa_xpu_ctx *xctx;

	if (!state)
		return;

	xctx = container_of(state->xpu_ctx, struct efa_xpu_ctx, ctx);

	if (state->dev_cntr)
		efa_xpu_free(xctx, state->dev_cntr);

	if (state->cntr_alloc_addr)
		efa_xpu_free(xctx, state->cntr_alloc_addr);
	if (state->cntr_err_alloc_addr)
		efa_xpu_free(xctx, state->cntr_err_alloc_addr);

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
		bool sq_req_id_64;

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

		/*
		 * With 64-bit SQ request IDs (device support and
		 * FI_EFA_USE_SQ_REQ_ID_64_BIT, which the host path also
		 * follows), a device WQE carries the context in its request ID.
		 * Otherwise the 16-bit ID carries the SQ slot and the context
		 * goes in a context table (efa_xpu_ep_ctx_setup()).
		 */
#if HAVE_EFADV_WQ_ATTR_CAPS
		sq_req_id_64 = (qp_sq_attr.caps & EFADV_WQ_CAPS_64_BIT_REQ_ID) &&
			       efa_env.use_sq_req_id_64_bit;
#else
		sq_req_id_64 = false;
#endif

		state = efa_xpu_ep_state_create(fid_ctx);
		if (!state)
			return -FI_ENOMEM;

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
		if (qp_rq_attr.num_entries) {
			h_ep.rq.queue_mask = qp_rq_attr.num_entries - 1;
			h_ep.rq.queue_size_shift =
				__builtin_ctz(qp_rq_attr.num_entries);
			h_ep.rq.max_batch = qp_rq_attr.max_batch;
			h_ep.rq.entry_size = qp_rq_attr.entry_size;
			h_ep.rq.pc = 0;
			h_ep.rq.released = 0;
			h_ep.rq.db_rung = 0;
			h_ep.rq.init_phase = 0;
			h_ep.rq.shifted_gen =
				base_ep->qp->data_path_direct_qp.rq.wq.shifted_gen;
		}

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

		/* Map RQ buffer (host RAM) and doorbell (BAR MMIO) if present. */
		if (qp_rq_attr.buffer) {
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
					   sq_req_id_64);
		if (ret)
			goto err_destroy_state;

		ret = efa_xpu_ep_done_setup(xctx, base_ep, state, &h_ep);
		if (ret)
			goto err_destroy_state;

		/*
		 * A device-side CQ read finds this QP through its CQ's map, so
		 * put it there now, whether the CQ has been exported or not.
		 */
		state->qpn = base_ep->qp->qp_num;
		for (int q = 0; q < EFA_XPU_DONE_CNT; q++) {
			struct efa_cq *dcq = state->dev_cq[q];

			if (!dcq || (q && dcq == state->dev_cq[0]))
				continue;
			ret = efa_xpu_cq_map_insert(dcq, base_ep, state);
			if (ret)
				goto err_destroy_state;
		}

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
		/* Detach rather than destroy: the done cursors may already be
		 * published through the endpoint's CQs. */
		base_ep->xpu_state = state;
		efa_xpu_ep_detach(base_ep);
		return ret;
	}
#else
	return -FI_ENOSYS;
#endif
}

/* ----------------------------------------------------------------
 * CQ export
 * ---------------------------------------------------------------- */

int efa_cq_export_xpu(struct fid_cq *cq, uint64_t flags,
		      struct fid_xpu_cq *xpu_cq)
{
	struct efa_cq *efa_cq;
	struct efa_xpu_cq_state *cs;
	struct efa_xpu_ctx *xctx;
	struct efa_xpu_cq *dev_cq;
	struct fid_xpu_ctx *fid_ctx;
	void *dev_buf = NULL;
	int ret;

	if (!cq || !xpu_cq)
		return -FI_EINVAL;

	efa_cq = container_of(cq, struct efa_cq, util_cq.cq_fid);

	cs = efa_cq->xpu ? efa_cq->xpu->state : NULL;
	if (!cs)
		return -FI_ENODATA;
	fid_ctx = cs->xpu_ctx;
	if (!fid_ctx)
		return -FI_EINVAL;

	xctx = container_of(fid_ctx, struct efa_xpu_ctx, ctx);

#if HAVE_EFADV_QUERY_CQ
	{
		struct efadv_cq_attr efadv_attr = {0};
		struct efa_xpu_cq h_cq = {0};

		if (!cs->cq_buf_dev)
			return -FI_ENODATA;

		/* A CQ is exported once: exporting it again returns the
		 * same handle. */
		if (cs->dev_cq) {
			xpu_cq->fid.fclass = FI_CLASS_CQ;
			xpu_cq->fid.prov_id = FI_XPU_PROV_EFA;
			xpu_cq->fid.prov_ctx =
				(uint64_t)(uintptr_t)cs->dev_cq;
			return FI_SUCCESS;
		}

		ret = efadv_query_cq(ibv_cq_ex_to_cq(efa_cq->ibv_cq.ibv_cq_ex),
				     &efadv_attr, sizeof(efadv_attr));
		if (ret)
			return (ret == EOPNOTSUPP) ? -FI_EOPNOTSUPP : -FI_EINVAL;

		/* Device-side CQ descriptor: plain device memory, no dmabuf. */
		ret = efa_xpu_alloc(xctx, sizeof(struct efa_xpu_cq), 64, 0,
				    &dev_buf, NULL, NULL);
		if (ret)
			return ret;
		cs->dev_cq = dev_buf;
		dev_cq = (struct efa_xpu_cq *)dev_buf;

		/*
		 * Build the descriptor on the host; buf is the ring allocated
		 * at open (EXT_MEM_DMABUF), which the kernel polls directly.
		 */
		h_cq.version = fi_version();
		h_cq.buf = (uint8_t *)cs->cq_buf_dev;
		h_cq.entry_size = efadv_attr.entry_size;
		h_cq.queue_mask = efadv_attr.num_entries - 1;
		h_cq.queue_size_shift = __builtin_ctz(efadv_attr.num_entries);
		h_cq.cc = 0;
		h_cq.init_phase = 1;
		/*
		 * What a device poll writes to the caller, unlike entry_size,
		 * the NIC's ring entry.
		 */
		h_cq.format = efa_cq->xpu->format;
		h_cq.user_entry_size = efa_cq->entry_size;
		/*
		 * Get the QP map; it holds the endpoints exported so far and
		 * takes later ones (efa_xpu_cq_map_insert()).
		 */
		ofi_genlock_lock(&efa_cq->util_cq.ep_list_lock);
		ret = efa_xpu_cq_map_get(xctx, cs);
		ofi_genlock_unlock(&efa_cq->util_cq.ep_list_lock);
		if (ret) {
			efa_xpu_free(xctx, dev_buf);
			cs->dev_cq = NULL;
			return ret;
		}
		h_cq.qp_map = cs->qp_map_dev;
		h_cq.qp_map_mask = xctx->domain->device->qp_table_sz_m1;

		ret = ofi_copy_to_hmem(xctx->attr.iface, xctx->attr.device,
				       dev_cq, &h_cq, sizeof(h_cq));
		if (ret) {
			EFA_WARN(FI_LOG_CQ,
				 "ofi_copy_to_hmem failed for XPU cq: %d\n",
				 ret);
			efa_xpu_free(xctx, dev_buf);
			cs->dev_cq = NULL;
			return ret;
		}

		xpu_cq->fid.fclass = FI_CLASS_CQ;
		xpu_cq->fid.prov_id = FI_XPU_PROV_EFA;
		xpu_cq->fid.prov_ctx = (uint64_t)(uintptr_t)dev_cq;

		return FI_SUCCESS;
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
	struct efa_xpu_ctx *xctx;
	struct efa_xpu_cntr *dev_cntr;
	struct fid_xpu_ctx *fid_ctx;
	void *dev_buf = NULL;
	int ret;

	if (!cntr || !xpu_cntr)
		return -FI_EINVAL;

	efa_cntr = container_of(cntr, struct efa_cntr,
				util_cntr.cntr_fid);

	if (!efa_cntr->xpu_state || !efa_cntr->xpu_state->cntr_value_dev)
		return -FI_ENODATA;
	fid_ctx = efa_cntr->xpu_state->xpu_ctx;
	if (!fid_ctx)
		return -FI_EINVAL;

	xctx = container_of(fid_ctx, struct efa_xpu_ctx, ctx);

	/*
	 * A counter is exported once: a later call hands back the same handle,
	 * which a kernel may already be reading.
	 */
	if (efa_cntr->xpu_state->dev_cntr) {
		xpu_cntr->fid.fclass = FI_CLASS_CNTR;
		xpu_cntr->fid.prov_id = FI_XPU_PROV_EFA;
		xpu_cntr->fid.prov_ctx =
			(uint64_t) (uintptr_t) efa_cntr->xpu_state->dev_cntr;
		return FI_SUCCESS;
	}

	{
		struct efa_xpu_cntr h_cntr = {0};

		/* Device-side counter descriptor: plain device memory. */
		ret = efa_xpu_alloc(xctx, sizeof(struct efa_xpu_cntr), 64, 0,
				    &dev_buf, NULL, NULL);
		if (ret)
			return ret;
		efa_cntr->xpu_state->dev_cntr = dev_buf;
		dev_cntr = (struct efa_xpu_cntr *)dev_buf;

		/*
		 * Build the descriptor on the host; the values are the dmabuf
		 * buffers allocated at open, written by the NIC and read by
		 * the kernel.
		 */
		h_cntr.version = fi_version();
		h_cntr.value = (volatile uint64_t *)
			efa_cntr->xpu_state->cntr_value_dev;
		h_cntr.err_value = (volatile uint64_t *)
			efa_cntr->xpu_state->cntr_err_dev;

		ret = ofi_copy_to_hmem(xctx->attr.iface, xctx->attr.device,
				       dev_cntr, &h_cntr, sizeof(h_cntr));
		if (ret) {
			EFA_WARN(FI_LOG_CNTR,
				 "ofi_copy_to_hmem failed for XPU cntr: %d\n",
				 ret);
			efa_xpu_free(xctx, dev_buf);
			efa_cntr->xpu_state->dev_cntr = NULL;
			return ret;
		}

		xpu_cntr->fid.fclass = FI_CLASS_CNTR;
		xpu_cntr->fid.prov_id = FI_XPU_PROV_EFA;
		xpu_cntr->fid.prov_ctx = (uint64_t)(uintptr_t)dev_cntr;

		return FI_SUCCESS;
	}
}

#else /* !HAVE_EFA_DATA_PATH_DIRECT */

int efa_ep_export_xpu(struct fid_ep *ep, uint64_t flags,
		      struct fid_xpu_ep *xpu_ep)
{
	return -FI_ENOSYS;
}

int efa_cq_export_xpu(struct fid_cq *cq, uint64_t flags,
		      struct fid_xpu_cq *xpu_cq)
{
	return -FI_ENOSYS;
}

int efa_cntr_export_xpu(struct fid_cntr *cntr, uint64_t flags,
			struct fid_xpu_cntr *xpu_cntr)
{
	return -FI_ENOSYS;
}

int efa_xpu_mem_alloc(struct fid_xpu_ctx *ctx, uint64_t size,
		      uint64_t alignment, uint64_t flags, void **addr, int *fd,
		      uint64_t *offset)
{
	return -FI_ENOSYS;
}

void efa_xpu_mem_free(struct fid_xpu_ctx *ctx, void *addr)
{
}

void efa_xpu_mem_put_fd(struct fid_xpu_ctx *ctx, int fd)
{
}

/*
 * An XPU context can never be created, so no object can ever hold XPU state:
 * the creates always fail and the destroys always get NULL.
 */
struct efa_xpu_ep_state *efa_xpu_ep_state_create(struct fid_xpu_ctx *ctx)
{
	return NULL;
}

struct efa_xpu_cq_state *efa_xpu_cq_state_create(struct fid_xpu_ctx *ctx)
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

void efa_xpu_ep_note_done(struct efa_xpu_ep_state *state, int queue,
			  uint16_t req_id)
{
}

void efa_xpu_ep_publish_done(struct efa_xpu_ep_state *state, int queue)
{
}

void efa_xpu_cq_state_destroy(struct efa_xpu_cq_state *state)
{
}

void efa_xpu_cntr_state_destroy(struct efa_xpu_cntr_state *state)
{
}

#endif /* HAVE_EFA_DATA_PATH_DIRECT */
