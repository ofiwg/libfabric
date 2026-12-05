/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "config.h"

#include <ofi_util.h>
#include "fi_xpu_device_efa.h"

#include "efa.h"
#include "efa_domain.h"
#include "efa_base_ep.h"
#include "efa_cq.h"
#include "efa_av.h"
#include "efa_mr.h"
#include "efa_xpu.h"

/*
 * The XPU data path needs efadv_query_qp_wqs() and efadv_query_cq() to find
 * the NIC queues. Without them the provider still builds, but every
 * entry point below reports no XPU support.
 */
/*
 * No resource is reported until its device calls exist. The sizes are those
 * of fi_av_lookup2() and fi_mr_get_xpu_desc() results.
 */
static int efa_xpu_ctx_query(struct fid_xpu_ctx *ctx,
			     struct fi_xpu_ctx_attr *attr)
{
	if (!ctx || !attr)
		return -FI_EINVAL;

	attr->caps = 0;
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

	free(state);
}

/* Release what the endpoint's export took from the XPU. */
void efa_xpu_ep_detach(struct efa_base_ep *base_ep)
{
	struct efa_xpu_ep_state *state = base_ep->xpu_state;

	base_ep->xpu_state = NULL;
	efa_xpu_ep_state_destroy(state);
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

		if (base_ep->domain->device->efa_attr.max_rq_sge <
		    EFA_XPU_IO_RX_DESC_NUM_BUFS) {
			EFA_WARN(FI_LOG_EP_CTRL,
				 "device max_rq_sge %d is below the %d receive "
				 "buffer descriptors FI_XPU allows a kernel\n",
				 base_ep->domain->device->efa_attr.max_rq_sge,
				 EFA_XPU_IO_RX_DESC_NUM_BUFS);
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
		efa_xpu_ep_state_destroy(state);
		return ret;
	}
#else
	return -FI_ENOSYS;
#endif
}

#else /* !HAVE_EFA_DATA_PATH_DIRECT */

int efa_ep_export_xpu(struct fid_ep *ep, uint64_t flags,
		      struct fid_xpu_ep *xpu_ep)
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

void efa_xpu_ep_state_destroy(struct efa_xpu_ep_state *state)
{
}

void efa_xpu_ep_detach(struct efa_base_ep *base_ep)
{
	base_ep->xpu_state = NULL;
}

#endif /* HAVE_EFA_DATA_PATH_DIRECT */
