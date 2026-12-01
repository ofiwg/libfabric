/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "config.h"

#include <ofi_util.h>
#include "fi_xpu_device_efa.h"

#include "efa.h"
#include "efa_domain.h"
#include "efa_xpu.h"

/*
 * What the context can do. The exports of endpoints, CQs and counters are
 * not implemented yet, so it reports none of them; the sizes are of the
 * forms fi_av_lookup2() and fi_mr_get_xpu_desc() return.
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
	ofi_atomic_inc32(&domain->util_domain.ref);

	*ctx = &xctx->ctx;
	return 0;
}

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
