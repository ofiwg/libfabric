/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright (c) 2013-2018 Intel Corporation, Inc.  All rights reserved. */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "ofi_util.h"
#include "efa.h"
#include "efa_cntr.h"
#include "efa_hw_cntr.h"
#include "efa_cq.h"
#include "efa_xpu.h"

int efa_cntr_wait(struct fid_cntr *cntr_fid, uint64_t threshold, int timeout)
{
	struct util_cntr *cntr;
	uint64_t start, errcnt;
	int ret = -FI_ETIMEDOUT;
	int numtry = 5;
	int tryid = 0;
	int waitim = 1;
	static const int waitim_max = 1000; /* cap at 1ms */

	cntr = container_of(cntr_fid, struct util_cntr, cntr_fid);

	assert(cntr->wait);
	errcnt = ofi_atomic_get64(&cntr->err);
	start = (timeout >= 0) ? ofi_gettime_ms() : 0;

	for (tryid = 0; tryid < numtry; ++tryid) {
		cntr->progress(cntr);
		if (threshold <= ofi_atomic_get64(&cntr->cnt))
			return FI_SUCCESS;

		if (errcnt != ofi_atomic_get64(&cntr->err))
			return -FI_EAVAIL;

		if (timeout >= 0) {
			timeout -= (int)(ofi_gettime_ms() - start);
			if (timeout <= 0)
				return -FI_ETIMEDOUT;
		} else {
			tryid = 0;
		}

		ret = ofi_wait(&cntr->wait->wait_fid, waitim);
		if (ret == -FI_ETIMEDOUT)
			ret = 0;

		if (waitim < waitim_max)
			waitim *= 2;
	}

	return ret;
}

static struct fi_ops_cntr efa_cntr_ops = {
	.size = sizeof(struct fi_ops_cntr),
	.read = ofi_cntr_read,
	.readerr = ofi_cntr_readerr,
	.add = ofi_cntr_add,
	.adderr = ofi_cntr_adderr,
	.set = ofi_cntr_set,
	.seterr = ofi_cntr_seterr,
	.wait = efa_cntr_wait,
	.export_xpu = efa_cntr_export_xpu,
};

static int efa_cntr_close(struct fid *fid)
{
	struct efa_cntr *cntr;

	cntr = container_of(fid, struct efa_cntr, util_cntr.cntr_fid.fid);

	if (cntr->xpu_state)
		efa_xpu_cntr_state_destroy(cntr->xpu_state);

	efa_cntr_destruct(cntr);
	ofi_freealign(cntr);
	return 0;
}

static struct fi_ops efa_cntr_fi_ops = {
	.size = sizeof(efa_cntr_fi_ops),
	.close = efa_cntr_close,
	.bind = fi_no_bind,
	.control = fi_no_control,
	.ops_open = fi_no_ops_open,
};

void efa_cntr_progress_ibv_cq_poll_list(struct efa_cntr *efa_cntr)
	OFI_TSA_REQUIRES(efa_ibv_cq_poll_list_lock_sym)
{
	struct dlist_entry *item;
	struct efa_ibv_cq_poll_list_entry *poll_list_entry;
	struct efa_cq *efa_cq;

	assert(EFA_GENLOCK_HELD(&efa_cntr->util_cntr.ep_list_lock,
				efa_ibv_cq_poll_list_lock_sym));

	dlist_foreach(&efa_cntr->ibv_cq_poll_list, item) {
		poll_list_entry = container_of(item, struct efa_ibv_cq_poll_list_entry, entry);
		efa_cq = container_of(poll_list_entry->cq, struct efa_cq, ibv_cq);
		EFA_GENLOCK_LOCK(&efa_cq->util_cq.ep_list_lock, efa_cq_ep_list_lock_sym);
		(void) efa_cq->poll_ibv_cq(efa_env.efa_cq_read_size, poll_list_entry->cq);
		EFA_GENLOCK_UNLOCK(&efa_cq->util_cq.ep_list_lock, efa_cq_ep_list_lock_sym);
	}
}

static void efa_cntr_progress(struct util_cntr *cntr)
{
	struct efa_cntr *efa_cntr;

	efa_cntr = container_of(cntr, struct efa_cntr, util_cntr);

	EFA_GENLOCK_LOCK(&cntr->ep_list_lock, efa_ibv_cq_poll_list_lock_sym);
	efa_cntr_progress_ibv_cq_poll_list(efa_cntr);
	EFA_GENLOCK_UNLOCK(&cntr->ep_list_lock, efa_ibv_cq_poll_list_lock_sym);
}

int efa_cntr_construct(struct efa_cntr *cntr, struct fid_domain *domain,
		       struct fi_cntr_attr *attr,
		       ofi_cntr_progress_func progress, void *context)
{
	dlist_init(&cntr->ibv_cq_poll_list);
	return ofi_cntr_init(&efa_prov, domain, attr, &cntr->util_cntr,
			     progress, context);
}

void efa_cntr_destruct(struct efa_cntr *cntr)
{
	ofi_cntr_cleanup(&cntr->util_cntr);
}

#if HAVE_EFADV_CREATE_COMP_CNTR
/*
 * Open an FI_XPU counter: allocate the completion and error values in device
 * memory and open a hardware counter on their dmabufs, so the NIC writes them
 * where a kernel reads.
 */
static int efa_cntr_open_xpu(struct fid_domain *domain,
			     struct fi_cntr_attr *attr,
			     struct fid_cntr **cntr_fid, void *context)
{
	struct efa_xpu_ctx *xctx =
		container_of(attr->xpu_ctx, struct efa_xpu_ctx, ctx);
	struct fi_efa_comp_cntr_init_attr ext_attr = {
		.flags = FI_EFA_COMP_CNTR_INIT_WITH_COMP_EXTERNAL_MEM |
			 FI_EFA_COMP_CNTR_INIT_WITH_ERR_EXTERNAL_MEM,
		.comp_cntr_ext_mem.type = FI_EFA_MEMORY_LOCATION_DMABUF,
		.comp_cntr_ext_mem.dmabuf.fd = -1,
		.err_cntr_ext_mem.type = FI_EFA_MEMORY_LOCATION_DMABUF,
		.err_cntr_ext_mem.dmabuf.fd = -1,
	};
	struct fi_efa_memory_location *comp = &ext_attr.comp_cntr_ext_mem;
	struct fi_efa_memory_location *err = &ext_attr.err_cntr_ext_mem;
	struct efa_xpu_cntr_state *state;
	const uint64_t zero = 0;
	int ret;

	state = efa_xpu_cntr_state_create(attr->xpu_ctx);
	if (!state)
		return -FI_ENOMEM;

	ret = efa_xpu_alloc(xctx, sizeof(uint64_t), 0, FI_XPU_ALLOC_DMABUF,
			    &state->cntr_alloc_addr, &comp->dmabuf.fd,
			    &comp->dmabuf.offset);
	if (ret)
		goto err_destroy_state;
	state->cntr_value_dev = state->cntr_alloc_addr;

	ret = efa_xpu_alloc(xctx, sizeof(uint64_t), 0, FI_XPU_ALLOC_DMABUF,
			    &state->cntr_err_alloc_addr, &err->dmabuf.fd,
			    &err->dmabuf.offset);
	if (ret)
		goto err_put_comp_fd;
	state->cntr_err_dev = state->cntr_err_alloc_addr;

	/* Nothing else initializes the values the NIC counts in. */
	ret = ofi_copy_to_hmem(xctx->attr.iface, xctx->attr.device,
			       state->cntr_value_dev, &zero, sizeof(zero));
	if (!ret)
		ret = ofi_copy_to_hmem(xctx->attr.iface, xctx->attr.device,
				       state->cntr_err_dev, &zero, sizeof(zero));
	if (ret)
		goto err_put_fds;

	ret = efa_domain_hw_cntr_open_ext(domain, attr, cntr_fid, context,
					  &ext_attr);
	/* A created counter holds its own dmabuf references. */
	efa_xpu_put_fd(xctx, err->dmabuf.fd);
	efa_xpu_put_fd(xctx, comp->dmabuf.fd);
	if (ret) {
		EFA_WARN(FI_LOG_CNTR,
			 "An FI_XPU counter needs a hardware counter "
			 "(FI_EFA_USE_HW_CNTR=1): %s\n", fi_strerror(-ret));
		goto err_destroy_state;
	}

	container_of(*cntr_fid, struct efa_cntr, util_cntr.cntr_fid)->xpu_state =
		state;
	return FI_SUCCESS;

err_put_fds:
	efa_xpu_put_fd(xctx, err->dmabuf.fd);
err_put_comp_fd:
	efa_xpu_put_fd(xctx, comp->dmabuf.fd);
err_destroy_state:
	/* Frees whichever values were allocated. */
	efa_xpu_cntr_state_destroy(state);
	return ret;
}
#endif

int efa_cntr_open(struct fid_domain *domain, struct fi_cntr_attr *attr,
		  struct fid_cntr **cntr_fid, void *context)
{
	int ret;
	struct efa_cntr *cntr;

	/* An FI_XPU counter is a hardware counter in device memory. */
	if (attr && (attr->flags & FI_XPU)) {
#if HAVE_EFADV_CREATE_COMP_CNTR
		if (!efa_xpu_ctx_of(attr->xpu_ctx,
				    container_of(domain, struct efa_domain,
						 util_domain.domain_fid)))
			return -FI_EINVAL;
		return efa_cntr_open_xpu(domain, attr, cntr_fid, context);
#else
		return -FI_EOPNOTSUPP;
#endif
	}

	if (ofi_memalign((void **) &cntr, EFA_MEM_ALIGNMENT, sizeof(*cntr)))
		return -FI_ENOMEM;
	memset(cntr, 0, sizeof(*cntr));

#if HAVE_EFADV_CREATE_COMP_CNTR
	{
		struct efadv_comp_cntr_init_attr efa_cc_attr = {0};

		ret = efa_hw_cntr_open(domain, attr, cntr, cntr_fid, context, &efa_cc_attr);
		if (!ret) {
			return FI_SUCCESS;
		}
	}
#endif
	/* Fall back to software counter */
	ret = efa_cntr_construct(cntr, domain, attr, efa_cntr_progress, context);
	if (ret) {
		ofi_freealign(cntr);
		return ret;
	}

	*cntr_fid = &cntr->util_cntr.cntr_fid;
	cntr->util_cntr.cntr_fid.ops = &efa_cntr_ops;
	cntr->util_cntr.cntr_fid.fid.ops = &efa_cntr_fi_ops;

	EFA_INFO(FI_LOG_CNTR, "Opened software counter with cntr_fid: %p\n", *cntr_fid);
	return FI_SUCCESS;
}

void efa_cntr_report_tx_completion(struct util_ep *ep, uint64_t flags)
{
	struct util_cntr *cntr;
	struct efa_cntr *efa_cntr;

	flags &= (FI_SEND | FI_WRITE | FI_READ);
	assert(flags == FI_SEND || flags == FI_WRITE || flags == FI_READ);

	if (flags == FI_SEND)
		cntr = ep->cntrs[CNTR_TX];
	else if (flags == FI_WRITE)
		cntr = ep->cntrs[CNTR_WR];
	else if (flags == FI_READ)
		cntr = ep->cntrs[CNTR_RD];
	else
		cntr = NULL;

	if (!cntr)
		return;

	/* Skip cntr add for hardware counter */
	efa_cntr = container_of(cntr, struct efa_cntr, util_cntr);
	if (efa_cntr->ibv_comp_cntr)
		return;

	cntr->cntr_fid.ops->add(&cntr->cntr_fid, 1);
}

void efa_cntr_report_rx_completion(struct util_ep *ep, uint64_t flags)
{
	struct util_cntr *cntr;
	struct efa_cntr *efa_cntr;

	flags &= (FI_RECV | FI_REMOTE_WRITE | FI_REMOTE_READ);
	assert(flags == FI_RECV || flags == FI_REMOTE_WRITE || flags == FI_REMOTE_READ);

	if (flags == FI_RECV)
		cntr = ep->cntrs[CNTR_RX];
	else if (flags == FI_REMOTE_READ)
		cntr = ep->cntrs[CNTR_REM_RD];
	else if (flags == FI_REMOTE_WRITE)
		cntr = ep->cntrs[CNTR_REM_WR];
	else
		cntr = NULL;

	if (!cntr)
		return;

	/* Skip cntr add for hardware counter */
	efa_cntr = container_of(cntr, struct efa_cntr, util_cntr);
	if (efa_cntr->ibv_comp_cntr)
		return;

	cntr->cntr_fid.ops->add(&cntr->cntr_fid, 1);
}

void efa_cntr_report_error(struct util_ep *ep, uint64_t flags)
{
	flags = flags & (FI_SEND | FI_READ | FI_WRITE | FI_ATOMIC |
			 FI_RECV | FI_REMOTE_READ | FI_REMOTE_WRITE);

	struct util_cntr *cntr;
	struct efa_cntr *efa_cntr;

	if (flags == FI_WRITE || flags == FI_ATOMIC)
		cntr = ep->cntrs[CNTR_WR];
	else if (flags == FI_READ)
		cntr = ep->cntrs[CNTR_RD];
	else if (flags == FI_SEND)
		cntr = ep->cntrs[CNTR_TX];
	else if (flags == FI_RECV)
		cntr = ep->cntrs[CNTR_RX];
	else if (flags == FI_REMOTE_READ)
		cntr = ep->cntrs[CNTR_REM_RD];
	else if (flags == FI_REMOTE_WRITE)
		cntr = ep->cntrs[CNTR_REM_WR];
	else
		cntr = NULL;

	if (!cntr)
		return;

	/* Skip cntr adderr for hardware counter */
	efa_cntr = container_of(cntr, struct efa_cntr, util_cntr);
	if (efa_cntr->ibv_comp_cntr)
		return;

	cntr->cntr_fid.ops->adderr(&cntr->cntr_fid, 1);
}
