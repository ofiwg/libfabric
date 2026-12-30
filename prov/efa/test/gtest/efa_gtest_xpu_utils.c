/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "efa.h"
#include "efa_av.h"
#include "efa_cntr.h"
#include "efa_cq.h"
#include "efa_mr.h"
#include "efa_xpu.h"
#include "efa_gtest_xpu_utils.h"

int efa_test_xpu_device_support(void)
{
	/* What the provider advertises FI_XPU on: see efa_prov.c. */
	return efa_device_support_data_path_direct(&g_efa_selected_device_list[0]);
}

int efa_test_xpu_cntr_support(void)
{
	return HAVE_EFADV_CREATE_COMP_CNTR && efa_env.use_hw_cntr;
}

static struct efa_device *faked_device;
static uint64_t saved_comp_max, saved_err_max;

void efa_test_xpu_fake_hw_cntr_limits(struct fid_domain *domain)
{
	struct efa_domain *efa_domain =
		container_of(domain, struct efa_domain, util_domain.domain_fid);
	const uint64_t max = UINT32_MAX;

	if (!faked_device) {
		faked_device = efa_domain->device;
		saved_comp_max = faked_device->comp_count_max_value;
		saved_err_max = faked_device->err_count_max_value;
	}
	efa_domain->device->comp_count_max_value = max;
	efa_domain->device->err_count_max_value = max;
	efa_domain->info->domain_attr->max_cntr_value = max;
	efa_domain->info->domain_attr->max_err_cntr_value = max;
}

void efa_test_xpu_restore_hw_cntr_limits(void)
{
	if (!faked_device)
		return;
	faked_device->comp_count_max_value = saved_comp_max;
	faked_device->err_count_max_value = saved_err_max;
	faked_device = NULL;
}

void efa_test_xpu_set_max_cntr_value(struct fid_domain *domain, uint64_t value)
{
	container_of(domain, struct efa_domain, util_domain.domain_fid)
		->info->domain_attr->max_cntr_value = value;
}

int efa_test_xpu_set_use_data_path_direct(int value)
{
	int prev = efa_env.use_data_path_direct;

	efa_env.use_data_path_direct = value;
	return prev;
}

int efa_test_xpu_set_ep_data_path_direct(struct fid_ep *ep, int value)
{
	struct efa_base_ep *base_ep =
		container_of(ep, struct efa_base_ep, util_ep.ep_fid);
	int prev;

	if (!base_ep->qp)
		return -1;

	prev = base_ep->qp->data_path_direct_enabled;
	base_ep->qp->data_path_direct_enabled = value;
	return prev;
}

uint32_t efa_test_xpu_ep_shifted_gen(struct fid_ep *ep, int rq)
{
#if HAVE_EFA_DATA_PATH_DIRECT
	struct efa_base_ep *base_ep =
		container_of(ep, struct efa_base_ep, util_ep.ep_fid);
	struct efa_data_path_direct_qp *dqp = &base_ep->qp->data_path_direct_qp;

	return rq ? dqp->rq.wq.shifted_gen : dqp->sq.wq.shifted_gen;
#else
	return 0;
#endif
}

int efa_test_xpu_fill_wq_attrs(void *sq_attr, void *rq_attr,
			       const struct efa_test_xpu_wq_geometry *sq,
			       const struct efa_test_xpu_wq_geometry *rq)
{
#if HAVE_EFADV_QUERY_QP_WQS
	struct efadv_wq_attr *attrs[2] = { (struct efadv_wq_attr *) sq_attr,
					   (struct efadv_wq_attr *) rq_attr };
	const struct efa_test_xpu_wq_geometry *geos[2] = { sq, rq };
	int i;

	for (i = 0; i < 2; i++) {
		memset(attrs[i], 0, sizeof(*attrs[i]));
		attrs[i]->num_entries = geos[i]->num_entries;
		attrs[i]->entry_size = geos[i]->entry_size;
		attrs[i]->max_batch = geos[i]->max_batch;
		attrs[i]->buffer = (uint8_t *) geos[i]->buffer;
		attrs[i]->doorbell = (uint32_t *) geos[i]->doorbell;
#if HAVE_EFADV_WQ_ATTR_CAPS
		if (geos[i]->req_id_64_bit)
			attrs[i]->caps |= EFADV_WQ_CAPS_64_BIT_REQ_ID;
#endif
	}

	return 0;
#else
	return -FI_EOPNOTSUPP;
#endif
}

int efa_test_xpu_cq_publishers(struct fid_cq *cq_fid)
{
	struct efa_cq *cq = container_of(cq_fid, struct efa_cq, util_cq.cq_fid);

	return cq->xpu.publishers;
}

const void *efa_test_xpu_qp_ctx(struct fid_ep *ep_fid, bool rq)
{
	struct efa_base_ep *base_ep =
		container_of(ep_fid, struct efa_base_ep, util_ep.ep_fid);

#if HAVE_EFA_DATA_PATH_DIRECT
	return rq ? base_ep->qp->data_path_direct_qp.rq_xpu_ctx :
		    base_ep->qp->data_path_direct_qp.sq_xpu_ctx;
#else
	(void) base_ep;
	(void) rq;
	return NULL;
#endif
}

/* The flush list of the CQ read the tests stand in for. */
static struct slist efa_test_xpu_flush;

void efa_test_xpu_ep_update_wq_credit(struct fid_ep *ep_fid, bool rq,
				      uint32_t slot)
{
	struct efa_base_ep *base_ep =
		container_of(ep_fid, struct efa_base_ep, util_ep.ep_fid);

	efa_xpu_ep_update_wq_credit(base_ep->xpu_state,
				    rq ? EFA_XPU_RQ : EFA_XPU_SQ, slot,
				    &efa_test_xpu_flush);
}

void efa_test_xpu_set_cur_cqe(struct fid_cq *cq_fid, uint16_t req_id)
{
#if HAVE_EFA_DATA_PATH_DIRECT
	static struct efa_io_cdesc_common cqe;
	struct efa_cq *cq = container_of(cq_fid, struct efa_cq, util_cq.cq_fid);

	cqe.req_id = req_id;
	cq->ibv_cq.data_path_direct.cur_cqe = &cqe;
#else
	(void) cq_fid;
	(void) req_id;
#endif
}

/* End a CQ read: publish the done cursors it advanced. */
void efa_test_xpu_cq_flush_done(struct fid_cq *cq_fid)
{
	(void) cq_fid;
	efa_cq_xpu_flush_done(&efa_test_xpu_flush);
}

int efa_test_xpu_install_cntr_state(struct fid_cntr *cntr_fid,
				    struct fid_xpu_ctx *ctx, void *value_dev,
				    void *err_dev)
{
	struct efa_cntr *cntr =
		container_of(cntr_fid, struct efa_cntr, util_cntr.cntr_fid);

	if (cntr->xpu_state)
		return -FI_EALREADY;

	cntr->xpu_state = efa_xpu_cntr_state_create(ctx);
	if (!cntr->xpu_state)
		return -FI_ENOMEM;

	cntr->xpu_state->cntr_value_dev = value_dev;
	cntr->xpu_state->cntr_err_dev = err_dev;
	return 0;
}
