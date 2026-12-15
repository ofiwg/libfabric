/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright (c) 2013-2018 Intel Corporation, Inc.  All rights reserved. */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "ofi_util.h"
#include "efa.h"
#include "efa_cntr.h"
#include "efa_cq.h"
#include "efa_domain.h"
#include "proto/efa_proto_cntr.h"
#include "proto/efa_proto_cq.h"
#include "proto/efa_proto_ep.h"

/**
 * @brief Check whether any shm endpoint is bound to the shm peer counter
 *
 * The shm peer cntr is opened with the efa cntr and stays open after endpoints
 * disable shm, so polling it is only useful while a shm endpoint is bound.
 *
 * @param[in]	cntr	efa proto counter
 * @return	true if shm progress is needed, false otherwise
 */
static inline bool efa_proto_cntr_shm_active(struct efa_proto_cntr *cntr)
{
	return cntr->shm_cntr &&
	       ofi_atomic_load_explicit32(
		       &container_of(cntr->shm_cntr, struct util_cntr, cntr_fid)
				->ref,
		       memory_order_relaxed);
}

static uint64_t efa_proto_cntr_read(struct fid_cntr *cntr_fid)
{
	struct efa_proto_cntr *efa_proto_cntr;
	uint64_t ret;

	efa_proto_cntr = container_of(cntr_fid, struct efa_proto_cntr, efa_cntr.util_cntr.cntr_fid);

	/* Flush SHM completions into the peer counter before reading */
	if (efa_proto_cntr_shm_active(efa_proto_cntr))
		fi_cntr_read(efa_proto_cntr->shm_cntr);

	ret = ofi_cntr_read(cntr_fid);

	return ret;
}

static uint64_t efa_proto_cntr_readerr(struct fid_cntr *cntr_fid)
{
	struct efa_proto_cntr *efa_proto_cntr;
	uint64_t ret;

	efa_proto_cntr = container_of(cntr_fid, struct efa_proto_cntr, efa_cntr.util_cntr.cntr_fid);

	if (efa_proto_cntr_shm_active(efa_proto_cntr))
		fi_cntr_read(efa_proto_cntr->shm_cntr);

	ret = ofi_cntr_readerr(cntr_fid);

	return ret;
}

static struct fi_ops_cntr efa_proto_cntr_ops = {
	.size = sizeof(struct fi_ops_cntr),
	.read = efa_proto_cntr_read,
	.readerr = efa_proto_cntr_readerr,
	.add = ofi_cntr_add,
	.adderr = ofi_cntr_adderr,
	.set = ofi_cntr_set,
	.seterr = ofi_cntr_seterr,
	.wait = efa_cntr_wait
};

static int efa_proto_cntr_close(struct fid *fid)
{
	struct efa_proto_cntr *cntr;
	int ret, retv;

	retv = 0;
	cntr = container_of(fid, struct efa_proto_cntr, efa_cntr.util_cntr.cntr_fid.fid);

	if (cntr->shm_cntr) {
		ret = fi_close(&cntr->shm_cntr->fid);
		if (ret) {
			EFA_WARN(FI_LOG_CNTR, "Unable to close shm cntr: %s\n", fi_strerror(-ret));
			retv = ret;
		}
	}

	efa_cntr_destruct(&cntr->efa_cntr);
	ofi_freealign(cntr);
	return retv;
}

static struct fi_ops efa_proto_cntr_fi_ops = {
	.size = sizeof(efa_proto_cntr_fi_ops),
	.close = efa_proto_cntr_close,
	.bind = fi_no_bind,
	.control = fi_no_control,
	.ops_open = fi_no_ops_open,
};

static void efa_proto_cntr_progress(struct util_cntr *cntr)
{
	struct dlist_entry *item;
	struct efa_proto_cntr *efa_proto_cntr;
	struct efa_proto_ep *efa_proto_ep;
	struct fid_list_entry *fid_entry;

	EFA_GENLOCK_LOCK(&cntr->ep_list_lock, efa_ibv_cq_poll_list_lock_sym);
	efa_proto_cntr = container_of(cntr, struct efa_proto_cntr, efa_cntr.util_cntr);

	/**
	 * TODO: It's better to just post the initial batch of internal rx pkts during ep enable
	 * so we don't have to iterate cntr->ep_list here.
	 * However, it is observed that doing that will hurt performance if application opens
	 * some idle endpoints and never poll completions for them. Move these initial posts to
	 * the first polling before having a long term fix.
	 */
	if (efa_proto_cntr->need_to_scan_ep_list) {
		dlist_foreach(&cntr->ep_list, item) {
			fid_entry = container_of(item, struct fid_list_entry, entry);
			efa_proto_ep = container_of(fid_entry->fid, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
			EFA_GENLOCK_LOCK(&efa_proto_ep->srx_lock, efa_srx_lock_sym);
			if (efa_proto_ep->base_ep.efa_qp_enabled)
				efa_proto_ep_post_internal_rx_pkts(efa_proto_ep);
			EFA_GENLOCK_UNLOCK(&efa_proto_ep->srx_lock, efa_srx_lock_sym);
		}
		efa_proto_cntr->need_to_scan_ep_list = false;
	}

	efa_cntr_progress_ibv_cq_poll_list(&efa_proto_cntr->efa_cntr);
	EFA_GENLOCK_UNLOCK(&cntr->ep_list_lock, efa_ibv_cq_poll_list_lock_sym);
}

int efa_proto_cntr_open(struct fid_domain *domain, struct fi_cntr_attr *attr,
		      struct fid_cntr **cntr_fid, void *context)
{
	int ret;
	struct efa_proto_cntr *cntr;
	struct efa_proto_domain *proto_domain;
	struct fi_cntr_attr shm_cntr_attr = {0};
	struct fi_peer_cntr_context peer_cntr_context = {0};

	if (ofi_memalign((void **) &cntr, EFA_MEM_ALIGNMENT, sizeof(*cntr)))
		return -FI_ENOMEM;
	memset(cntr, 0, sizeof(*cntr));

	cntr->need_to_scan_ep_list = false;
	proto_domain = (struct efa_proto_domain *) container_of(domain, struct efa_domain,
							    util_domain.domain_fid);

	ret = efa_cntr_construct(&cntr->efa_cntr, domain, attr,
				 efa_proto_cntr_progress, context);
	if (ret) {
		goto free;
	}

	cntr->efa_cntr.util_cntr.cntr_fid.ops = &efa_proto_cntr_ops;
	cntr->efa_cntr.util_cntr.cntr_fid.fid.ops = &efa_proto_cntr_fi_ops;

	/* open shm cntr as peer cntr */
	if (proto_domain->shm_domain) {
		memcpy(&shm_cntr_attr, attr, sizeof(*attr));
		shm_cntr_attr.flags |= FI_PEER;
		peer_cntr_context.size = sizeof(peer_cntr_context);
		peer_cntr_context.cntr = cntr->efa_cntr.util_cntr.peer_cntr;
		ret = fi_cntr_open(proto_domain->shm_domain, &shm_cntr_attr,
				   &cntr->shm_cntr, &peer_cntr_context);
		if (ret) {
			EFA_WARN(FI_LOG_CNTR, "Unable to open shm cntr, err: %s\n", fi_strerror(-ret));
			efa_cntr_destruct(&cntr->efa_cntr);
			goto free;
		}
	}

	*cntr_fid = &cntr->efa_cntr.util_cntr.cntr_fid;
	return FI_SUCCESS;

free:
	ofi_freealign(cntr);
	return ret;
}

/**
 * @brief Insert tx/rx cq into the cntr ibv_cq_poll_list for efa-proto EP
 *
 * Reuses efa_base_ep_insert_cntr_ibv_cq_poll_list for the common logic,
 * then sets need_to_scan_ep_list on each bound efa_proto_cntr.
 *
 * @param ep efa_base_ep
 * @return int 0 on success, negative integer on failure
 */
int efa_proto_ep_insert_cntr_ibv_cq_poll_list(struct efa_base_ep *ep)
{
	int i, ret;
	struct efa_proto_cntr *efa_proto_cntr;
	struct util_cntr *util_cntr;

	ret = efa_base_ep_insert_cntr_ibv_cq_poll_list(ep);
	if (ret)
		return ret;

	for (i = 0; i < CNTR_CNT; i++) {
		util_cntr = ep->util_ep.cntrs[i];
		if (util_cntr) {
			efa_proto_cntr = container_of(util_cntr, struct efa_proto_cntr, efa_cntr.util_cntr);
			ofi_genlock_lock(&efa_proto_cntr->efa_cntr.util_cntr.ep_list_lock);
			efa_proto_cntr->need_to_scan_ep_list = true;
			ofi_genlock_unlock(&efa_proto_cntr->efa_cntr.util_cntr.ep_list_lock);
		}
	}

	return FI_SUCCESS;
}

/**
 * @brief Remove tx/rx cq from the cntr ibv_cq_poll_list for efa-proto EP
 *
 * @param ep efa_base_ep
 */
void efa_proto_ep_remove_cntr_ibv_cq_poll_list(struct efa_base_ep *ep)
{
	efa_base_ep_remove_cntr_ibv_cq_poll_list(ep);
}
