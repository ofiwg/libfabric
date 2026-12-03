/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright (c) 2013-2015 Intel Corporation, Inc.  All rights reserved. */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include <assert.h>
#include <ofi_util.h>

#include "config.h"
#include "efa.h"
#include "efa_xpu.h"
#include "efa_av.h"
#include "efa_proto_av.h"
#include "efa_domain_util.h"
#include "efa_proto_cntr.h"
#include "efa_proto_cq.h"
#include "efa_proto_atomic_fiops.h"
#include "efa_proto_domain.h"
#include "efa_proto_fabric.h"
#include "efa_proto_mr.h"

static int efa_proto_domain_close(fid_t fid);

static int efa_proto_domain_ops_open(struct fid *fid, const char *ops_name,
				uint64_t flags, void **ops, void *context);

static struct fi_ops efa_ops_domain_fid_rdm = {
	.size = sizeof(struct fi_ops),
	.close = efa_proto_domain_close,
	.bind = fi_no_bind,
	.control = fi_no_control,
	.ops_open = efa_proto_domain_ops_open,
};

static struct fi_ops_domain efa_domain_ops_rdm = {
	.size = sizeof(struct fi_ops_domain),
	.av_open = efa_proto_av_open,
	.cq_open = efa_proto_cq_open,
	.endpoint = efa_proto_ep_open,
	.scalable_ep = fi_no_scalable_ep,
	.cntr_open = efa_proto_cntr_open,
	.poll_open = fi_poll_create,
	.stx_ctx = fi_no_stx_context,
	.srx_ctx = fi_no_srx_context,
	.query_atomic = efa_proto_atomic_query,
	.query_collective = fi_no_query_collective,
	.xpu_ctx = efa_xpu_ctx_open,
};

static int efa_proto_domain_init(struct efa_proto_domain *proto_domain, struct fi_info *info)
{
	struct efa_domain *efa_domain = &proto_domain->efa_domain;
	struct efa_proto_fabric *rdm_fabric = (struct efa_proto_fabric *) efa_domain->fabric;
	struct fi_info *shm_info = NULL;
	int err;

	assert(EFA_INFO_TYPE_IS_RDM(info));

	/*
	 * Open the MR cache if application did not set FI_MR_LOCAL
	 * and the cache is enabled
	 *
	 * Explicit memory registrations from external application
	 * should never go in the MR cache
	 */
	proto_domain->cache = NULL;
	if (!efa_domain->mr_local && efa_mr_cache_enable) {
		err = efa_proto_mr_cache_open(&proto_domain->cache,
						    efa_domain);
		if (err)
			return err;
	}
	efa_domain->util_domain.domain_fid.mr = &efa_proto_domain_mr_ops;

	efa_shm_info_create(info, &shm_info);
	if (shm_info && !rdm_fabric->shm_fabric) {
		err = fi_fabric(shm_info->fabric_attr,
				&rdm_fabric->shm_fabric,
				efa_domain->fabric->util_fabric.fabric_fid.fid.context);
		if (err) {
			EFA_WARN(FI_LOG_DOMAIN, 
				 "Failed to create shm_fabric: %s\n",
				 fi_strerror(-err));
			return err;
		}
	}

	if (rdm_fabric->shm_fabric) {
		err = fi_domain(rdm_fabric->shm_fabric, shm_info,
				&proto_domain->shm_domain, NULL);
		if (err)
			return err;
	}

	proto_domain->mtu_size = efa_domain->device->ibv_port_attr.max_msg_sz;
	proto_domain->addrlen = (info->src_addr) ? info->src_addrlen : info->dest_addrlen;
	proto_domain->rdm_cq_size = MAX(info->rx_attr->size + info->tx_attr->size,
				  efa_env.cq_size);
	ofi_atomic_initialize64(&proto_domain->num_read_msg_in_flight, 0);

	dlist_init(&proto_domain->ah_lru_list);

	if (shm_info)
		fi_freeinfo(shm_info);

	return 0;
}

/* @brief Allocate an efa-proto domain.
 *
 * This function creates a domain and uses the info struct to configure
 * the domain based on what capabilities are set. Allocates the extended
 * struct efa_proto_domain (MR cache, SHM, peer tracking, op-entry lists).
 * The "efa" fabric also serves DGRAM, which uses the base struct;
 * DGRAM requests are forwarded to efa_domain_open. Fork support is
 * checked here and the MR cache is also set up here.
 *
 * @param fabric_fid fabric that the domain should be tied to
 * @param info info struct that was validated and returned by fi_getinfo
 * @param domain_fid pointer where newly domain fid should be stored
 * @param context void pointer stored with the domain fid
 * @return 0 on success, fi_errno on error
 */
int efa_proto_domain_open(struct fid_fabric *fabric_fid, struct fi_info *info,
			struct fid_domain **domain_fid, void *context)
{
	struct efa_proto_domain *proto_domain;
	struct efa_domain *efa_domain;
	int ret = 0, err;

	/* DGRAM is also served by the "efa" fabric but uses the base
	 * struct and base ops. Forward to the base path.
	 */
	if (EFA_INFO_TYPE_IS_DGRAM(info))
		return efa_domain_open(fabric_fid, info, domain_fid, context);

	if (!info->domain_attr) {
		EFA_WARN(FI_LOG_DOMAIN,
			 "efa_proto_domain_open called without domain_attr\n");
		*domain_fid = NULL;
		return -FI_EINVAL;
	}

	if (ofi_memalign((void **) &proto_domain, EFA_MEM_ALIGNMENT,
			 sizeof(struct efa_proto_domain))) {
		*domain_fid = NULL;
		return -FI_ENOMEM;
	}
	memset(proto_domain, 0, sizeof(struct efa_proto_domain));
	efa_domain = &proto_domain->efa_domain;

	if (!EFA_INFO_TYPE_IS_RDM(info)) {
		EFA_WARN(FI_LOG_DOMAIN,
			 "efa_proto_domain_open called with non-rdm info\n");
		ofi_freealign(proto_domain);
		*domain_fid = NULL;
		return -FI_EINVAL;
	}
	efa_domain->info_type = EFA_INFO_RDM;

	err = efa_domain_init_base(efa_domain, fabric_fid, info, context);
	if (err) {
		ret = err;
		goto err_free;
	}

	err = efa_mr_pool_create(efa_domain, sizeof(struct efa_proto_mr));
	if (err) {
		ret = err;
		goto err_free;
	}

	*domain_fid = &efa_domain->util_domain.domain_fid;

	efa_domain->util_domain.domain_fid.fid.ops = &efa_ops_domain_fid_rdm;

	err = efa_proto_domain_init(proto_domain, info);
	if (err) {
		EFA_WARN(FI_LOG_DOMAIN,
			 "efa_proto_domain_init failed. err: %d\n",
			 -err);
		ret = err;
		goto err_free;
	}
	efa_domain->util_domain.domain_fid.ops = &efa_domain_ops_rdm;

	err = efa_domain_finalize_base(efa_domain);
	if (err) {
		ret = err;
		goto err_free;
	}

	return 0;

err_free:
	assert(efa_domain);
	/* TODO: efa_proto_domain_close called here on a partially-constructed domain
	 * is unsafe when ofi_domain_init or ofi_genlock_init failed since
	 * efa_proto_domain_close takes the possibly uninitialized lock. The proper
	 * fix will involve fixing ofi_domain_init() to clean up properly
	 * on failure path
	 */
	err = efa_proto_domain_close(&efa_domain->util_domain.domain_fid.fid);
	if (err) {
		EFA_WARN(FI_LOG_DOMAIN, "When handling error (%d), domain resource was being released. "
			 "During the release process, an additional error (%d) was encountered\n",
			 -ret, -err);
	}

	*domain_fid = NULL;
	return ret;
}

static int efa_proto_domain_close(fid_t fid)
{
	struct efa_domain *efa_domain;
	struct efa_proto_domain *proto_domain;
	int ret;

	efa_domain = container_of(fid, struct efa_domain,
				  util_domain.domain_fid.fid);
	proto_domain = (struct efa_proto_domain *) efa_domain;

	// MR cache holds a util_domain.ref, but not user's responsibility to free
	int internal_refs = efa_is_cache_available(proto_domain) ? 1 : 0;

	if (ofi_atomic_get32(&efa_domain->util_domain.ref) > internal_refs) {
		EFA_WARN(FI_LOG_DOMAIN,
			 "Cannot close domain: resources (endpoints, CQs, AVs, "
			 "counters, or MRs) are still open. All domain "
			 "resources must be closed before the domain.\n");
		return -FI_EBUSY;
	}

	if (proto_domain->cache) {
		ofi_mr_cache_cleanup(proto_domain->cache);
		free(proto_domain->cache);
		proto_domain->cache = NULL;
	}

	if (proto_domain->shm_domain) {
		ret = fi_close(&proto_domain->shm_domain->fid);
		if (ret)
			EFA_WARN(FI_LOG_DOMAIN, "Failed to close shm_domain: %d\n", ret);
		proto_domain->shm_domain = NULL;
	}

	efa_domain_destruct(efa_domain);

	ofi_freealign(proto_domain);
	return 0;
}

static int
efa_proto_domain_ops_open(struct fid *fid, const char *ops_name, uint64_t flags,
			void **ops, void *context)
{
	int ret = FI_SUCCESS;

	if (strcmp(ops_name, FI_EFA_DOMAIN_OPS) == 0) {
		*ops = &efa_ops_domain;
		return ret;
	}
	if (strcmp(ops_name, FI_EFA_GDA_OPS) == 0) {
		EFA_WARN(FI_LOG_DOMAIN, "Only efa direct supports FI_EFA_GDA_OPS\n");
		return -FI_EOPNOTSUPP;
	}
	if (strcmp(ops_name, FI_EFA_MODIFY_EP_OPS) == 0) {
		/*
		 * On efa-proto the QKEY doubles as the connection ID that is
		 * embedded in every packet header and cached by peers, so it
		 * cannot be modified after the endpoint is enabled.
		 */
		EFA_WARN(FI_LOG_DOMAIN, "Only efa direct supports FI_EFA_MODIFY_EP_OPS\n");
		return -FI_EOPNOTSUPP;
	}

	EFA_WARN(FI_LOG_DOMAIN, "Unknown ops name: %s\n", ops_name);
	ret = -FI_EINVAL;

	return ret;
}
