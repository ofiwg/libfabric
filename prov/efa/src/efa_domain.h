/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef EFA_DOMAIN_H
#define EFA_DOMAIN_H

#include <infiniband/verbs.h>
#include <infiniband/efadv.h>
#include "fi_ext_efa.h"
#include "efa_device.h"
#include "efa_hmem.h"
#include "efa_env.h"
#include "ofi_hmem.h"
#include "ofi_util.h"
#include "ofi_lock.h"
#include "ofi_atom.h"

enum efa_domain_info_type {
	EFA_INFO_RDM,
	EFA_INFO_DIRECT,
	EFA_INFO_DGRAM,
};

struct efa_domain {
	/* fast path fields */
	/* cache line 1 start */
	/* cache lines 2-4 start inside the following struct */
	struct util_domain	util_domain;
	/* cache line 4 (continued) */
	/* Bounce buffer for 0-byte inject operations (efa-direct only) */
	void			*zero_byte_bounce_buf;
	struct efa_mr		*zero_byte_bounce_buf_mr;
	struct efa_device	*device;
	/* slow path fields */
	/* cache line 5 start */
	struct fi_info		*info;
	struct efa_fabric	*fabric;
	struct ibv_pd		*ibv_pd;
	struct efa_ah		*ah_map OFI_TSA_GUARDED_BY(efa_util_domain_lock_sym);
	/* Total count of ibv memory registrations */
	ofi_atomic64_t		ibv_mr_reg_ct;
	/* Total size of memory registrations (in bytes) */
	ofi_atomic64_t		ibv_mr_reg_sz;
	/*
	 * Pool backing MR structs. The pool entries (efa_mr/efa_proto_mr) are
	 * determined by info_type at creation time. Slots are recycled on MR
	 * close and stale desc pointers from in-flight ops remain dereferenceable.
	 * For efa_proto the embedded gen counter detects slot reuse.
	 */
	struct ofi_bufpool	*mr_pool;
	/* cache line 6 starts inside the following field */
	struct dlist_entry	list_entry; /* linked to g_efa_domain_list */
	/* list of enabled efa_base_ep in this domain */
	struct dlist_entry	base_ep_list;
	/* info_type is used to distinguish between the rdm, dgram and
	 * efa-direct paths */
	enum efa_domain_info_type info_type;
	/* XPU contexts open on the domain (efa-direct only) */
	ofi_atomic32_t		xpu_ctx_cnt;
	bool			mr_local;
	/* host id read from efa_env.host_id_file at domain open, 0 if unavailable */
	uint64_t		host_id;
};

#if HAVE_EFADV_COMP_ACTION
/*
 * Provider object backing a public completion-action handle. The public struct
 * is the first member so it is recovered with container_of; the efadv handle
 * owns the kernel resource. The application owns the lifetime of the object
 * (create/close), so no provider-side bookkeeping is needed.
 */
struct efa_comp_action {
	struct fid_efa_comp_action comp_action;
	struct efadv_mem_comp_action *efadv_action;
};
#endif

#if HAVE_EFADV_CREATE_COMP_CNTR
int efa_domain_hw_cntr_open_ext(struct fid_domain *domain,
				struct fi_cntr_attr *attr,
				struct fid_cntr **cntr_fid, void *context,
				const struct fi_efa_comp_cntr_init_attr *fi_efa_attr);
#endif

extern struct dlist_entry g_efa_domain_list;
extern ofi_mutex_t g_efa_domain_list_lock;
extern struct fi_efa_ops_domain efa_ops_domain;

/**
 * @brief domain name suffix according to endpoint type
 *
 * @param	ep_type[in]		end point type
 * @return	a string to be append to domain name
 */
static inline
const char *efa_domain_name_suffix(enum fi_ep_type ep_type)
{
	assert(ep_type == FI_EP_RDM || ep_type == FI_EP_DGRAM);
	return (ep_type == FI_EP_RDM) ? "-rdm" : "-dgrm";
}

/**
 * @brief get prov_info according to endpoint type
 *
 * @param	efa_domain[in]		EFA domain
 * @param	ep_type[in]		end point type
 * @return	pointer to prov_info
 */
static inline
struct fi_info *efa_domain_get_prov_info(struct efa_domain *efa_domain, enum fi_ep_type ep_type)
{
	assert(ep_type == FI_EP_RDM || ep_type == FI_EP_DGRAM);
	return (ep_type == FI_EP_RDM) ? efa_domain->device->rdm_info : efa_domain->device->dgram_info;
}

/**
 * @brief select the lock type for a domain based on its threading model
 *
 * When the domain is not FI_THREAD_SAFE, applications must serialize access 
 * to all objects that are associated by a common completion mechanism so a 
 * no-op lock is sufficient. Otherwise a real mutex is required.
 *
 * @param	domain[in]		EFA domain
 * @return	OFI_LOCK_NOOP if the domain does not require FI_THREAD_SAFE
 *		locking, OFI_LOCK_MUTEX otherwise
 */
static inline
enum ofi_lock_type efa_domain_data_progress_lock_type(struct efa_domain *domain)
{
	return domain->util_domain.threading != FI_THREAD_SAFE ?
	       OFI_LOCK_NOOP : OFI_LOCK_MUTEX;
}

static inline
bool efa_domain_support_rnr_retry_modify(struct efa_domain *domain)
{
#if HAVE_CAPS_RNR_RETRY
	return domain->device->device_caps & EFADV_DEVICE_ATTR_CAPS_RNR_RETRY;
#else
	return false;
#endif
}

int efa_domain_open(struct fid_fabric *fabric_fid, struct fi_info *info,
		    struct fid_domain **domain_fid, void *context);

int efa_domain_init_device_and_pd(struct efa_domain *efa_domain,
				  const char *domain_name,
				  enum fi_ep_type ep_type);

#endif
