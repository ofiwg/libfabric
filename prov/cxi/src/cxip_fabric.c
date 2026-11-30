/*
 * SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only
 *
 * Copyright (c) 2014 Intel Corporation, Inc. All rights reserved.
 * Copyright (c) 2016 Cisco Systems, Inc. All rights reserved.
 * Copyright (c) 2017 DataDirect Networks, Inc. All rights reserved.
 * Copyright (c) 2018,2020 Hewlett Packard Enterprise Development LP
 */

#include "config.h"

#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <limits.h>

#include "ofi_prov.h"
#include "ofi_osd.h"

#include "cxip.h"

#define CXIP_DBG(...) _CXIP_DBG(FI_LOG_FABRIC, __VA_ARGS__)
#define CXIP_WARN(...) _CXIP_WARN(FI_LOG_FABRIC, __VA_ARGS__)
int cxip_cq_def_sz = CXIP_CQ_DEF_SZ;
int cxip_eq_def_sz = CXIP_EQ_DEF_SZ;

static int read_default_params;

static int cxip_trywait(struct fid_fabric *fabric, struct fid **fids,
			int count)
{
	struct cxip_cq *cq;
	int ret;
	int i;

	for (i = 0; i < count; i++) {
		switch (fids[i]->fclass) {
		case FI_CLASS_CQ:
			cq = container_of(fids[i], struct cxip_cq,
					  util_cq.cq_fid.fid);
			ret = cxip_cq_trywait(cq);
			if (ret)
				return ret;
			break;
		case FI_CLASS_EQ:
		case FI_CLASS_CNTR:
		case FI_CLASS_WAIT:
			return -FI_ENOSYS;
		default:
			return -FI_EINVAL;
		}
	}

	return FI_SUCCESS;
}

static struct fi_ops_fabric cxip_fab_ops = {
	.size = sizeof(struct fi_ops_fabric),
	.domain = cxip_domain,
	.passive_ep = fi_no_passive_ep,
	.eq_open = cxip_eq_open,
	.wait_open = fi_no_wait_open,
	.trywait = cxip_trywait,
};

/*
 * cxip_fabric_put() - Decrement fabric refcount and free if zero.
 * Called when: provider is done with fabric (fabric close success).
 * Also called when: last EQ on this fabric is closed.
 */
void cxip_fabric_put(struct cxip_fabric *fab)
{
	int ret;

	if (ofi_atomic_dec32(&fab->ref))
		return;

	ret = ofi_fabric_close(&fab->util_fabric);
	if (ret) {
		CXIP_WARN("Fabric still referenced, not released: %d:%s\n",
			  ret, fi_strerror(-ret));
		return;
	}
	free(fab);
}

/*
 * cxip_fabric_close() - Close fabric and remove from cache.
 *
 * Returns FI_EBUSY if any domains are open or if non-EQ references exist.
 * When only EQs remain open, removes fabric from the cache (so fi_getinfo()
 * won't return it) and returns success. Each EQ holds a provider reference
 * (fab->ref) which is decremented when the EQ closes. The fabric is freed
 * when the last EQ closes.
 */
static int cxip_fabric_close(fid_t fid)
{
	struct cxip_fabric *fab;
	bool busy;

	fab = container_of(fid, struct cxip_fabric, util_fabric.fabric_fid);

	/* Open domains and open EQs each hold a reference on the util fabric.
	 * The fabric cannot be closed while a domain is open or while the
	 * util fabric has a reference that is not an EQ's.
	 */
	ofi_mutex_lock(&fab->util_fabric.lock);
	busy = !dlist_empty(&fab->util_fabric.domain_list) ||
	       ofi_atomic_get32(&fab->util_fabric.ref) != fab->eq_cnt;
	ofi_mutex_unlock(&fab->util_fabric.lock);
	if (busy) {
		CXIP_DBG("FABRIC busy, returning FI_EBUSY\n");
		return -FI_EBUSY;
	}

	/* Only EQs reference the fabric now. This provider has always
	 * accepted a fabric close while an EQ is open, and applications
	 * depend on it. Notably, MPI_Finalize in MPICH with hardware
	 * collectives enabled does not close the EQ before closing the
	 * fabric, so the close succeeds and the EQs keep the fabric
	 * allocated until the last of them is closed. The fabric leaves the
	 * list that fi_getinfo() searches for open fabrics now;
	 * re-initializing the entry makes the removal repeated by
	 * ofi_fabric_close() a no-op.
	 */
	ofi_fabric_remove(&fab->util_fabric);
	dlist_init(&fab->util_fabric.list_entry);
	cxip_fabric_put(fab);

	return FI_SUCCESS;
}

static struct fi_ops cxip_fab_fi_ops = {
	.size = sizeof(struct fi_ops),
	.close = cxip_fabric_close,
	.bind = fi_no_bind,
	.control = fi_no_control,
	.ops_open = fi_no_ops_open,
};

static void cxip_read_default_params(void)
{
	if (!read_default_params)
		read_default_params = 1;
}

int cxip_fabric(struct fi_fabric_attr *attr, struct fid_fabric **fabric,
		void *context)
{
	struct cxip_fabric *fab;
	int ret;

	fab = calloc(1, sizeof(*fab));
	if (!fab)
		return -FI_ENOMEM;

	ret = ofi_fabric_init(&cxip_prov, &cxip_fabric_attr, attr,
			      &fab->util_fabric, context);
	if (ret != FI_SUCCESS)
		goto free_fab;

	cxip_read_default_params();

	ofi_atomic_initialize32(&fab->ref, 1);

	fab->util_fabric.fabric_fid.fid.ops = &cxip_fab_fi_ops;
	fab->util_fabric.fabric_fid.ops = &cxip_fab_ops;

	*fabric = &fab->util_fabric.fabric_fid;

	return 0;

free_fab:
	free(fab);
	return ret;
}
