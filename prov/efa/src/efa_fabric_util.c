/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include <ofi_util.h>

#include "config.h"
#include "efa.h"
#include "efa_fabric_util.h"

/*
 * EFA has no EQ implementation of its own and opens the generic util EQ. The
 * util decoder (ofi_eq_strerror) treats prov_errno as an OS errno, but EFA
 * writes device status codes (efa_errno) to EQ error entries, so it produces
 * the wrong text. Decode EQ prov_errno with efa_strerror instead, matching
 * efa_cq_strerror. err_data is preferred when present (EFA does not currently
 * attach it to EQ errors, but future code and other callers may).
 */
static const char *efa_eq_strerror(struct fid_eq *eq_fid, int prov_errno,
				   const void *err_data, char *buf, size_t len)
{
	return err_data
		? (const char *) err_data
		: efa_strerror(prov_errno);
}

static struct fi_ops_eq efa_eq_ops = {
	.size = sizeof(struct fi_ops_eq),
	.read = ofi_eq_read,
	.readerr = ofi_eq_readerr,
	.sread = ofi_eq_sread,
	.write = ofi_eq_write,
	.strerror = efa_eq_strerror,
};

int efa_eq_open(struct fid_fabric *fabric_fid, struct fi_eq_attr *attr,
		struct fid_eq **eq_fid, void *context)
{
	int ret;

	ret = ofi_eq_create(fabric_fid, attr, eq_fid, context);
	if (ret)
		return ret;

	/* Override only strerror; the util EQ owns the rest of the ops. */
	(*eq_fid)->ops = &efa_eq_ops;
	return 0;
}

int efa_fabric_destruct_base(struct efa_fabric *efa_fabric)
{
	int ret;

	ret = ofi_fabric_close(&efa_fabric->util_fabric);
	if (ret)
		EFA_WARN(FI_LOG_FABRIC,
			 "Unable to close fabric: %s\n",
			 fi_strerror(-ret));
	return ret;
}

int efa_non_cq_trywait(struct fid *fid)
{
	struct util_wait *wait;

	switch (fid->fclass) {
	case FI_CLASS_EQ:
		wait = container_of(fid, struct util_eq, eq_fid.fid)->wait;
		break;
	case FI_CLASS_CNTR:
		wait = container_of(fid, struct util_cntr, cntr_fid.fid)->wait;
		break;
	case FI_CLASS_WAIT:
		wait = container_of(fid, struct util_wait, wait_fid.fid);
		break;
	default:
		return -FI_EINVAL;
	}

	return wait->wait_try(wait);
}

bool efa_feature_in(const char * const *list, size_t n, const char *feature)
{
	size_t i;

	if (!feature)
		return false;

	for (i = 0; i < n; i++)
		if (list[i] && strcmp(list[i], feature) == 0)
			return true;

	return false;
}

/*
 * Walk efa_util_prov.info, calling ofi_fabric_init for each entry until
 * something other than -FI_ENODATA is returned. The first matching info
 * configures @p efa_fabric->util_fabric. Shared by efa_fabric_open_base
 * and efa_proto_fabric_open.
 */
int efa_fabric_init_base(struct efa_fabric *efa_fabric,
			 struct fi_fabric_attr *attr,
			 void *context)
{
	const struct fi_info *info;
	int ret = -FI_ENODATA;

	for (info = efa_util_prov.info; info; info = info->next) {
		ret = ofi_fabric_init(&efa_prov, info->fabric_attr, attr,
				      &efa_fabric->util_fabric, context);
		if (ret != -FI_ENODATA)
			break;
	}

	return ret;
}
