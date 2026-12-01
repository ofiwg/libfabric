/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "efa.h"
#include "efa_cntr.h"
#include "efa_gtest_cntr_utils.h"

int efa_test_cntr_ibv_cq_poll_list_length(struct fid_cntr *cntr)
{
	struct efa_cntr *efa_cntr;
	struct dlist_entry *item;
	int len = 0;

	efa_cntr = container_of(cntr, struct efa_cntr, util_cntr.cntr_fid);

	EFA_GENLOCK_LOCK(&efa_cntr->util_cntr.ep_list_lock,
			 efa_ibv_cq_poll_list_lock_sym);
	dlist_foreach(&efa_cntr->ibv_cq_poll_list, item)
		len++;
	EFA_GENLOCK_UNLOCK(&efa_cntr->util_cntr.ep_list_lock,
			   efa_ibv_cq_poll_list_lock_sym);

	return len;
}
