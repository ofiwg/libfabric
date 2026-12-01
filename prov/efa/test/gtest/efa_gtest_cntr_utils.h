/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

/* C-linkage bridge for the counter tests.
 * See efa_gtest_common_helpers.h for why this exists. */

#ifndef EFA_GTEST_CNTR_UTILS_H
#define EFA_GTEST_CNTR_UTILS_H

#include <rdma/fabric.h>
#include <rdma/fi_domain.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Number of entries in an efa counter's ibv_cq_poll_list.
 * Works for both efa-direct and efa-rdm counters.
 */
int efa_test_cntr_ibv_cq_poll_list_length(struct fid_cntr *cntr);

#ifdef __cplusplus
}
#endif

#endif /* EFA_GTEST_CNTR_UTILS_H */
