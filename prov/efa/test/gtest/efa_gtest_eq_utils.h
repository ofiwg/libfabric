/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef EFA_GTEST_EQ_UTILS_H
#define EFA_GTEST_EQ_UTILS_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief An EFA device status code (efa_errno) whose efa_strerror text differs
 * from fi_strerror's OS-errno text, so a test can tell the two decoders apart.
 * Returns EFA_IO_COMP_STATUS_LOCAL_ERROR_INVALID_LKEY (5): efa_strerror decodes
 * it as the invalid-memory-registration message, while fi_strerror(5) is the
 * OS errno EIO ("Input/output error").
 */
int efa_test_eq_lkey_prov_errno(void);

/**
 * @brief efa_strerror(prov_errno) exposed with C linkage. efa_errno.h cannot be
 * included from C++, so the EFA decoder a test compares against is reached
 * through this bridge.
 */
const char *efa_test_eq_efa_strerror(int prov_errno);

#ifdef __cplusplus
}
#endif

#endif /* EFA_GTEST_EQ_UTILS_H */
