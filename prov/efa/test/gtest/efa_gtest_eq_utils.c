/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "efa.h"
#include "efa_errno.h"
#include "efa_gtest_eq_utils.h"

int efa_test_eq_lkey_prov_errno(void)
{
	return EFA_IO_COMP_STATUS_LOCAL_ERROR_INVALID_LKEY;
}

const char *efa_test_eq_efa_strerror(int prov_errno)
{
	return efa_strerror((enum efa_errno) prov_errno);
}
