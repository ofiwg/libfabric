/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "efa_gtest_common_resource.h"
#include "efa_gtest_eq_utils.h"
#include <gtest/gtest.h>
#include <rdma/fi_eq.h>

using testing::TestWithParam;
using testing::Values;

/**
 * @brief fi_eq_strerror on an EFA EQ must decode device status codes with
 * efa_strerror, not the generic util decoder.
 *
 * EFA writes efa_errno device status codes to EQ error entries
 * (efa_base_ep_write_eq_error sets err and prov_errno). Before the fix EFA
 * opened the generic util EQ, whose ofi_eq_strerror runs prov_errno through
 * fi_strerror and so decodes the EFA code 5
 * (EFA_IO_COMP_STATUS_LOCAL_ERROR_INVALID_LKEY) as OS errno EIO
 * ("Input/output error"). efa_eq_open now installs an EFA EQ ops table that
 * decodes with efa_strerror, matching efa_cq_strerror. The test opens an EFA
 * EQ through the normal fabric path and checks fi_eq_strerror returns the EFA
 * text rather than the generic one, on both the direct and proto fabrics.
 */
class EfaEqStrerrorTest : public TestWithParam<const char *>
{
	protected:
	struct efa_resource resource = {};

	void SetUp() override
	{
		ASSERT_NO_FATAL_FAILURE(efa_test_resource_construct(
			&resource, efa_test_alloc_default_hints(
					   FI_EP_RDM, GetParam())));
	}

	void TearDown() override
	{
		efa_test_resource_destruct(&resource);
	}
};

TEST_P(EfaEqStrerrorTest, decodes_efa_errno_not_os_errno)
{
	int prov_errno = efa_test_eq_lkey_prov_errno(); /* 5 */
	const char *efa_text = efa_test_eq_efa_strerror(prov_errno);
	const char *generic_text = fi_strerror(prov_errno);

	/* Premise guard: if the two decoders agree for this code the test would
	 * pass vacuously, so fail loudly instead. */
	ASSERT_STRNE(efa_text, generic_text);

	const char *decoded =
		fi_eq_strerror(resource.eq, prov_errno, nullptr, nullptr, 0);
	ASSERT_NE(decoded, nullptr);
	EXPECT_STREQ(decoded, efa_text);
	EXPECT_STRNE(decoded, generic_text);
}

TEST_P(EfaEqStrerrorTest, returns_err_data_when_present)
{
	const char *err_data = "detailed EFA error text from err_data";
	const char *decoded = fi_eq_strerror(resource.eq,
					     efa_test_eq_lkey_prov_errno(),
					     err_data, nullptr, 0);
	EXPECT_STREQ(decoded, err_data);
}

INSTANTIATE_TEST_SUITE_P(
	Fabrics, EfaEqStrerrorTest,
	Values(EFA_FABRIC_NAME, EFA_DIRECT_FABRIC_NAME),
	[](const testing::TestParamInfo<const char *> &info) {
		return info.index ? "efaDirect" : "efa";
	});
