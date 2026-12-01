/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "efa_gtest_cntr_utils.h"
#include "efa_gtest_common_resource.h"
#include <gtest/gtest.h>

using testing::TestWithParam;
using testing::Values;

class EfaCntrCqPollListTest : public TestWithParam<const char *>
{
	protected:
	struct efa_resource resource = {};
	struct fid_ep *ep2 = nullptr;
	struct fid_cntr *cntr = nullptr;

	void SetUp() override
	{
		struct fi_cntr_attr cntr_attr = {};

		ASSERT_NO_FATAL_FAILURE(efa_test_resource_construct_no_enable(
			&resource,
			efa_test_alloc_default_hints(FI_EP_RDM, GetParam())));

		ASSERT_EQ(fi_cntr_open(resource.domain, &cntr_attr, &cntr,
				       NULL),
			  0);

		ASSERT_EQ(fi_endpoint(resource.domain, resource.info, &ep2,
				      NULL),
			  0);
		ASSERT_EQ(fi_ep_bind(ep2, &resource.eq->fid, 0), 0);
		ASSERT_EQ(fi_ep_bind(ep2, &resource.av->fid, 0), 0);
		ASSERT_EQ(fi_ep_bind(ep2, &resource.cq->fid,
				     FI_SEND | FI_RECV),
			  0);
	}

	void TearDown() override
	{
		if (ep2)
			EXPECT_EQ(fi_close(&ep2->fid), 0);
		if (resource.ep) {
			EXPECT_EQ(fi_close(&resource.ep->fid), 0);
			resource.ep = nullptr;
		}
		if (cntr)
			EXPECT_EQ(fi_close(&cntr->fid), 0);
		efa_test_resource_destruct(&resource);
	}
};

TEST_P(EfaCntrCqPollListTest, shared_cq_removed_when_no_cntr_ep_uses_it)
{
	ASSERT_EQ(fi_ep_bind(resource.ep, &cntr->fid, FI_TRANSMIT), 0);
	ASSERT_EQ(fi_enable(resource.ep), 0);
	ASSERT_EQ(fi_enable(ep2), 0);
	ASSERT_EQ(efa_test_cntr_ibv_cq_poll_list_length(cntr), 1);

	ASSERT_EQ(fi_close(&resource.ep->fid), 0);
	resource.ep = nullptr;

	EXPECT_EQ(efa_test_cntr_ibv_cq_poll_list_length(cntr), 0);
}

TEST_P(EfaCntrCqPollListTest, shared_cq_kept_while_another_cntr_ep_uses_it)
{
	ASSERT_EQ(fi_ep_bind(resource.ep, &cntr->fid, FI_TRANSMIT), 0);
	ASSERT_EQ(fi_ep_bind(ep2, &cntr->fid, FI_TRANSMIT), 0);
	ASSERT_EQ(fi_enable(resource.ep), 0);
	ASSERT_EQ(fi_enable(ep2), 0);
	ASSERT_EQ(efa_test_cntr_ibv_cq_poll_list_length(cntr), 1);

	ASSERT_EQ(fi_close(&resource.ep->fid), 0);
	resource.ep = nullptr;
	EXPECT_EQ(efa_test_cntr_ibv_cq_poll_list_length(cntr), 1);

	ASSERT_EQ(fi_close(&ep2->fid), 0);
	ep2 = nullptr;
	EXPECT_EQ(efa_test_cntr_ibv_cq_poll_list_length(cntr), 0);
}

INSTANTIATE_TEST_SUITE_P(
	Fabrics, EfaCntrCqPollListTest,
	Values(EFA_FABRIC_NAME, EFA_DIRECT_FABRIC_NAME),
	[](const testing::TestParamInfo<const char *> &info) {
		return info.index ? "efaDirect" : "efa";
	});
