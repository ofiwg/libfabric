/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "efa_gtest_common_helpers.h"
#include "efa_gtest_common_mocks.h"
#include "efa_gtest_common_resource.h"
#include "efa_gtest_proto_pke_utils.h"
#include <gtest/gtest.h>
#include <rdma/fi_errno.h>
#include <string>

using testing::Return;
using testing::StrictMock;
using testing::Invoke;
using testing::TestWithParam;
using testing::Values;

static const uint64_t kOrderAtomic = FI_ORDER_ATOMIC_RAR | FI_ORDER_ATOMIC_RAW |
				     FI_ORDER_ATOMIC_WAR | FI_ORDER_ATOMIC_WAW;
static const uint64_t kOrderAll = FI_ORDER_SAS | kOrderAtomic;

static enum efa_test_order_mode order_mode(struct fid_ep *ep)
{
	return static_cast<enum efa_test_order_mode>(efa_test_ep_order_mode(ep));
}

class EfaProtoPeerTest : public testing::Test
{
	protected:
	struct efa_resource resource = {};
	StrictMock<MockEfa> mock_efa;
	fi_addr_t peer_addr = FI_ADDR_UNSPEC;

	void SetUp() override
	{
		struct fi_info *hints =
			efa_test_alloc_default_hints(FI_EP_RDM, EFA_FABRIC_NAME);

		ASSERT_NE(hints, nullptr);
		hints->tx_attr->msg_order = kOrderAll;
		hints->rx_attr->msg_order = kOrderAll;

		memset(&resource, 0, sizeof(resource));
		efa_test_resource_construct(&resource, hints);
		ASSERT_NE(resource.ep, nullptr);
		ASSERT_EQ(order_mode(resource.ep), EFA_TEST_ORDER_MODE_ALL);

		ASSERT_EQ(efa_test_av_insert_self(resource.ep, resource.av,
						  &peer_addr),
			  1);

		MockEfa::set(&mock_efa);
		efa_test_arm_inert_data_path(mock_efa);
	}

	void TearDown() override
	{
		MockEfa::set(nullptr);
		efa_test_resource_destruct(&resource);
	}

	void expect_order(enum efa_test_order_scenario scenario,
			  uint32_t first_msg_id, uint32_t exp_msg_id_before,
			  size_t count)
	{
		struct efa_test_order_result res = {};

		ASSERT_EQ(efa_test_ordered_receive(resource.ep, peer_addr,
						   scenario, &res),
			  0);
		EXPECT_EQ(res.pre_log_len, 0u);
		EXPECT_EQ(res.exp_msg_id_before, exp_msg_id_before);
		ASSERT_EQ(res.log_len, count);
		for (size_t i = 0; i < count; i++) {
			EXPECT_EQ(res.log[i], first_msg_id + i);
			EXPECT_EQ(res.callback_count[i], 1u);
		}
		EXPECT_EQ(res.exp_msg_id, first_msg_id + count);
		EXPECT_TRUE(res.drained);
	}
};

TEST_F(EfaProtoPeerTest, reordered_packet_retains_callback)
{
	struct efa_test_reorder_callback_result res = {};

	ASSERT_EQ(efa_test_reordered_packet_retains_callback(
			  resource.ep, peer_addr, &res),
		  0);
	EXPECT_TRUE(res.callback_set);
	EXPECT_TRUE(res.protocol_correct);
}

TEST_F(EfaProtoPeerTest, reordered_rta_retains_callback)
{
	struct efa_test_reorder_callback_result res = {};

	ASSERT_EQ(efa_test_reordered_rta_retains_callback(
			  resource.ep, peer_addr, &res),
		  0);
	EXPECT_TRUE(res.callback_set);
	EXPECT_TRUE(res.protocol_correct);
}

TEST_F(EfaProtoPeerTest, reorder_drain_invokes_callback)
{
	expect_order(EFA_TEST_ORDER_SINGLE_DRAIN, 1, 0, 1);
}

TEST_F(EfaProtoPeerTest, mixed_rtm_rta_drains_in_msg_id_order)
{
	expect_order(EFA_TEST_ORDER_MIXED_RTM_RTA, 50, 50, 3);
}

TEST_F(EfaProtoPeerTest, reorder_drain_continues_after_callback_error)
{
	expect_order(EFA_TEST_ORDER_DRAIN_ERROR, 1, 1, 2);
}

TEST_F(EfaProtoPeerTest, in_order_callback_error_still_drains_ready_successor)
{
	expect_order(EFA_TEST_ORDER_IN_ORDER_ERROR, 10, 10, 2);
}

/**
 * @brief Asserts that a efa_proto_peer_reorder_msg failure on the ooo_clone path releases the rx_pkt
 */
TEST_F(EfaProtoPeerTest, failed_reorder_msg_releases_rx_pkt)
{
	size_t to_post_before = 0, to_post_after = 0;

	EFA_EXPECT_CALL(mock_efa, efa_proto_pke_clone).WillOnce(Return(nullptr));

	ASSERT_EQ(efa_test_failed_reorder_msg_releases_rx_pkt(
			  resource.ep, peer_addr, &to_post_before,
			  &to_post_after),
		  0);

	EXPECT_EQ(to_post_after, to_post_before + 1);
}

/**
 * @brief Asserts that a efa_proto_peer_reorder_msg failure on the overflow path
 * releases the rx_pkt and frees the overflow_pke_list_entry
 */
TEST_F(EfaProtoPeerTest, failed_reorder_msg_overflow_releases_rx_pkt_and_entry)
{
	size_t to_post_before = 0, to_post_after = 0;
	size_t overflow_free_before = 0, overflow_free_after = 0;

	EFA_EXPECT_CALL(mock_efa, efa_proto_pke_clone).WillOnce(Return(nullptr));

	ASSERT_EQ(efa_test_failed_reorder_msg_overflow_releases_rx_pkt_and_entry(
			  resource.ep, peer_addr, &to_post_before,
			  &to_post_after, &overflow_free_before,
			  &overflow_free_after),
		  0);

	EXPECT_EQ(to_post_after, to_post_before + 1);
	EXPECT_EQ(overflow_free_after, overflow_free_before);
}

TEST_F(EfaProtoPeerTest, av_remove_releases_copied_unexp_pkt)
{
	struct efa_test_av_remove_unexp_result res = {};

	ASSERT_EQ(efa_test_av_remove_releases_unexp_pkt(
			  resource.ep, resource.av, peer_addr, 1, &res),
		  0);
	ASSERT_TRUE(res.was_unexpected);
	EXPECT_EQ(res.unexp_pool_outstanding_queued,
		  res.unexp_pool_outstanding_before + 1);
	EXPECT_EQ(res.ope_count_queued, res.ope_count_before + 1);

	EXPECT_EQ(res.unexp_pool_outstanding_after,
		  res.unexp_pool_outstanding_before);
	EXPECT_EQ(res.ope_count_after, res.ope_count_before);
	EXPECT_TRUE(res.unspec_unexp_queue_empty);
}

TEST_F(EfaProtoPeerTest, av_remove_releases_held_unexp_pkt)
{
	struct efa_test_av_remove_unexp_result res = {};

	ASSERT_EQ(efa_test_av_remove_releases_unexp_pkt(
			  resource.ep, resource.av, peer_addr, 0, &res),
		  0);
	ASSERT_TRUE(res.was_unexpected);
	EXPECT_EQ(res.rx_pkts_held_queued, res.rx_pkts_held_before + 1);
	EXPECT_EQ(res.ope_count_queued, res.ope_count_before + 1);

	EXPECT_EQ(res.rx_pkts_held_after, res.rx_pkts_held_before);
	EXPECT_EQ(res.rx_pkts_to_post_after, res.rx_pkts_to_post_queued + 1);
	EXPECT_EQ(res.ope_count_after, res.ope_count_before);
	EXPECT_TRUE(res.unspec_unexp_queue_empty);
}

TEST_F(EfaProtoPeerTest, av_remove_releases_reorder_window_pke)
{
	struct efa_test_av_remove_robuf_result res = {};

	ASSERT_EQ(efa_test_av_remove_releases_robuf_pke(
			  resource.ep, resource.av, peer_addr, &res),
		  0);
	ASSERT_TRUE(res.was_queued);
	EXPECT_EQ(res.ooo_pool_outstanding_queued,
		  res.ooo_pool_outstanding_before + 1);
	EXPECT_EQ(res.ooo_pool_outstanding_after,
		  res.ooo_pool_outstanding_before);
}

struct EfaProtoOrderModeCase {
	const char *name;
	uint64_t msg_order;
	enum efa_test_order_mode expected_mode;
};

class EfaProtoOrderModeTest : public TestWithParam<EfaProtoOrderModeCase>
{
	protected:
	struct efa_resource resource = {};
	StrictMock<MockEfa> mock_efa;
	fi_addr_t peer_addr = FI_ADDR_UNSPEC;

	void SetUp() override
	{
		struct fi_info *hints =
			efa_test_alloc_default_hints(FI_EP_RDM, EFA_FABRIC_NAME);

		ASSERT_NE(hints, nullptr);
		hints->tx_attr->msg_order = GetParam().msg_order;
		hints->rx_attr->msg_order = GetParam().msg_order;

		memset(&resource, 0, sizeof(resource));
		efa_test_resource_construct(&resource, hints);
		ASSERT_NE(resource.ep, nullptr);

		ASSERT_EQ(efa_test_av_insert_self(resource.ep, resource.av,
						  &peer_addr),
			  1);

		MockEfa::set(&mock_efa);
		efa_test_arm_inert_data_path(mock_efa);
	}

	void TearDown() override
	{
		MockEfa::set(nullptr);
		efa_test_resource_destruct(&resource);
	}
};

TEST_P(EfaProtoOrderModeTest, order_mode_follows_msg_order)
{
	EXPECT_EQ(order_mode(resource.ep), GetParam().expected_mode);
}

INSTANTIATE_TEST_SUITE_P(
	, EfaProtoOrderModeTest,
	Values(EfaProtoOrderModeCase{"none", 0, EFA_TEST_ORDER_MODE_NONE},
	       EfaProtoOrderModeCase{"sas", FI_ORDER_SAS,
				     EFA_TEST_ORDER_MODE_RTM_ONLY},
	       EfaProtoOrderModeCase{"atomic", kOrderAtomic,
				     EFA_TEST_ORDER_MODE_RTA_ONLY},
	       EfaProtoOrderModeCase{"atomic_rar", FI_ORDER_ATOMIC_RAR,
				     EFA_TEST_ORDER_MODE_RTA_ONLY},
	       EfaProtoOrderModeCase{"all", kOrderAll,
				     EFA_TEST_ORDER_MODE_ALL}),
	[](const testing::TestParamInfo<EfaProtoOrderModeCase> &info) {
		return std::string(info.param.name);
	});

class EfaProtoNoOrderTest : public EfaProtoOrderModeTest
{
};

TEST_P(EfaProtoNoOrderTest, none_mode_skips_reorder)
{
	struct efa_test_unordered_result res = {};

	ASSERT_EQ(efa_test_none_mode_skips_reorder(resource.ep, peer_addr,
						   &res),
		  0);
	ASSERT_EQ(res.log_len, 3u);
	for (size_t i = 0; i < 3; i++)
		EXPECT_EQ(res.log[i], res.sent[i]);
	EXPECT_EQ(res.exp_msg_id_after, res.exp_msg_id_before);
	EXPECT_EQ(res.ooo_outstanding_after, res.ooo_outstanding_before);
	EXPECT_TRUE(res.window_empty);
}

TEST_P(EfaProtoNoOrderTest, no_rxe_peer_error_releases_packet)
{
	struct efa_test_no_rxe_peer_error_result res = {};

	ASSERT_EQ(efa_test_deliver_no_rxe_peer_error(resource.ep, peer_addr,
						     &res),
		  0);
	EXPECT_FALSE(res.marker_queued);
	EXPECT_EQ(res.to_post_after, res.to_post_before + 1);
	EXPECT_EQ(res.exp_msg_id_after, res.exp_msg_id_before);
}

INSTANTIATE_TEST_SUITE_P(
	, EfaProtoNoOrderTest,
	Values(EfaProtoOrderModeCase{"none", 0, EFA_TEST_ORDER_MODE_NONE}),
	[](const testing::TestParamInfo<EfaProtoOrderModeCase> &info) {
		return std::string(info.param.name);
	});

class EfaProtoOrderedTest : public EfaProtoOrderModeTest
{
};

TEST_P(EfaProtoOrderedTest, no_rxe_peer_error_queues_marker)
{
	struct efa_test_no_rxe_peer_error_result res = {};

	ASSERT_EQ(efa_test_deliver_no_rxe_peer_error(resource.ep, peer_addr,
						     &res),
		  0);
	EXPECT_TRUE(res.marker_queued);
	EXPECT_EQ(res.to_post_after, res.to_post_before);
	EXPECT_EQ(res.exp_msg_id_after, res.exp_msg_id_before);
}

INSTANTIATE_TEST_SUITE_P(
	, EfaProtoOrderedTest,
	Values(EfaProtoOrderModeCase{"sas", FI_ORDER_SAS,
				     EFA_TEST_ORDER_MODE_RTM_ONLY},
	       EfaProtoOrderModeCase{"atomic", kOrderAtomic,
				     EFA_TEST_ORDER_MODE_RTA_ONLY},
	       EfaProtoOrderModeCase{"all", kOrderAll,
				     EFA_TEST_ORDER_MODE_ALL}),
	[](const testing::TestParamInfo<EfaProtoOrderModeCase> &info) {
		return std::string(info.param.name);
	});

class EfaProtoRtmOrderedTest : public EfaProtoOrderModeTest
{
};

TEST_P(EfaProtoRtmOrderedTest, unordered_rta_drains_past_processed_slot)
{
	struct efa_test_unordered_result res = {};

	ASSERT_EQ(efa_test_mixed_receive_drains_past_processed(
			  resource.ep, peer_addr, &res),
		  0);
	EXPECT_TRUE(res.early_slot_processed);
	EXPECT_TRUE(res.ordered_parked);
	ASSERT_EQ(res.log_len, 3u);
	EXPECT_EQ(res.log[0], res.sent[0]);
	EXPECT_EQ(res.log[1], res.sent[2]);
	EXPECT_EQ(res.log[2], res.sent[1]);
	EXPECT_EQ(res.exp_msg_id_after, res.exp_msg_id_before + 3);
	EXPECT_TRUE(res.window_empty);
}

INSTANTIATE_TEST_SUITE_P(
	, EfaProtoRtmOrderedTest,
	Values(EfaProtoOrderModeCase{"sas", FI_ORDER_SAS,
				     EFA_TEST_ORDER_MODE_RTM_ONLY}),
	[](const testing::TestParamInfo<EfaProtoOrderModeCase> &info) {
		return std::string(info.param.name);
	});

class EfaProtoRtaOrderedTest : public EfaProtoOrderModeTest
{
};

TEST_P(EfaProtoRtaOrderedTest, mark_processed_rejects_duplicate)
{
	struct efa_test_mark_processed_result res = {};

	ASSERT_EQ(efa_test_mark_msg_processed(resource.ep, peer_addr, false,
					      &res),
		  0);
	EXPECT_EQ(res.first_ret, 1);
	EXPECT_TRUE(res.slot_processed);
	EXPECT_EQ(res.dup_ret, -FI_EALREADY);
}

TEST_P(EfaProtoRtaOrderedTest, mark_processed_waits_for_overflow_segment)
{
	struct efa_test_mark_processed_result res = {};

	ASSERT_EQ(efa_test_mark_msg_processed(resource.ep, peer_addr, true,
					      &res),
		  0);
	EXPECT_EQ(res.first_ret, 0);
	EXPECT_TRUE(res.slot_empty);
	EXPECT_FALSE(res.slot_processed);
}

INSTANTIATE_TEST_SUITE_P(
	, EfaProtoRtaOrderedTest,
	Values(EfaProtoOrderModeCase{"atomic", kOrderAtomic,
				     EFA_TEST_ORDER_MODE_RTA_ONLY}),
	[](const testing::TestParamInfo<EfaProtoOrderModeCase> &info) {
		return std::string(info.param.name);
	});
