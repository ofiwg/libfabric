/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All
 * rights reserved. */

#include "efa_gtest_common_helpers.h"
#include "efa_gtest_common_mocks.h"
#include "efa_gtest_common_resource.h"
#include "efa_gtest_proto_utils.h"
#include <gtest/gtest.h>
#include <rdma/fi_errno.h>
#include <string>

using testing::DoAll;
using testing::InvokeWithoutArgs;
using testing::Return;
using testing::SaveArg;
using testing::StrictMock;
using testing::Test;
using testing::TestWithParam;
using testing::Values;

TEST(EfaProtoRxTest, callbacks_preserve_return_values)
{
	struct efa_test_proto_rx_callback_result res = {};

	efa_test_proto_callbacks_preserve_return_values(&res);
	EXPECT_EQ(res.after_robuf_ret, -FI_EAGAIN);
	EXPECT_EQ(res.unexpected_match_ret, 0);
}

class EfaProtoTest : public Test
{
	protected:
	struct efa_resource resource = {};

	void SetUp() override
	{
		memset(&resource, 0, sizeof(resource));
		efa_test_resource_construct(
			&resource, efa_test_alloc_default_hints(
					   FI_EP_RDM, EFA_FABRIC_NAME));
		ASSERT_NE(resource.ep, nullptr);

		if (!efa_test_proto_medium_len_in_band(
			    resource.ep, EFA_TEST_PROTO_MEDIUM_LEN))
			GTEST_SKIP() << "device's medium band excludes "
				     << EFA_TEST_PROTO_MEDIUM_LEN;
	}

	void TearDown() override
	{
		efa_test_resource_destruct(&resource);
	}
};

/**
 * @brief The medium protocol fans a message out over packets whose segments
 * tile it exactly once.
 *
 * The receiver reassembles from msg_length and seg_offset alone, so a gap or an
 * overlap silently corrupts the peer's copy.
 */
TEST_F(EfaProtoTest, medium_construct_tiles_message_over_packets)
{
	struct efa_test_proto_construct_result res = {};

	ASSERT_EQ(efa_test_proto_medium_construct(resource.ep, resource.av,
						  resource.domain, &res),
		  0);
	ASSERT_TRUE(res.selected_medium);
	ASSERT_EQ(res.ret, 0);

	/* A single packet would mean eager should have won the selection. */
	ASSERT_GT(res.pke_cnt, 1u);
	EXPECT_EQ(res.total_len, EFA_TEST_PROTO_MEDIUM_LEN);

	/*
	 * The peer-abort protocol reads txe->req_pkt_type to tell a two-sided
	 * RTM from an operation it does not handle.
	 */
	EXPECT_EQ(res.req_pkt_type, efa_test_proto_medium_msgrtm_pkt_type());

	EXPECT_EQ(res.callbacks_set, res.pke_cnt);
	EXPECT_EQ(res.ope_backrefs_set, res.pke_cnt);

	uint64_t expected_offset = 0;
	for (size_t i = 0; i < res.pke_cnt; ++i) {
		EXPECT_GT(res.payload_sizes[i], 0u) << "packet " << i;
		EXPECT_EQ(res.msg_lengths[i], res.total_len) << "packet " << i;
		EXPECT_EQ(res.seg_offsets[i], expected_offset) << "packet " << i;
		expected_offset += res.payload_sizes[i];
	}
	EXPECT_EQ(expected_offset, res.total_len);
}

/**
 * @brief construct_tx_pkes() is idempotent, so a txe queued before the
 * handshake can be reposted.
 *
 * efa_proto_ope_repost_ope_queued_before_handshake() re-enters it on a txe the
 * first attempt already set up, and efa_proto_ope_process_queued_ope() retries a
 * txe that returned -FI_EAGAIN without clearing its queued state.
 */
TEST_F(EfaProtoTest, medium_construct_is_idempotent_on_repost)
{
	struct efa_test_proto_construct_result first = {}, second = {};

	ASSERT_EQ(efa_test_proto_medium_construct_repost(
			  resource.ep, resource.av, resource.domain, &first,
			  &second),
		  0);
	ASSERT_TRUE(first.selected_medium);
	ASSERT_EQ(first.ret, 0);
	ASSERT_EQ(second.ret, 0);

	ASSERT_GT(first.pke_cnt, 1u);
	EXPECT_EQ(second.pke_cnt, first.pke_cnt);
	EXPECT_EQ(second.req_pkt_type, first.req_pkt_type);
	for (size_t i = 0; i < first.pke_cnt; ++i)
		EXPECT_EQ(second.seg_offsets[i], first.seg_offsets[i])
			<< "packet " << i;
}

struct EfaProtoPlanCase {
	const char *name;
	enum fi_hmem_iface iface;
	int align128;
	size_t total_len;
	int leave_one_tx_pkt;
	ssize_t expected_ret;
	size_t expected_cnt;
	size_t expected_sizes[EFA_TEST_PROTO_MAX_PKES];
};

/**
 * @brief The segmenting decision's packet count and per-packet sizes.
 *
 * Host memory aligns to 8 bytes and CUDA to 64 by default; requesting
 * FI_OPT_EFA_SENDRECV_IN_ORDER_ALIGNED_128_BYTES overrides both with 128, and
 * every packet but the last carries an aligned size.
 */
class EfaProtoMediumPlanTest : public TestWithParam<EfaProtoPlanCase>
{
	protected:
	struct efa_resource resource = {};

	void SetUp() override
	{
		memset(&resource, 0, sizeof(resource));
		efa_test_resource_construct(
			&resource, efa_test_alloc_default_hints(
					   FI_EP_RDM, EFA_FABRIC_NAME));
		ASSERT_NE(resource.ep, nullptr);
	}

	void TearDown() override
	{
		efa_test_resource_destruct(&resource);
	}
};

TEST_P(EfaProtoMediumPlanTest, packet_count_and_sizes)
{
	const EfaProtoPlanCase &c = GetParam();
	struct efa_test_proto_plan_result res = {};

	ASSERT_EQ(efa_test_proto_medium_plan(resource.ep, resource.av, c.iface,
					     c.align128, c.total_len,
					     c.leave_one_tx_pkt, &res),
		  0);
	ASSERT_EQ(res.ret, c.expected_ret);
	if (c.expected_ret)
		return;

	ASSERT_EQ(res.pkt_entry_cnt, c.expected_cnt);

	size_t covered = 0;
	for (size_t i = 0; i < res.pkt_entry_cnt; ++i) {
		EXPECT_EQ(res.data_sizes[i], c.expected_sizes[i])
			<< "packet " << i;
		covered += res.data_sizes[i];
	}
	EXPECT_EQ(covered, c.total_len);
}

INSTANTIATE_TEST_SUITE_P(
	, EfaProtoMediumPlanTest,
	Values(EfaProtoPlanCase{"host_9000", FI_HMEM_SYSTEM, 0, 9000, 0, 0,
				   2, {4496, 4504}},
	       EfaProtoPlanCase{"host_12000", FI_HMEM_SYSTEM, 0, 12000, 0, 0,
				   2, {6000, 6000}},
	       EfaProtoPlanCase{"host_18004", FI_HMEM_SYSTEM, 0, 18004, 0, 0,
				   3, {6000, 6000, 6004}},
	       EfaProtoPlanCase{"host_align128_9000", FI_HMEM_SYSTEM, 1, 9000,
				   0, 0, 2, {4480, 4520}},
	       EfaProtoPlanCase{"host_align128_12000", FI_HMEM_SYSTEM, 1,
				   12000, 0, 0, 2, {5888, 6112}},
	       EfaProtoPlanCase{"host_align128_18004", FI_HMEM_SYSTEM, 1,
				   18004, 0, 0, 3, {5888, 5888, 6228}},
	       EfaProtoPlanCase{"cuda_12000", FI_HMEM_CUDA, 0, 12000, 0, 0, 2,
				   {5952, 6048}},
	       EfaProtoPlanCase{"cuda_align128_12000", FI_HMEM_CUDA, 1, 12000,
				   0, 0, 2, {5888, 6112}},
	       /* One packet below the alignment, as when eager.MAX keeps a small message from eager */
	       EfaProtoPlanCase{"host_4", FI_HMEM_SYSTEM, 0, 4, 0, 0, 1, {4}},
	       EfaProtoPlanCase{"host_align128_100", FI_HMEM_SYSTEM, 1, 100, 0, 0, 1, {100}},
	       EfaProtoPlanCase{"cuda_32", FI_HMEM_CUDA, 0, 32, 0, 0, 1, {32}},
	       EfaProtoPlanCase{"declines_without_enough_tx_pkts",
				   FI_HMEM_SYSTEM, 0, 9000, 1, -FI_EAGAIN, 0,
				   {}}),
	[](const testing::TestParamInfo<EfaProtoPlanCase> &info) {
		return std::string(info.param.name);
	});

class EfaProtoMediumCompletionTest : public Test
{
	protected:
	struct efa_resource resource = {};
	StrictMock<MockEfa> mock_efa;

	void SetUp() override
	{
		memset(&resource, 0, sizeof(resource));
		efa_test_resource_construct(
			&resource, efa_test_alloc_default_hints(
					   FI_EP_RDM, EFA_FABRIC_NAME));
		ASSERT_NE(resource.ep, nullptr);

		if (!efa_test_proto_medium_len_in_band(
			    resource.ep, EFA_TEST_PROTO_MEDIUM_LEN))
			GTEST_SKIP() << "device's medium band excludes "
				     << EFA_TEST_PROTO_MEDIUM_LEN;

		MockEfa::set(&mock_efa);
	}

	void TearDown() override
	{
		MockEfa::set(nullptr);
		efa_test_resource_destruct(&resource);
	}
};

/**
 * @brief A medium message completes only once every one of its packets has
 * reported its send completion.
 *
 * An early completion has to leave the txe on the endpoint's list; releasing it
 * there would free a txe the packets still in flight hold a reference to.
 */
TEST_F(EfaProtoMediumCompletionTest, completes_only_after_last_packet)
{
	struct efa_test_proto_completion_result res = {};

	EFA_EXPECT_CALL(mock_efa, efa_qp_post_send).WillRepeatedly(Return(0));

	ASSERT_EQ(efa_test_proto_medium_completion(resource.ep, resource.av,
						   resource.domain, &res),
		  0);
	ASSERT_GT(res.pke_cnt, 1u);
	EXPECT_EQ(res.total_len, EFA_TEST_PROTO_MEDIUM_LEN);
	EXPECT_EQ(res.ope_list_after_send, 1u);

	uint64_t acked = 0;
	for (size_t i = 0; i < res.pke_cnt; ++i) {
		ASSERT_GT(res.payload_sizes[i], 0u) << "packet " << i;
		acked += res.payload_sizes[i];

		if (i + 1 < res.pke_cnt) {
			EXPECT_EQ(res.bytes_acked_after[i], acked)
				<< "packet " << i;
			EXPECT_EQ(res.ope_list_after[i], 1u) << "packet " << i;
		}
	}

	EXPECT_EQ(acked, res.total_len);
	/* The last packet acknowledged the message and reaped the txe. */
	EXPECT_EQ(res.ope_list_after[res.pke_cnt - 1], 0u);
}

/**
 * @brief A medium txe whose source MR was closed mid-transfer is completed
 * exactly once by the peer-abort drain helper, even though its remaining
 * packets complete successfully.
 *
 * This is why the EFA_PROTO_OPE_PEER_ABORT_PENDING branch is not dead code the
 * way it is for the single-packet eager protocol: one medium message is several
 * packets sharing one txe, so an early failure can mark the txe peer-aborting
 * while the later packets are still in flight and go on to report success.
 * Without the branch the first such success walks into
 * efa_proto_ope_handle_send_completed(), which asserts the flag is clear and
 * double-completes the txe.
 */
TEST_F(EfaProtoMediumCompletionTest, peer_abort_completes_txe_once)
{
	struct efa_test_proto_peer_abort_result res = {};

	EFA_EXPECT_CALL(mock_efa, efa_qp_post_send).WillRepeatedly(Return(0));

	ASSERT_EQ(efa_test_proto_medium_peer_abort(resource.ep, resource.av,
						   resource.cq, resource.domain,
						   &res),
		  0);
	ASSERT_GT(res.pke_cnt, 1u);
	EXPECT_TRUE(res.req_pkt_type_is_rtm);

	/* Marked aborting, but every data WR is still outstanding. */
	EXPECT_TRUE(res.abort_pending_after_error);
	EXPECT_FALSE(res.emitted_after_error);
	EXPECT_EQ(res.readerr_after_error, -FI_EAGAIN);

	/* Only the WR that drains the txe may emit; the earlier ones stay silent. */
	for (size_t i = 0; i + 1 < res.pke_cnt; ++i) {
		EXPECT_FALSE(res.emitted_after[i]) << "packet " << i;
		EXPECT_EQ(res.readerr_after[i], -FI_EAGAIN) << "packet " << i;
	}
	EXPECT_TRUE(res.emitted_after[res.pke_cnt - 1]);

	/* The completion still waits for the PEER_ERROR_PKT to drain. */
	EXPECT_EQ(res.ope_list_after_data, 1u);
	EXPECT_EQ(res.readerr_after_data, -FI_EAGAIN);

	/* Its send completion releases the txe and writes the one error entry. */
	EXPECT_EQ(res.ope_list_final, 0u);
	ASSERT_EQ(res.readerr_final, 1);
	EXPECT_EQ(res.final_err, FI_ECANCELED);
	EXPECT_EQ(res.final_prov_errno, efa_test_proto_peer_abort_prov_errno());
}

class EfaProtoZeroCopyTest : public Test
{
	protected:
	struct efa_resource resource = {};
	StrictMock<MockEfa> mock_efa;

	void SetUp() override
	{
		memset(&resource, 0, sizeof(resource));
		efa_test_resource_construct(
			&resource, efa_test_alloc_default_hints(
					   FI_EP_RDM, EFA_FABRIC_NAME));
		ASSERT_NE(resource.ep, nullptr);
		MockEfa::set(&mock_efa);
	}

	void TearDown() override
	{
		MockEfa::set(nullptr);
		efa_test_resource_destruct(&resource);
	}
};

TEST_F(EfaProtoZeroCopyTest, zero_copy_send_end_to_end)
{
	struct efa_test_proto_zero_copy_result res = {};

	EFA_EXPECT_CALL(mock_efa, efa_qp_post_send).WillOnce(Return(0));

	ASSERT_EQ(efa_test_zero_copy_send_end_to_end(resource.ep, resource.av,
						     resource.cq,
						     resource.domain, &res),
		  0);
	EXPECT_EQ(res.ope_list_after_send, 1u);
	EXPECT_EQ(res.pke_cnt, 1u);
	EXPECT_TRUE(res.send_to_user_recv_qp);
	EXPECT_TRUE(res.has_no_base_hdr);
	EXPECT_EQ(res.pkt_size, 64u);
	EXPECT_EQ(res.payload_size, 64u);
	EXPECT_TRUE(res.handler_set);
	EXPECT_EQ(res.req_pkt_type, res.expected_req_pkt_type);
	EXPECT_EQ(res.ope_list_after_completion, 0u);
	EXPECT_EQ(res.cq_readerr_after_completion, -FI_EAGAIN);
}

struct EfaProtoBoundsCase {
	const char *name;
	enum efa_test_proto_bounds_case input;
	ssize_t expected_ret;
	/* Protocol expected, empty when no protocol matches. */
	const char *expected_proto;
};

class EfaProtoBoundsTest : public TestWithParam<EfaProtoBoundsCase>
{
	protected:
	struct efa_resource resource = {};
	bool globals_saved = false;

	void SetUp() override
	{
		memset(&resource, 0, sizeof(resource));
		efa_test_resource_construct(&resource, efa_test_alloc_default_hints(FI_EP_RDM, EFA_FABRIC_NAME));
		ASSERT_NE(resource.ep, nullptr);
		efa_test_proto_save_globals();
		globals_saved = true;
	}

	void TearDown() override
	{
		if (globals_saved)
			efa_test_proto_restore_globals();
		efa_test_resource_destruct(&resource);
	}
};

/**
 * @brief Bounds are inclusive and overlaps keep the registry order. A size
 * no protocol takes fails, but an inject ignores the eager and eager_write
 * bounds, since only those protocols can carry it. A one-packet write rejected
 * by eager_write does not fall through to the multi-packet long CTS protocol.
 */
TEST_P(EfaProtoBoundsTest, selection)
{
	const EfaProtoBoundsCase &c = GetParam();
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_bounds_select(resource.ep, resource.av, resource.domain, c.input, &res), 0);
	EXPECT_EQ(res.ret, c.expected_ret);
	EXPECT_STREQ(res.proto_name, c.expected_proto);
}

INSTANTIATE_TEST_SUITE_P(
	, EfaProtoBoundsTest,
	Values(EfaProtoBoundsCase{"overlap_prefers_eager", EFA_TEST_PROTO_BOUNDS_OVERLAP, 0, "eager"},
	       EfaProtoBoundsCase{"eager_max_lets_medium_win", EFA_TEST_PROTO_BOUNDS_MEDIUM_MIN, 0, "medium"},
	       EfaProtoBoundsCase{"gap", EFA_TEST_PROTO_BOUNDS_GAP, -FI_EOPNOTSUPP, ""},
	       EfaProtoBoundsCase{"inject_ignores_eager_max", EFA_TEST_PROTO_BOUNDS_INJECT, 0, "eager"},
	       EfaProtoBoundsCase{"small_write_gap", EFA_TEST_PROTO_BOUNDS_WRITE_GAP, -FI_EOPNOTSUPP, ""},
	       EfaProtoBoundsCase{"inject_write_ignores_eager_write_max", EFA_TEST_PROTO_BOUNDS_WRITE_INJECT, 0, "eager_write"}),
	[](const testing::TestParamInfo<EfaProtoBoundsCase> &info) {
		return std::string(info.param.name);
	});

struct EfaProtoForceCase {
	const char *name;
	const char *forced;
	ssize_t expected_ret;
	const char *expected_proto;
};

class EfaProtoForceTest : public TestWithParam<EfaProtoForceCase>
{
	protected:
	struct efa_resource resource = {};

	void SetUp() override
	{
		memset(&resource, 0, sizeof(resource));
		efa_test_resource_construct(
			&resource, efa_test_alloc_default_hints(
					   FI_EP_RDM, EFA_FABRIC_NAME));
		ASSERT_NE(resource.ep, nullptr);
	}

	void TearDown() override
	{
		efa_test_resource_destruct(&resource);
	}
};

TEST_P(EfaProtoForceTest, forced_protocol_is_used_or_selection_fails)
{
	const EfaProtoForceCase &c = GetParam();
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_force_select_send(resource.ep, resource.av,
						   resource.domain, c.forced,
						   &res),
		  0);
	EXPECT_EQ(res.ret, c.expected_ret);
	EXPECT_STREQ(res.proto_name, c.expected_proto);
}

INSTANTIATE_TEST_SUITE_P(
	, EfaProtoForceTest,
	Values(EfaProtoForceCase{"medium_ignores_size_bound", "medium", 0,
				    "medium"},
	       EfaProtoForceCase{"unsupported_longread_fails", "longread",
				    -FI_EOPNOTSUPP, ""},
	       EfaProtoForceCase{"unknown_name_fails", "no_such_proto",
				    -FI_EOPNOTSUPP, ""}),
	[](const testing::TestParamInfo<EfaProtoForceCase> &info) {
		return std::string(info.param.name);
	});

/*
 * p2p must be usable for every iov, not only the first: a host iov followed by
 * a CUDA iov the device cannot reach rules out the RDMA based protocols.
 */
TEST_F(EfaProtoTest, use_p2p_for_iovs_checks_every_iov)
{
	EXPECT_EQ(efa_test_proto_use_p2p_for_host_and_cuda(
			  resource.ep, false, FI_HMEM_P2P_ENABLED),
		  0);
	EXPECT_EQ(efa_test_proto_use_p2p_for_host_and_cuda(
			  resource.ep, false, FI_HMEM_P2P_REQUIRED),
		  -FI_ENOSYS);
	EXPECT_EQ(efa_test_proto_use_p2p_for_host_and_cuda(
			  resource.ep, true, FI_HMEM_P2P_ENABLED),
		  1);
}

class EfaProtoReadTest : public Test
{
	protected:
	struct efa_resource resource = {};
	bool globals_saved = false;

	void SetUp() override
	{
		memset(&resource, 0, sizeof(resource));
		efa_test_resource_construct(
			&resource, efa_test_alloc_default_hints(
					   FI_EP_RDM, EFA_FABRIC_NAME));
		ASSERT_NE(resource.ep, nullptr);

		if (!efa_test_proto_device_supports_rdma_read())
			GTEST_SKIP() << "device does not support RDMA read";

		if (!efa_test_proto_large_len_beyond_medium(resource.ep))
			GTEST_SKIP() << "device's medium band includes "
				     << EFA_TEST_PROTO_LARGE_LEN;

		efa_test_proto_save_globals();
		globals_saved = true;
	}

	void TearDown() override
	{
		if (globals_saved)
			efa_test_proto_restore_globals();
		efa_test_resource_destruct(&resource);
	}
};

TEST_F(EfaProtoReadTest, longread_selected_for_large_msg)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select(resource.ep, resource.av,
					resource.domain, 1, 0, 1, 0, &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	EXPECT_STREQ(res.proto_name, "longread");
}

/*
 * A host iov followed by a CUDA iov the device cannot reach over p2p: the read
 * based protocols and device RDMA would have the device touch the CUDA iov, so
 * none may be selected. With p2p, the same send takes long read.
 */
TEST_F(EfaProtoReadTest, mixed_iov_send_without_p2p_avoids_read_protocols)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select_multi_iov(
			  resource.ep, resource.av, resource.domain, 1,
			  EFA_TEST_PROTO_OP_SEND, FI_HMEM_CUDA, 1, false, 0,
			  EFA_TEST_PROTO_LARGE_LEN, &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	EXPECT_STRNE(res.proto_name, "longread");
	EXPECT_STRNE(res.proto_name, "runtread");
}

TEST_F(EfaProtoReadTest, mixed_iov_send_with_p2p_uses_longread)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select_multi_iov(
			  resource.ep, resource.av, resource.domain, 1,
			  EFA_TEST_PROTO_OP_SEND, FI_HMEM_CUDA, 1, true, 0,
			  EFA_TEST_PROTO_LARGE_LEN, &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	EXPECT_STREQ(res.proto_name, "longread");
}

TEST_F(EfaProtoReadTest, mixed_iov_write_without_p2p_is_emulated)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select_multi_iov(
			  resource.ep, resource.av, resource.domain, 1,
			  EFA_TEST_PROTO_OP_WRITE, FI_HMEM_CUDA, 1, false, 0,
			  EFA_TEST_PROTO_LARGE_LEN, &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	EXPECT_STRNE(res.proto_name, "device_write");
	EXPECT_STRNE(res.proto_name, "longread_write");
}

TEST_F(EfaProtoReadTest, mixed_iov_read_without_p2p_is_emulated)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select_multi_iov(
			  resource.ep, resource.av, resource.domain, 1,
			  EFA_TEST_PROTO_OP_READ, FI_HMEM_CUDA, 1, false, 0,
			  EFA_TEST_PROTO_LARGE_LEN, &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	EXPECT_STRNE(res.proto_name, "device_read");
}

/*
 * A send from several iovs that includes memory the host cannot copy from is
 * carried by long read whatever its size, since a packet spanning two iovs would
 * be copied through host memory. 128 bytes is far below long read's minimum.
 */
TEST_F(EfaProtoReadTest, multi_iov_send_with_neuron_iov_uses_longread)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select_multi_iov(
			  resource.ep, resource.av, resource.domain, 1,
			  EFA_TEST_PROTO_OP_SEND, FI_HMEM_NEURON, 1, true, 0, 128,
			  &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	EXPECT_STREQ(res.proto_name, "longread");
}

TEST_F(EfaProtoReadTest, multi_iov_send_with_neuron_first_uses_longread)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select_multi_iov(
			  resource.ep, resource.av, resource.domain, 1,
			  EFA_TEST_PROTO_OP_SEND, FI_HMEM_NEURON, 0, true, 0, 128,
			  &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	EXPECT_STREQ(res.proto_name, "longread");
}

/* A zero-byte send copies nothing, so it keeps a packet protocol. */
TEST_F(EfaProtoReadTest, zero_byte_multi_iov_neuron_send_keeps_packet_protocol)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select_multi_iov(
			  resource.ep, resource.av, resource.domain, 1,
			  EFA_TEST_PROTO_OP_SEND, FI_HMEM_NEURON, 1, true, 0, 0,
			  &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	EXPECT_STRNE(res.proto_name, "longread");
}

TEST_F(EfaProtoReadTest, multi_iov_host_send_keeps_packet_protocol)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select_multi_iov(
			  resource.ep, resource.av, resource.domain, 1,
			  EFA_TEST_PROTO_OP_SEND, FI_HMEM_NEURON, -1, true, 0, 128,
			  &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	EXPECT_STRNE(res.proto_name, "longread");
}

TEST_F(EfaProtoReadTest, multi_iov_neuron_send_needs_rdma_read_peer)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select_multi_iov(
			  resource.ep, resource.av, resource.domain, 0,
			  EFA_TEST_PROTO_OP_SEND, FI_HMEM_NEURON, 1, true, 0, 128,
			  &res),
		  0);
	EXPECT_EQ(res.ret, -FI_EOPNOTSUPP);
	EXPECT_STREQ(res.proto_name, "");
}

/*
 * A write with remote CQ data from several iovs is emulated, and the packet
 * protocols cannot stage Neuron memory.
 */
TEST_F(EfaProtoReadTest, multi_iov_neuron_write_uses_longread_write)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select_multi_iov(
			  resource.ep, resource.av, resource.domain, 1,
			  EFA_TEST_PROTO_OP_WRITE, FI_HMEM_NEURON, 1, true, FI_REMOTE_CQ_DATA, 128,
			  &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	EXPECT_STREQ(res.proto_name, "longread_write");
}

TEST_F(EfaProtoReadTest, zero_byte_multi_iov_neuron_write_keeps_packet_protocol)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select_multi_iov(
			  resource.ep, resource.av, resource.domain, 1,
			  EFA_TEST_PROTO_OP_WRITE, FI_HMEM_NEURON, 1, true, FI_REMOTE_CQ_DATA, 0,
			  &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	EXPECT_STRNE(res.proto_name, "longread_write");
}

TEST_F(EfaProtoReadTest, multi_iov_host_write_keeps_packet_protocol)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select_multi_iov(
			  resource.ep, resource.av, resource.domain, 1,
			  EFA_TEST_PROTO_OP_WRITE, FI_HMEM_NEURON, -1, true, FI_REMOTE_CQ_DATA, 128,
			  &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	EXPECT_STRNE(res.proto_name, "longread_write");
}

TEST_F(EfaProtoReadTest, multi_iov_neuron_write_needs_rdma_read_peer)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select_multi_iov(
			  resource.ep, resource.av, resource.domain, 0,
			  EFA_TEST_PROTO_OP_WRITE, FI_HMEM_NEURON, 1, true, FI_REMOTE_CQ_DATA, 128,
			  &res),
		  0);
	EXPECT_EQ(res.ret, -FI_EOPNOTSUPP);
	EXPECT_STREQ(res.proto_name, "");
}

/*
 * Before the handshake whether the peer supports RDMA read is unknown, so a
 * send only long read can carry waits for the handshake instead of failing.
 */
TEST_F(EfaProtoReadTest, multi_iov_neuron_send_before_handshake_waits)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select_multi_iov_before_handshake(
			  resource.ep, resource.av, resource.domain,
			  FI_HMEM_NEURON, 1, &res),
		  0);
	EXPECT_EQ(res.ret, -FI_EAGAIN);
	EXPECT_STREQ(res.proto_name, "");
	EXPECT_TRUE(res.handshake_requested);
}

/* An emulated read cannot read into a Neuron iov, even after a host one. */
TEST_F(EfaProtoReadTest, multi_iov_read_into_neuron_needs_rdma_read)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select_multi_iov(
			  resource.ep, resource.av, resource.domain, 0,
			  EFA_TEST_PROTO_OP_READ, FI_HMEM_NEURON, 1, true, 0,
			  128, &res),
		  0);
	EXPECT_EQ(res.ret, -FI_EOPNOTSUPP);
	EXPECT_STREQ(res.proto_name, "");
}

TEST_F(EfaProtoReadTest, longread_declined_without_mr)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select(resource.ep, resource.av,
					resource.domain, 1, 0, 0, 0, &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	EXPECT_STRNE(res.proto_name, "longread");
	EXPECT_STRNE(res.proto_name, "runtread");
}

TEST_F(EfaProtoReadTest, runtread_declined_for_delivery_complete)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select(resource.ep, resource.av,
					resource.domain, 1,
					EFA_TEST_PROTO_RUNT_SIZE, 1,
					FI_DELIVERY_COMPLETE, &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	EXPECT_STREQ(res.proto_name, "longread");
}

struct EfaProtoBeforeHandshakeCase {
	const char *name;
	int homogeneous_peers;
	const char *expected_proto;
};

class EfaProtoBeforeHandshakeTest
	: public EfaProtoReadTest,
	  public testing::WithParamInterface<EfaProtoBeforeHandshakeCase>
{
};

TEST_P(EfaProtoBeforeHandshakeTest, selects_before_handshake)
{
	const EfaProtoBeforeHandshakeCase &c = GetParam();
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select_before_handshake(
			  resource.ep, resource.av, resource.domain,
			  c.homogeneous_peers, NULL, &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	EXPECT_STREQ(res.proto_name, c.expected_proto);
}

INSTANTIATE_TEST_SUITE_P(
	, EfaProtoBeforeHandshakeTest,
	Values(EfaProtoBeforeHandshakeCase{"longcts", 0, "longcts"},
	       EfaProtoBeforeHandshakeCase{"homogeneous_peers_runtread", 1,
					      "runtread"}),
	[](const testing::TestParamInfo<EfaProtoBeforeHandshakeCase> &info) {
		return std::string(info.param.name);
	});

/*
 * A send only a protocol that needs the peer's capabilities can carry waits for
 * the handshake: with long read forced, selection before the handshake asks
 * for it and returns -FI_EAGAIN rather than refusing the send.
 */
TEST_F(EfaProtoReadTest, forced_longread_before_handshake_waits)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select_before_handshake(
			  resource.ep, resource.av, resource.domain, 0,
			  "longread", &res),
		  0);
	EXPECT_EQ(res.ret, -FI_EAGAIN);
	EXPECT_STREQ(res.proto_name, "");
	EXPECT_TRUE(res.handshake_requested);
}

TEST_F(EfaProtoReadTest, longread_construct_builds_one_pke)
{
	struct efa_test_proto_longread_construct_result res = {};

	ASSERT_EQ(efa_test_longread_construct_builds_one_pke(
			  resource.ep, resource.av, resource.domain, &res),
		  0);
	ASSERT_TRUE(res.selected);
	ASSERT_EQ(res.ret, 0);

	EXPECT_EQ(res.pke_cnt, 1u);
	EXPECT_EQ(res.req_pkt_type, res.expected_req_pkt_type);
	EXPECT_TRUE(res.handler_set);
	EXPECT_TRUE(res.ope_set);
	EXPECT_EQ(res.payload_size, 0u);
	EXPECT_EQ(res.msg_length, res.total_len);
	EXPECT_EQ(res.send_id, res.tx_id);
	EXPECT_EQ(res.read_iov_count, res.iov_count);
	EXPECT_EQ(res.read_iov_addr, res.buf_addr);
	EXPECT_EQ(res.read_iov_len, res.buf_len);
	EXPECT_EQ(res.read_iov_key, res.mr_key);
	EXPECT_EQ(res.pkt_size, res.expected_pkt_size);
}

TEST_F(EfaProtoReadTest, longread_construct_is_repeatable)
{
	struct efa_test_proto_repeat_result res = {};

	ASSERT_EQ(efa_test_longread_construct_is_repeatable(
			  resource.ep, resource.av, resource.domain, &res),
		  0);
	ASSERT_TRUE(res.selected);
	ASSERT_EQ(res.first_ret, 0);
	ASSERT_EQ(res.second_ret, 0);

	EXPECT_EQ(res.first_pke_cnt, 1u);
	EXPECT_TRUE(res.read_msg_counted_after_first_hook);
	EXPECT_EQ(res.read_msg_in_flight_after_first_hook, 1);

	EXPECT_EQ(res.second_pke_cnt, 1u);
	EXPECT_EQ(res.second_req_pkt_type, res.first_req_pkt_type);
	EXPECT_EQ(res.second_msg_length, res.total_len);
	EXPECT_EQ(res.read_msg_in_flight_after_second_hook, 1);
}

TEST_F(EfaProtoReadTest, runtread_construct_is_repeatable)
{
	struct efa_test_proto_repeat_result res = {};

	ASSERT_EQ(efa_test_runtread_construct_is_repeatable(
			  resource.ep, resource.av, resource.domain, &res),
		  0);
	ASSERT_TRUE(res.selected);
	ASSERT_EQ(res.first_ret, 0);
	ASSERT_EQ(res.second_ret, 0);

	ASSERT_GT(res.first_pke_cnt, 1u);
	EXPECT_EQ(res.bytes_sent_after_first_hook, res.first_bytes_runt);
	EXPECT_TRUE(res.read_msg_counted_after_first_hook);
	EXPECT_EQ(res.read_msg_in_flight_after_first_hook, 1);

	ASSERT_EQ(res.second_pke_cnt, res.first_pke_cnt);
	EXPECT_EQ(res.second_req_pkt_type, res.first_req_pkt_type);
	EXPECT_EQ(res.second_bytes_runt, res.first_bytes_runt);
	for (size_t i = 0; i < res.first_pke_cnt; ++i)
		EXPECT_EQ(res.second_seg_offsets[i], res.first_seg_offsets[i])
			<< "packet " << i;

	EXPECT_EQ(res.bytes_sent_after_second_hook,
		  res.bytes_sent_after_first_hook);
	EXPECT_EQ(res.read_msg_in_flight_after_second_hook, 1);
	EXPECT_STREQ(res.next_proto_name, "longread");
}

class EfaProtoLongctsTest : public Test
{
	protected:
	struct efa_resource resource = {};
	StrictMock<MockEfa> mock_efa;

	void SetUp() override
	{
		memset(&resource, 0, sizeof(resource));
		efa_test_resource_construct(
			&resource, efa_test_alloc_default_hints(
					   FI_EP_RDM, EFA_FABRIC_NAME));
		ASSERT_NE(resource.ep, nullptr);

		if (!efa_test_proto_large_len_beyond_medium(resource.ep))
			GTEST_SKIP() << "device's medium band includes "
				     << EFA_TEST_PROTO_LARGE_LEN;

		MockEfa::set(&mock_efa);
	}

	void TearDown() override
	{
		MockEfa::set(nullptr);
		efa_test_resource_destruct(&resource);
	}
};

TEST_F(EfaProtoLongctsTest, longcts_selected_for_large_msg)
{
	struct efa_test_proto_select_result res = {};

	ASSERT_EQ(efa_test_proto_select(resource.ep, resource.av,
					resource.domain, 0, 0, 1, 0, &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	EXPECT_STREQ(res.proto_name, "longcts");
}

TEST_F(EfaProtoLongctsTest, longcts_construct_builds_one_pke)
{
	struct efa_test_proto_longcts_construct_result res = {};

	ASSERT_EQ(efa_test_longcts_construct_builds_one_pke(
			  resource.ep, resource.av, resource.domain, &res),
		  0);
	ASSERT_TRUE(res.selected);
	ASSERT_EQ(res.ret, 0);

	EXPECT_EQ(res.pke_cnt, 1u);
	EXPECT_EQ(res.req_pkt_type, res.expected_req_pkt_type);
	EXPECT_TRUE(res.handler_set);
	EXPECT_TRUE(res.ope_set);
	EXPECT_GT(res.payload_size, 0u);
	EXPECT_LT(res.payload_size, res.total_len);
	EXPECT_EQ(res.msg_length, res.total_len);
	EXPECT_EQ(res.send_id, res.tx_id);
	EXPECT_EQ(res.credit_request, res.expected_credit_request);
}

TEST_F(EfaProtoLongctsTest, longcts_construct_is_repeatable)
{
	struct efa_test_proto_repeat_result res = {};

	ASSERT_EQ(efa_test_longcts_construct_is_repeatable(
			  resource.ep, resource.av, resource.domain, &res),
		  0);
	ASSERT_TRUE(res.selected);
	ASSERT_EQ(res.first_ret, 0);
	ASSERT_EQ(res.second_ret, 0);

	EXPECT_EQ(res.first_pke_cnt, 1u);
	EXPECT_EQ(res.bytes_sent_after_first_hook, res.first_payload_size);

	EXPECT_EQ(res.second_pke_cnt, 1u);
	EXPECT_EQ(res.second_req_pkt_type, res.first_req_pkt_type);
	EXPECT_EQ(res.second_payload_size, res.first_payload_size);
	EXPECT_EQ(res.second_msg_length, res.total_len);
	EXPECT_EQ(res.bytes_sent_after_second_hook, res.first_payload_size);
}

TEST_F(EfaProtoLongctsTest, longcts_peer_abort_completes_txe_once)
{
	struct efa_test_proto_longcts_peer_abort_result res = {};

	EFA_EXPECT_CALL(mock_efa, efa_qp_post_send)
		.Times(2)
		.WillRepeatedly(Return(0));

	ASSERT_EQ(efa_test_longcts_peer_abort_completes_txe_once(
			  resource.ep, resource.av, resource.cq,
			  resource.domain, &res),
		  0);
	ASSERT_EQ(res.pke_cnt, 1u);
	EXPECT_TRUE(res.handler_set);
	EXPECT_EQ(res.req_pkt_type, res.expected_req_pkt_type);
	EXPECT_LT(res.payload_size, res.total_len);

	EXPECT_TRUE(res.abort_pending_after_error);
	EXPECT_FALSE(res.emitted_after_error);
	EXPECT_EQ(res.readerr_after_error, -FI_EAGAIN);

	EXPECT_TRUE(res.emitted_after_req);
	EXPECT_EQ(res.ope_list_after_req, 1u);
	EXPECT_EQ(res.readerr_after_req, -FI_EAGAIN);

	ASSERT_EQ(res.readerr_final, 1);
	EXPECT_EQ(res.final_err, FI_ECANCELED);
	EXPECT_EQ(res.final_prov_errno, efa_test_proto_peer_abort_prov_errno());
	EXPECT_EQ(res.readerr_after_final, -FI_EAGAIN);
	EXPECT_EQ(res.ope_list_final, 0u);
}

class EfaProtoReadNackReqTest : public Test
{
	protected:
	struct efa_resource resource = {};

	void SetUp() override
	{
		memset(&resource, 0, sizeof(resource));
		efa_test_resource_construct(
			&resource, efa_test_alloc_default_hints(
					   FI_EP_RDM, EFA_FABRIC_NAME));
		ASSERT_NE(resource.ep, nullptr);
	}

	void TearDown() override
	{
		efa_test_resource_destruct(&resource);
	}
};

TEST_F(EfaProtoReadNackReqTest, longcts_read_nack_req_completes_txe_last)
{
	struct efa_test_proto_read_nack_req_result res = {};

	ASSERT_EQ(efa_test_longcts_read_nack_req_completes_txe_last(
			  resource.ep, resource.av, resource.cq,
			  resource.domain, &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	ASSERT_EQ(res.pke_cnt, 1u);
	EXPECT_TRUE(res.handler_set);
	EXPECT_EQ(res.payload_size, 0u);
	EXPECT_EQ(res.hdr_type, res.expected_hdr_type);
	EXPECT_TRUE(res.hdr_read_nack_flag);

	EXPECT_EQ(res.ope_list_after_ctsdata, 1u);
	EXPECT_EQ(res.cq_read_after_ctsdata, -FI_EAGAIN);

	EXPECT_EQ(res.ope_list_after_req, 0u);
	ASSERT_EQ(res.cq_read_after_req, 1);
	EXPECT_TRUE(res.cq_entry_is_send);
}

class EfaProtoReadNackTest : public EfaProtoReadTest
{
	protected:
	StrictMock<MockEfa> mock_efa;

	void SetUp() override
	{
		EfaProtoReadTest::SetUp();
		if (IsSkipped() || HasFatalFailure())
			return;
		MockEfa::set(&mock_efa);
	}

	void TearDown() override
	{
		MockEfa::set(nullptr);
		EfaProtoReadTest::TearDown();
	}
};

/* Parameters: whether the send is a runt read (else a long read), and
 * whether the READ_NACK arrives after its REQ packets complete. */
class EfaProtoReadNackOrderTest
	: public EfaProtoReadNackTest,
	  public testing::WithParamInterface<std::tuple<bool, bool>>
{
};

TEST_P(EfaProtoReadNackOrderTest, longcts_read_nack_continues_in_api_path)
{
	struct efa_test_proto_read_nack_result res = {};
	bool runt = std::get<0>(GetParam());
	bool nack_after_runt_completions = std::get<1>(GetParam());
	size_t posts = 0;

	EFA_EXPECT_CALL(mock_efa, efa_qp_post_send)
		.WillRepeatedly(DoAll(InvokeWithoutArgs([&posts]() { ++posts; }),
				      Return(0)));

	ASSERT_EQ(efa_test_longcts_read_nack_continues_in_api_path(
			  resource.ep, resource.av, resource.cq,
			  resource.domain, runt ? EFA_TEST_PROTO_RUNT_SIZE : 0,
			  nack_after_runt_completions, &res),
		  0);
	if (runt)
		ASSERT_GT(res.runt_pke_cnt, 1u);
	else
		ASSERT_EQ(res.runt_pke_cnt, 1u);
	EXPECT_EQ(res.runt_req_pkt_type, res.expected_runt_req_pkt_type);
	EXPECT_TRUE(res.read_msg_counted_before);
	EXPECT_EQ(res.bytes_sent_before, res.bytes_runt);
	EXPECT_LT(res.bytes_sent_before, res.total_len);

	EXPECT_EQ(res.switched_on_nack, nack_after_runt_completions);
	EXPECT_FALSE(res.old_tx_id_live);
	EXPECT_TRUE(res.new_tx_id_live);
	EXPECT_NE(res.tx_id, res.old_tx_id);
	EXPECT_TRUE(res.read_nack_flag);
	EXPECT_TRUE(res.proto_is_longcts);
	EXPECT_EQ(res.req_pkt_type, res.expected_req_pkt_type);
	EXPECT_FALSE(res.read_msg_counted_after);
	EXPECT_EQ(res.read_msg_in_flight_after, 0);

	ASSERT_EQ(res.req_pke_cnt, 1u);
	EXPECT_TRUE(res.req_handler_set);
	EXPECT_TRUE(res.req_ope_set);
	EXPECT_EQ(res.req_payload_size, 0u);
	EXPECT_EQ(res.bytes_sent_after, res.bytes_sent_before);
	EXPECT_EQ(res.bytes_acked_after, res.bytes_runt);

	EXPECT_EQ(res.hdr_type, res.expected_req_pkt_type);
	EXPECT_TRUE(res.hdr_read_nack_flag);
	EXPECT_EQ(res.hdr_msg_id, res.msg_id);
	EXPECT_EQ(res.hdr_msg_length, res.total_len);
	EXPECT_EQ(res.hdr_send_id, res.tx_id);

	EXPECT_EQ(res.ope_list_after_completions, 1u);
	EXPECT_EQ(res.cq_read_after_completions, -FI_EAGAIN);
	EXPECT_EQ(posts, res.runt_pke_cnt + 1);
}

INSTANTIATE_TEST_SUITE_P(
	, EfaProtoReadNackOrderTest,
	testing::Combine(testing::Bool(), testing::Bool()),
	[](const testing::TestParamInfo<std::tuple<bool, bool>> &info) {
		return std::string(std::get<0>(info.param) ? "runtread_" :
							     "longread_") +
		       (std::get<1>(info.param) ? "nack_after_req_completions" :
						  "nack_before_req_completions");
	});

/* Parameter: whether the READ_NACK arrives after the RTW packet completes. */
class EfaProtoReadNackWriteTest
	: public EfaProtoReadNackTest,
	  public testing::WithParamInterface<bool>
{
};

TEST_P(EfaProtoReadNackWriteTest, longread_write_read_nack_continues_on_longcts_write)
{
	struct efa_test_proto_read_nack_write_result res = {};
	bool nack_after_rtw_completion = GetParam();
	size_t posts = 0;

	EFA_EXPECT_CALL(mock_efa, efa_qp_post_send)
		.WillRepeatedly(DoAll(InvokeWithoutArgs([&posts]() { ++posts; }),
				      Return(0)));

	ASSERT_EQ(efa_test_longread_write_read_nack_continues(
			  resource.ep, resource.av, resource.cq,
			  resource.domain, nack_after_rtw_completion, &res),
		  0);
	ASSERT_EQ(res.rtw_pke_cnt, 1u);
	EXPECT_TRUE(res.proto_was_longread_write);
	EXPECT_EQ(res.rtw_req_pkt_type, res.expected_rtw_req_pkt_type);

	EXPECT_EQ(res.switched_on_nack, nack_after_rtw_completion);
	EXPECT_FALSE(res.old_tx_id_live);
	EXPECT_TRUE(res.new_tx_id_live);
	EXPECT_NE(res.tx_id, res.old_tx_id);
	EXPECT_TRUE(res.read_nack_flag);
	EXPECT_TRUE(res.proto_is_longcts_write);
	EXPECT_EQ(res.req_pkt_type, res.expected_req_pkt_type);

	ASSERT_EQ(res.req_pke_cnt, 1u);
	EXPECT_TRUE(res.req_handler_set);
	EXPECT_TRUE(res.req_ope_set);
	EXPECT_EQ(res.hdr_type, res.expected_req_pkt_type);
	EXPECT_EQ(res.hdr_msg_length, res.total_len);
	EXPECT_EQ(res.hdr_send_id, res.tx_id);
	EXPECT_EQ(res.hdr_rma_iov_count, 1u);
	EXPECT_EQ(res.hdr_rma_iov_addr, res.rma_addr);
	EXPECT_EQ(res.hdr_rma_iov_len, res.total_len);
	EXPECT_EQ(res.hdr_rma_iov_key, res.rma_key);

	EXPECT_EQ(res.ope_list_after_completions, 1u);
	EXPECT_EQ(res.cq_read_after_completions, -FI_EAGAIN);
	EXPECT_EQ(posts, 2u);
}

INSTANTIATE_TEST_SUITE_P(, EfaProtoReadNackWriteTest, testing::Bool(),
			 [](const testing::TestParamInfo<bool> &info) {
				 return std::string(info.param ?
						    "nack_after_rtw_completion" :
						    "nack_before_rtw_completion");
			 });

/* Parameter: whether the RMA is a read (else a write). */
class EfaProtoRmaChoiceTest : public Test,
				   public testing::WithParamInterface<bool>
{
	protected:
	struct efa_resource resource = {};
	StrictMock<MockEfa> mock_efa;

	void SetUp() override
	{
		memset(&resource, 0, sizeof(resource));
		efa_test_resource_construct(
			&resource, efa_test_alloc_default_hints(
					   FI_EP_RDM, EFA_FABRIC_NAME));
		ASSERT_NE(resource.ep, nullptr);
		MockEfa::set(&mock_efa);
	}

	void TearDown() override
	{
		MockEfa::set(nullptr);
		efa_test_resource_destruct(&resource);
	}
};

TEST_P(EfaProtoRmaChoiceTest, rma_chooses_protocol_after_handshake)
{
	struct efa_test_proto_rma_handshake_result res = {};

	EFA_EXPECT_CALL(mock_efa, efa_qp_post_send).WillRepeatedly(Return(0));

	ASSERT_EQ(efa_test_rma_chooses_protocol_after_handshake(
			  resource.ep, resource.av, resource.cq,
			  resource.domain, GetParam(), &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	ASSERT_TRUE(res.queued_before);
	EXPECT_EQ(res.queued_cnt_before, 1u);
	EXPECT_TRUE(res.proto_pending_before);

	EXPECT_EQ(res.queued_cnt_after, 0u);
	EXPECT_TRUE(res.queued_list_empty_after);
	EXPECT_TRUE(res.proto_chosen);
	EXPECT_EQ(res.req_pkt_type, res.expected_req_pkt_type);
}

TEST_P(EfaProtoRmaChoiceTest, long_rma_after_handshake_clears_progress)
{
	struct efa_test_proto_rma_long_handshake_result res = {};

	EFA_EXPECT_CALL(mock_efa, efa_qp_post_send).WillRepeatedly(Return(0));

	ASSERT_EQ(efa_test_rma_long_after_handshake_clears_progress(
			  resource.ep, resource.av, resource.cq,
			  resource.domain, GetParam(), &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	ASSERT_TRUE(res.queued_before);
	EXPECT_TRUE(res.queued_list_empty_after);
	ASSERT_TRUE(res.proto_chosen);
	EXPECT_TRUE(res.progress_cleared);
}

TEST_P(EfaProtoRmaChoiceTest, rma_choice_error_frees_txe)
{
	struct efa_test_proto_rma_choice_error_result res = {};

	ASSERT_EQ(efa_test_rma_choice_error_frees_txe(resource.ep, resource.av,
						      resource.domain,
						      GetParam(), &res),
		  0);
	EXPECT_EQ(res.ret, res.expected_ret);
	EXPECT_TRUE(res.slot_returned);
	EXPECT_EQ(res.ope_list_after, 0u);
}

INSTANTIATE_TEST_SUITE_P(, EfaProtoRmaChoiceTest, testing::Bool(),
			 [](const testing::TestParamInfo<bool> &info) {
				 return std::string(info.param ? "read" : "write");
			 });

class EfaProtoRmaDeviceReadTest : public Test
{
	protected:
	struct efa_resource resource = {};
	StrictMock<MockEfa> mock_efa;
	bool globals_saved = false;

	void SetUp() override
	{
		memset(&resource, 0, sizeof(resource));
		efa_test_resource_construct(
			&resource, efa_test_alloc_default_hints(
					   FI_EP_RDM, EFA_FABRIC_NAME));
		ASSERT_NE(resource.ep, nullptr);
		MockEfa::set(&mock_efa);

		if (!efa_test_device_supports_rdma_read())
			GTEST_SKIP() << "device does not support RDMA read";

		efa_test_proto_save_globals();
		globals_saved = true;
	}

	void TearDown() override
	{
		if (globals_saved)
			efa_test_proto_restore_globals();
		MockEfa::set(nullptr);
		efa_test_resource_destruct(&resource);
	}
};

TEST_F(EfaProtoRmaDeviceReadTest, after_handshake_has_no_local_read_pkt)
{
	struct efa_test_proto_rma_device_read_result res = {};

	EFA_EXPECT_CALL(mock_efa, efa_qp_post_send).WillRepeatedly(Return(0));
	EFA_EXPECT_CALL(mock_efa, efa_qp_post_read).WillRepeatedly(Return(0));

	ASSERT_EQ(efa_test_rma_device_read_after_handshake(
			  resource.ep, resource.av, resource.cq,
			  resource.domain, &res),
		  0);
	ASSERT_EQ(res.ret, 0);
	ASSERT_TRUE(res.queued_before);
	EXPECT_TRUE(res.after_rma_cleared);
	EXPECT_TRUE(res.queued_list_empty_after);
	ASSERT_TRUE(res.device_read);
	EXPECT_TRUE(res.no_local_read_pkt);
}

class EfaProtoReadNackWriteRecvTest : public Test
{
	protected:
	struct efa_resource resource = {};
	StrictMock<MockEfa> mock_efa;

	void SetUp() override
	{
		memset(&resource, 0, sizeof(resource));

		struct fi_info *hints = efa_test_alloc_default_hints(
			FI_EP_RDM, EFA_FABRIC_NAME);
		ASSERT_NE(hints, nullptr);
		hints->caps |= FI_MSG | FI_RMA;

		ASSERT_NO_FATAL_FAILURE(
			efa_test_resource_construct(&resource, hints));
		ASSERT_NE(resource.ep, nullptr);

		if (!efa_test_device_supports_rma())
			GTEST_SKIP()
				<< "device does not support RDMA read+write";

		MockEfa::set(&mock_efa);
	}

	void TearDown() override
	{
		MockEfa::set(nullptr);
		efa_test_resource_destruct(&resource);
	}
};

TEST_F(EfaProtoReadNackWriteRecvTest, longread_write_read_nack_releases_rxe)
{
	struct efa_test_proto_rtw_read_nack_result res = {};
	uintptr_t wr_id = 0;

	EFA_EXPECT_CALL(mock_efa, efa_qp_post_send)
		.WillOnce(DoAll(SaveArg<5>(&wr_id), Return(0)));
	EFA_EXPECT_CALL(mock_efa, efa_qp_post_read).Times(0);

	ASSERT_EQ(efa_test_longread_write_read_nack_releases_rxe(
			  resource.ep, resource.av, resource.domain, &wr_id,
			  &res),
		  0);
	EXPECT_TRUE(res.nack_is_read_nack);
	EXPECT_EQ(res.nack_send_id, 7u);
	EXPECT_EQ(res.ope_list_after_nack_post, 1u);
	EXPECT_EQ(res.ope_list_after_nack_send, 0u);
}
