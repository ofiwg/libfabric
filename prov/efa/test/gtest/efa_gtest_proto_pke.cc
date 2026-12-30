/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "efa_gtest_common_helpers.h"
#include "efa_gtest_common_mocks.h"
#include "efa_gtest_common_resource.h"
#include "efa_gtest_proto_pke_utils.h"
#include <algorithm>
#include <cstring>
#include <gtest/gtest.h>
#include <rdma/fi_errno.h>
#include <string>

using testing::_;
using testing::Invoke;
using testing::NotNull;
using testing::Range;
using testing::Return;
using testing::StrictMock;
using testing::Test;
using testing::TestWithParam;
using testing::Values;
using testing::ValuesIn;
using testing::WithParamInterface;

class EfaProtoPkeTest : public Test
{
	protected:
	struct efa_resource resource = {};

	void SetUp() override
	{
		memset(&resource, 0, sizeof(resource));
		efa_test_resource_construct(
			&resource,
			efa_test_alloc_default_hints(FI_EP_RDM, EFA_FABRIC_NAME));
		ASSERT_NE(resource.ep, nullptr);
	}

	void TearDown() override
	{
		efa_test_resource_destruct(&resource);
	}
};

/* pke_release_cloned must release arbitrary length packet list correctly */
class EfaProtoPkeChainTest : public EfaProtoPkeTest,
			   public WithParamInterface<size_t>
{
};

TEST_P(EfaProtoPkeChainTest, release_cloned_frees_whole_chain)
{
	size_t n = GetParam();
	struct efa_proto_pke *head;

	head = efa_test_pke_build_unexp_chain(resource.ep, n);
	ASSERT_EQ(head == nullptr, n == 0);
	ASSERT_EQ(efa_test_ep_unexp_pool_outstanding(resource.ep), n);

	efa_test_pke_release_cloned(head);

	EXPECT_EQ(efa_test_ep_unexp_pool_outstanding(resource.ep), 0u);
}

INSTANTIATE_TEST_SUITE_P(ChainLengths, EfaProtoPkeChainTest, Range<size_t>(0, 6));

struct EfaCopyFromHmemCase {
	const char *name;
	size_t total_len;
	enum efa_test_copy_src src;
	bool cuda_api_permitted;
	bool expect_gdrcopy;
};

static constexpr size_t kTestMaxGdrcopyFromHmemSize = 4096;

class EfaProtoPkeCopyFromHmemTest : public TestWithParam<EfaCopyFromHmemCase>
{
	protected:
	struct efa_resource resource = {};
	StrictMock<MockEfa> mock_efa;
	size_t saved_max_gdrcopy_from_hmem_size = 0;

	void SetUp() override
	{
		memset(&resource, 0, sizeof(resource));
		efa_test_resource_construct(
			&resource,
			efa_test_alloc_default_hints(FI_EP_RDM, EFA_FABRIC_NAME));
		ASSERT_NE(resource.ep, nullptr);

		saved_max_gdrcopy_from_hmem_size = efa_test_get_max_gdrcopy_from_hmem_size();
		efa_test_set_max_gdrcopy_from_hmem_size(kTestMaxGdrcopyFromHmemSize);
		MockEfa::set(&mock_efa);
	}

	void TearDown() override
	{
		MockEfa::set(nullptr);
		efa_test_set_max_gdrcopy_from_hmem_size(saved_max_gdrcopy_from_hmem_size);
		efa_test_resource_destruct(&resource);
	}
};

TEST_P(EfaProtoPkeCopyFromHmemTest, selects_copy_method)
{
	const EfaCopyFromHmemCase &c = GetParam();
	struct efa_test_copy_from_hmem_result res;

	if (c.expect_gdrcopy) {
		EFA_EXPECT_CALL(mock_efa, ofi_dev_reg_copy_from_hmem_iov, _,
				EFA_TEST_COPY_HMEM_DATA_SIZE, FI_HMEM_CUDA,
				EFA_TEST_COPY_HMEM_HANDLE, _, 1u, 0u)
			.WillOnce(Return(EFA_TEST_COPY_HMEM_DATA_SIZE));
		EFA_EXPECT_CALL(mock_efa, ofi_copy_from_hmem_iov).Times(0);
	} else {
		bool host = c.src == EFA_TEST_COPY_SRC_HOST;

		EFA_EXPECT_CALL(mock_efa, ofi_copy_from_hmem_iov, _,
				EFA_TEST_COPY_HMEM_DATA_SIZE,
				host ? FI_HMEM_SYSTEM : FI_HMEM_CUDA,
				host ? 0u : EFA_TEST_COPY_HMEM_DEVICE, _, 1u, 0u)
			.WillOnce(Return(EFA_TEST_COPY_HMEM_DATA_SIZE));
		EFA_EXPECT_CALL(mock_efa, ofi_dev_reg_copy_from_hmem_iov)
			.Times(0);
	}

	efa_test_selects_copy_method(resource.ep, resource.av, c.total_len,
				     c.src, c.cuda_api_permitted,
				     &res);

	EXPECT_EQ(res.ret, 0);
	EXPECT_EQ(res.payload_size, EFA_TEST_COPY_HMEM_DATA_SIZE);
	EXPECT_TRUE(res.payload_in_wiredata);
}

static const EfaCopyFromHmemCase kCopyFromHmemCases[] = {
	{"gdrcopy_at_max_size", kTestMaxGdrcopyFromHmemSize,
	 EFA_TEST_COPY_SRC_CUDA_GDRCOPY, true, true},
	{"cudamemcpy_above_max_size", kTestMaxGdrcopyFromHmemSize + 1,
	 EFA_TEST_COPY_SRC_CUDA_GDRCOPY, true, false},
	{"gdrcopy_above_max_size_without_cuda_api",
	 kTestMaxGdrcopyFromHmemSize + 1, EFA_TEST_COPY_SRC_CUDA_GDRCOPY, false,
	 true},
	{"cudamemcpy_without_gdrcopy_handle", kTestMaxGdrcopyFromHmemSize,
	 EFA_TEST_COPY_SRC_CUDA, true, false},
	{"host_memory_uses_memcpy", kTestMaxGdrcopyFromHmemSize,
	 EFA_TEST_COPY_SRC_HOST, true, false},
};

INSTANTIATE_TEST_SUITE_P(
	, EfaProtoPkeCopyFromHmemTest, ValuesIn(kCopyFromHmemCases),
	[](const testing::TestParamInfo<EfaCopyFromHmemCase> &info) {
		return std::string(info.param.name);
	});

/*
 * A packet whose data spans iovs that are not copied the same way copies each
 * iov with its own registration; iovs of one registration are copied together.
 */
class EfaProtoPkeCopyTwoIovsTest : public EfaProtoPkeCopyFromHmemTest
{
};

TEST_F(EfaProtoPkeCopyTwoIovsTest, host_then_cuda_copies_each_iov_with_its_iface)
{
	struct efa_test_copy_from_hmem_result res;
	testing::InSequence seq;

	EFA_EXPECT_CALL(mock_efa, ofi_copy_from_hmem_iov, _,
			EFA_TEST_COPY_IOV0_SIZE, FI_HMEM_SYSTEM, 0u, _, 1u, 0u)
		.WillOnce(Return(EFA_TEST_COPY_IOV0_SIZE));
	EFA_EXPECT_CALL(mock_efa, ofi_copy_from_hmem_iov, _,
			EFA_TEST_COPY_IOV1_SIZE, FI_HMEM_CUDA,
			EFA_TEST_COPY_HMEM_DEVICE, _, 1u, 0u)
		.WillOnce(Return(EFA_TEST_COPY_IOV1_SIZE));
	EFA_EXPECT_CALL(mock_efa, ofi_dev_reg_copy_from_hmem_iov).Times(0);

	efa_test_copy_two_iovs(resource.ep, resource.av,
			       EFA_TEST_COPY_IOVS_HOST_THEN_CUDA, &res);

	EXPECT_EQ(res.ret, 0);
	EXPECT_EQ(res.payload_size, EFA_TEST_COPY_HMEM_DATA_SIZE);
	EXPECT_TRUE(res.payload_in_wiredata);
}

TEST_F(EfaProtoPkeCopyTwoIovsTest, two_gdrcopy_mrs_use_each_handle)
{
	struct efa_test_copy_from_hmem_result res;
	testing::InSequence seq;

	EFA_EXPECT_CALL(mock_efa, ofi_dev_reg_copy_from_hmem_iov, _,
			EFA_TEST_COPY_IOV0_SIZE, FI_HMEM_CUDA,
			EFA_TEST_COPY_HMEM_HANDLE, _, 1u, 0u)
		.WillOnce(Return(EFA_TEST_COPY_IOV0_SIZE));
	EFA_EXPECT_CALL(mock_efa, ofi_dev_reg_copy_from_hmem_iov, _,
			EFA_TEST_COPY_IOV1_SIZE, FI_HMEM_CUDA,
			EFA_TEST_COPY_HMEM_HANDLE2, _, 1u, 0u)
		.WillOnce(Return(EFA_TEST_COPY_IOV1_SIZE));
	EFA_EXPECT_CALL(mock_efa, ofi_copy_from_hmem_iov).Times(0);

	efa_test_copy_two_iovs(resource.ep, resource.av,
			       EFA_TEST_COPY_IOVS_TWO_GDRCOPY_MRS, &res);

	EXPECT_EQ(res.ret, 0);
	EXPECT_EQ(res.payload_size, EFA_TEST_COPY_HMEM_DATA_SIZE);
}

TEST_F(EfaProtoPkeCopyTwoIovsTest, one_gdrcopy_mr_copies_iovs_together)
{
	struct efa_test_copy_from_hmem_result res;

	EFA_EXPECT_CALL(mock_efa, ofi_dev_reg_copy_from_hmem_iov, _,
			EFA_TEST_COPY_HMEM_DATA_SIZE, FI_HMEM_CUDA,
			EFA_TEST_COPY_HMEM_HANDLE, _, 2u, 0u)
		.WillOnce(Return(EFA_TEST_COPY_HMEM_DATA_SIZE));
	EFA_EXPECT_CALL(mock_efa, ofi_copy_from_hmem_iov).Times(0);

	efa_test_copy_two_iovs(resource.ep, resource.av,
			       EFA_TEST_COPY_IOVS_ONE_GDRCOPY_MR, &res);

	EXPECT_EQ(res.ret, 0);
	EXPECT_EQ(res.payload_size, EFA_TEST_COPY_HMEM_DATA_SIZE);
}

TEST_F(EfaProtoPkeCopyTwoIovsTest, copy_error_is_returned)
{
	struct efa_test_copy_from_hmem_result res;
	testing::InSequence seq;

	EFA_EXPECT_CALL(mock_efa, ofi_copy_from_hmem_iov, _,
			EFA_TEST_COPY_IOV0_SIZE, FI_HMEM_SYSTEM, 0u, _, 1u, 0u)
		.WillOnce(Return(EFA_TEST_COPY_IOV0_SIZE));
	EFA_EXPECT_CALL(mock_efa, ofi_copy_from_hmem_iov, _,
			EFA_TEST_COPY_IOV1_SIZE, FI_HMEM_CUDA,
			EFA_TEST_COPY_HMEM_DEVICE, _, 1u, 0u)
		.WillOnce(Return(-FI_EFAULT));

	efa_test_copy_two_iovs(resource.ep, resource.av,
			       EFA_TEST_COPY_IOVS_HOST_THEN_CUDA, &res);

	EXPECT_EQ(res.ret, -FI_EFAULT);
}

TEST_F(EfaProtoPkeCopyTwoIovsTest, short_copy_is_an_error)
{
	struct efa_test_copy_from_hmem_result res;
	testing::InSequence seq;

	EFA_EXPECT_CALL(mock_efa, ofi_copy_from_hmem_iov, _,
			EFA_TEST_COPY_IOV0_SIZE, FI_HMEM_SYSTEM, 0u, _, 1u, 0u)
		.WillOnce(Return(EFA_TEST_COPY_IOV0_SIZE));
	EFA_EXPECT_CALL(mock_efa, ofi_copy_from_hmem_iov, _,
			EFA_TEST_COPY_IOV1_SIZE, FI_HMEM_CUDA,
			EFA_TEST_COPY_HMEM_DEVICE, _, 1u, 0u)
		.WillOnce(Return(EFA_TEST_COPY_IOV1_SIZE - 1));

	efa_test_copy_two_iovs(resource.ep, resource.av,
			       EFA_TEST_COPY_IOVS_HOST_THEN_CUDA, &res);

	EXPECT_EQ(res.ret, -FI_EIO);
}

class EfaProtoPkeQueuedCopyTest : public TestWithParam<size_t>
{
	protected:
	struct efa_resource resource = {};
	StrictMock<MockEfa> mock_efa;
	size_t saved_max_queued_copy = 0;

	void SetUp() override
	{
		struct fi_info *hints;

		saved_max_queued_copy = efa_test_get_max_queued_copy();
		efa_test_set_max_queued_copy(GetParam());

		memset(&resource, 0, sizeof(resource));
		hints = efa_test_alloc_default_hints(FI_EP_RDM, EFA_FABRIC_NAME);
		ASSERT_NE(hints, nullptr);
		hints->rx_attr->size = 4;
		efa_test_resource_construct(&resource, hints);
		ASSERT_NE(resource.ep, nullptr);
		MockEfa::set(&mock_efa);
	}

	void TearDown() override
	{
		MockEfa::set(nullptr);
		efa_test_resource_destruct(&resource);
		efa_test_set_max_queued_copy(saved_max_queued_copy);
	}
};

TEST_P(EfaProtoPkeQueuedCopyTest, raises_rx_size_to_minimum)
{
	size_t max_queued_copy = GetParam();
	size_t rx_size = 0;
	size_t len = sizeof(rx_size);

	ASSERT_EQ(fi_getopt(&resource.ep->fid, FI_OPT_ENDPOINT, FI_OPT_RX_SIZE,
			    &rx_size, &len),
		  0);
	EXPECT_EQ(rx_size,
		  std::min(efa_test_device_max_rx_size(),
			   efa_test_get_internal_rx_refill_threshold() +
				   max_queued_copy));
}

TEST_P(EfaProtoPkeQueuedCopyTest, flushes_when_queue_full)
{
	size_t max_queued_copy = GetParam();
	struct efa_test_queued_copy_step steps[EFA_TEST_QUEUED_COPY_MAX_PKTS];
	size_t i;

	EFA_EXPECT_CALL(mock_efa, ofi_copy_to_hmem_iov, FI_HMEM_ROCR,
			EFA_TEST_COPY_HMEM_DEVICE, _, 1u, _, _,
			EFA_TEST_COPY_HMEM_DATA_SIZE)
		.Times((int) max_queued_copy)
		.WillRepeatedly(Return(EFA_TEST_COPY_HMEM_DATA_SIZE));

	ASSERT_EQ(efa_test_flushes_when_queue_full(resource.ep, max_queued_copy,
						   steps),
		  0);

	for (i = 0; i + 1 < max_queued_copy; i++) {
		EXPECT_EQ(steps[i].ret, 0);
		EXPECT_EQ(steps[i].queued_copy_num, (int) (i + 1));
		EXPECT_EQ(steps[i].bytes_copied, 0u);
		EXPECT_EQ(steps[i].bytes_queued_blocking_copy,
			  (i + 1) * EFA_TEST_COPY_HMEM_DATA_SIZE);
		EXPECT_EQ(steps[i].rx_pkts_released, 0u);
	}

	EXPECT_EQ(steps[i].ret, 0);
	EXPECT_EQ(steps[i].queued_copy_num, 0);
	EXPECT_EQ(steps[i].bytes_copied,
		  max_queued_copy * EFA_TEST_COPY_HMEM_DATA_SIZE);
	EXPECT_EQ(steps[i].bytes_queued_blocking_copy, 0u);
	EXPECT_EQ(steps[i].rx_pkts_released, max_queued_copy);
}

INSTANTIATE_TEST_SUITE_P(
	, EfaProtoPkeQueuedCopyTest, Values((size_t) 1, (size_t) 4),
	[](const testing::TestParamInfo<size_t> &info) {
		return "max_queued_copy_" + std::to_string(info.param);
	});

class EfaProtoPkeRtaTest : public TestWithParam<enum fi_op>
{
	protected:
	struct efa_resource resource = {};
	StrictMock<MockEfa> mock_efa;
	fi_addr_t peer_addr = FI_ADDR_NOTAVAIL;

	void SetUp() override
	{
		struct fi_info *hints;

		memset(&resource, 0, sizeof(resource));
		hints = efa_test_alloc_default_hints(
			FI_EP_RDM, EFA_FABRIC_NAME);
		ASSERT_NE(hints, nullptr);
		hints->caps |= FI_ATOMIC;
		efa_test_resource_construct(&resource, hints);
		ASSERT_NE(resource.ep, nullptr);
		ASSERT_EQ(efa_test_av_insert_self(
				  resource.ep, resource.av, &peer_addr),
			  1);
		MockEfa::set(&mock_efa);
	}

	void TearDown() override
	{
		MockEfa::set(nullptr);
		efa_test_resource_destruct(&resource);
	}

	void expect_hmem_copies()
	{
		EFA_EXPECT_CALL(mock_efa, efa_copy_from_hmem, NotNull(), _, _,
				1u)
			.WillOnce(Invoke([](void *, void *dest, const void *src,
					    size_t size) {
				std::memcpy(dest, src, size);
				return 0;
			}));
		EFA_EXPECT_CALL(mock_efa, efa_copy_to_hmem, NotNull(), _, _, 1u)
			.WillOnce(Invoke([](void *, void *dest, const void *src,
					    size_t size) {
				std::memcpy(dest, src, size);
				return 0;
			}));
	}

	void expect_clean(const struct efa_test_rta_responder_result &res)
	{
		EXPECT_EQ(res.ope_count, 0u);
		EXPECT_EQ(res.tx_pkt_pool_used, 0u);
		EXPECT_EQ(res.rxe_pool_used, 0u);
		EXPECT_EQ(res.atomrsp_pool_used, 0u);
		EXPECT_EQ(res.unexp_pool_used, 0u);
		EXPECT_EQ(res.outstanding_tx_ops, 0u);
	}

	void expect_rejected(enum efa_test_rta_malformed malformed)
	{
		struct efa_test_rta_responder_result res = {};

		EFA_EXPECT_CALL(mock_efa, efa_copy_from_hmem).Times(0);
		EFA_EXPECT_CALL(mock_efa, efa_copy_to_hmem).Times(0);
		EFA_EXPECT_CALL(mock_efa, efa_qp_post_send).Times(0);

		ASSERT_EQ(efa_test_rta_responder_rejects_malformed(
				  resource.ep, resource.domain, peer_addr,
				  GetParam(), malformed, &res),
			  0);
		EXPECT_EQ(res.ret, -FI_ETRUNC);
		EXPECT_EQ(res.target, 1);
		EXPECT_GT(res.eq_read_ret, 0);
		EXPECT_EQ(res.eq_err, FI_ETRUNC);
		EXPECT_TRUE(res.eq_bad_length);
		expect_clean(res);
	}
};

TEST_P(EfaProtoPkeRtaTest, responder_uses_verified_mr_desc)
{
	enum fi_op op = GetParam();
	struct efa_test_rta_responder_result res = {};

	expect_hmem_copies();
	if (op == FI_ATOMIC_WRITE)
		EFA_EXPECT_CALL(mock_efa, efa_qp_post_send).Times(0);
	else
		EFA_EXPECT_CALL(mock_efa, efa_qp_post_send)
			.WillOnce(Return(0));

	ASSERT_EQ(efa_test_rta_responder_uses_verified_mr_desc(
			  resource.ep, resource.domain, peer_addr, op, &res),
		  0);
	EXPECT_EQ(res.registered_iface, FI_HMEM_SYSTEM);
	EXPECT_EQ(res.ret, 0);
	EXPECT_EQ(res.target, op == FI_SUM ? 3 : 2);
	EXPECT_EQ(res.response_valid, op != FI_ATOMIC_WRITE);
	if (op != FI_ATOMIC_WRITE) {
		EXPECT_EQ(res.response, 1);
		EXPECT_EQ(res.response_recv_id, EFA_TEST_RTA_RECV_ID);
	}
	EXPECT_EQ(res.eq_read_ret, -FI_EAGAIN);
	expect_clean(res);
}

TEST_P(EfaProtoPkeRtaTest, responder_rejects_truncated_packet)
{
	expect_rejected(EFA_TEST_RTA_TRUNCATED);
}

TEST_P(EfaProtoPkeRtaTest, responder_rejects_iov_count_over_limit)
{
	expect_rejected(EFA_TEST_RTA_IOV_COUNT_OVER_LIMIT);
}

TEST_P(EfaProtoPkeRtaTest, responder_rejects_len_over_operand)
{
	expect_rejected(EFA_TEST_RTA_LEN_OVER_OPERAND);
}

INSTANTIATE_TEST_SUITE_P(
	, EfaProtoPkeRtaTest,
	Values(FI_ATOMIC_WRITE, FI_SUM, FI_CSWAP),
	[](const testing::TestParamInfo<enum fi_op> &info) {
		switch (info.param) {
		case FI_ATOMIC_WRITE:
			return "write";
		case FI_SUM:
			return "fetch";
		default:
			return "compare";
		}
	});
