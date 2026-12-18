/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "efa_gtest_common_helpers.h"
#include "efa_gtest_common_resource.h"
#include "efa_gtest_wr_utils.h"
#include "efa_gtest_xpu_addr_utils.h"
#include <gtest/gtest.h>
#include <rdma/fi_rma.h>
#include <rdma/fi_trigger.h>
#include <rdma/fi_wr.h>
#include <rdma/fi_xpu.h>
#include "fi_xpu_device_efa.h"
#include <rdma/fi_xpu_device.h>
#include <cstring>
#include <endian.h>
#include <string>
#include <vector>

using testing::Test;
using testing::TestWithParam;
using testing::Values;

#define EFA_TEST_XPU_WR_SEG_LEN 4096
#define XPU_TEST_SQ_ENTRIES	32u
#define XPU_TEST_SQ_ENTRY_SIZE	64u
#define XPU_TEST_SQ_MAX_BATCH	8u
#define XPU_TEST_SQ_SHIFT	5
#define XPU_TEST_RQ_ENTRIES	64u
#define XPU_TEST_RQ_ENTRY_SIZE	16u
#define XPU_TEST_RQ_MAX_BATCH	16u
#define XPU_TEST_RQ_SHIFT	6

class EfaXpuWrTestBase
{
	protected:
	struct efa_resource resource = {};
	struct fid_xpu_ctx *xpu_ctx = nullptr;
	fi_addr_t peer_addr = FI_ADDR_NOTAVAIL;
	struct fid_mr *local_mr = nullptr;
	uint8_t *local_buf = nullptr;
	struct efa_xpu_peer xpu_peer = {};
	struct efa_xpu_desc xpu_desc = {};
	struct fid_xpu_ep ep_handle = {};
	struct efa_xpu_ep dev_ep = {};
	std::vector<uint8_t> sq_ring;
	std::vector<uint8_t> rq_ring;
	uint32_t sq_db = 0;
	uint32_t rq_db = 0;
	uint32_t sq_done_cnt = 0;
	uint32_t rq_done_cnt = 0;

	std::vector<uint8_t> dev_wr;
	struct iovec iovs[2] = {};
	void *dev_descs[2] = {};
	struct fi_rma_iov rma_iov = {};
	struct fi_op_msg dev_msg = {};
	struct fi_op_rma dev_rma = {};
	struct fi_wr_attr dev_attr = {};
	size_t dev_len = 0;

	void construct()
	{
		struct fi_xpu_attr attr = {};
		size_t len;
		struct fi_info *hints = efa_test_alloc_default_hints(
			FI_EP_RDM, EFA_DIRECT_FABRIC_NAME);

		ASSERT_NE(hints, nullptr);
		efa_test_resource_construct(&resource, hints);
		ASSERT_NE(resource.ep, nullptr);

		attr.iface = FI_HMEM_SYSTEM;
		ASSERT_EQ(fi_xpu_ctx(resource.domain, &attr, &xpu_ctx, NULL), 0);

		local_buf = (uint8_t *) calloc(2 * EFA_TEST_XPU_WR_SEG_LEN, 1);
		ASSERT_NE(local_buf, nullptr);
		ASSERT_EQ(fi_mr_reg(resource.domain, local_buf,
				    2 * EFA_TEST_XPU_WR_SEG_LEN,
				    FI_SEND | FI_RECV, 0, 0, 0, &local_mr,
				    NULL),
			  0);

		ASSERT_EQ(efa_test_xpu_av_insert_peer(resource.ep, resource.av,
						      0x4321, 0xabcdef,
						      &peer_addr),
			  1);

		len = sizeof(xpu_peer);
		ASSERT_EQ(fi_av_lookup2(resource.av, peer_addr, &xpu_peer,
					&len, FI_XPU, xpu_ctx),
			  0);
		len = sizeof(xpu_desc);
		ASSERT_EQ(fi_mr_get_xpu_desc(local_mr, &xpu_desc, &len, FI_XPU,
					     xpu_ctx),
			  0);

		sq_ring.assign(XPU_TEST_SQ_ENTRIES * 2 * XPU_TEST_SQ_ENTRY_SIZE, 0);
		rq_ring.assign(XPU_TEST_RQ_ENTRIES * XPU_TEST_RQ_ENTRY_SIZE, 0);
		dev_ep.version = fi_version();
		dev_ep.sq.queue_mask = XPU_TEST_SQ_ENTRIES - 1;
		dev_ep.sq.queue_size_shift = XPU_TEST_SQ_SHIFT;
		dev_ep.sq.max_batch = XPU_TEST_SQ_MAX_BATCH;
		dev_ep.sq.entry_size = XPU_TEST_SQ_ENTRY_SIZE;
		dev_ep.sq.buf = sq_ring.data();
		dev_ep.sq.db = &sq_db;
		dev_ep.sq.done = &sq_done_cnt;
		dev_ep.sq.depth = 1u << 30;
		dev_ep.rq.queue_mask = XPU_TEST_RQ_ENTRIES - 1;
		dev_ep.rq.queue_size_shift = XPU_TEST_RQ_SHIFT;
		dev_ep.rq.max_batch = XPU_TEST_RQ_MAX_BATCH;
		dev_ep.rq.entry_size = XPU_TEST_RQ_ENTRY_SIZE;
		dev_ep.rq.buf = rq_ring.data();
		dev_ep.rq.db = &rq_db;
		dev_ep.rq.done = &rq_done_cnt;
		dev_ep.rq.depth = 1u << 30;
		ep_handle.fid.prov_id = FI_XPU_PROV_EFA;
		ep_handle.fid.prov_ctx = (uint64_t) (uintptr_t) &dev_ep;
	}

	void fill_iovs(size_t count, size_t seg_len)
	{
		for (size_t i = 0; i < count; i++) {
			iovs[i].iov_base = local_buf + i * seg_len;
			iovs[i].iov_len = seg_len;
			dev_descs[i] = &xpu_desc;
		}
	}

	void build_send(uint64_t flags = 0, size_t count = 1,
			size_t seg_len = EFA_TEST_XPU_WR_SEG_LEN,
			uint64_t data = 0)
	{
		fill_iovs(count, seg_len);

		memset(&dev_msg, 0, sizeof(dev_msg));
		dev_msg.msg.msg_iov = iovs;
		dev_msg.msg.desc = dev_descs;
		dev_msg.msg.iov_count = count;
		dev_msg.msg.addr = (fi_addr_t) (uintptr_t) &xpu_peer;
		dev_msg.msg.data = data;
		dev_msg.flags = flags;

		memset(&dev_attr, 0, sizeof(dev_attr));
		dev_attr.op_type = FI_OP_SEND;
		dev_attr.op.msg = &dev_msg;

		reset_wr(efa_test_wr_tx_size());
	}

	void build_rma(enum fi_op_type op_type, uint64_t flags = 0,
		       uint64_t data = 0)
	{
		fill_iovs(1, EFA_TEST_XPU_WR_SEG_LEN);

		rma_iov.addr = (uint64_t) (local_buf + EFA_TEST_XPU_WR_SEG_LEN);
		rma_iov.len = EFA_TEST_XPU_WR_SEG_LEN;
		rma_iov.key = fi_mr_key(local_mr);

		memset(&dev_rma, 0, sizeof(dev_rma));
		dev_rma.msg.msg_iov = iovs;
		dev_rma.msg.desc = dev_descs;
		dev_rma.msg.iov_count = 1;
		dev_rma.msg.addr = (fi_addr_t) (uintptr_t) &xpu_peer;
		dev_rma.msg.rma_iov = &rma_iov;
		dev_rma.msg.rma_iov_count = 1;
		dev_rma.msg.data = data;
		dev_rma.flags = flags;

		memset(&dev_attr, 0, sizeof(dev_attr));
		dev_attr.op_type = op_type;
		dev_attr.op.rma = &dev_rma;

		reset_wr(efa_test_wr_tx_size());
	}

	void build_recv(size_t count = 1, bool provide_desc = true)
	{
		fill_iovs(count, EFA_TEST_XPU_WR_SEG_LEN / 2);

		memset(&dev_msg, 0, sizeof(dev_msg));
		dev_msg.msg.msg_iov = iovs;
		dev_msg.msg.desc = provide_desc ? dev_descs : nullptr;
		dev_msg.msg.iov_count = count;

		memset(&dev_attr, 0, sizeof(dev_attr));
		dev_attr.op_type = FI_OP_RECV;
		dev_attr.op.msg = &dev_msg;

		reset_wr(efa_test_wr_rx_size(count));
	}

	void reset_wr(size_t size)
	{
		dev_len = size;
		dev_wr.assign(size, 0);
	}

	void expect_peer()
	{
		uint16_t ahn, qpn;
		uint32_t qkey;

		efa_test_wr_tx_ud_addr(dev_wr.data(), &ahn, &qpn, &qkey);
		EXPECT_EQ(ahn, xpu_peer.ahn);
		EXPECT_EQ(qpn, xpu_peer.remote_qpn);
		EXPECT_EQ(qkey, xpu_peer.remote_qkey);
	}

	void expect_sge(enum fi_op_type op_type, size_t index,
			const struct iovec &iov)
	{
		uint64_t addr;
		uint32_t len, lkey;

		efa_test_wr_tx_sge(dev_wr.data(), op_type, index, &addr, &len,
				   &lkey);
		EXPECT_EQ(addr, (uint64_t) (uintptr_t) iov.iov_base);
		EXPECT_EQ(len, iov.iov_len);
		EXPECT_EQ(lkey, xpu_desc.lkey);
	}

	void teardown()
	{
		if (local_mr) {
			EXPECT_EQ(fi_close(&local_mr->fid), 0);
			local_mr = nullptr;
		}
		free(local_buf);
		local_buf = nullptr;

		if (xpu_ctx) {
			EXPECT_EQ(fi_close(&xpu_ctx->fid), 0);
			xpu_ctx = nullptr;
		}

		efa_test_resource_destruct(&resource);
	}
};

class EfaXpuWrTest : public EfaXpuWrTestBase, public Test
{
	protected:
	void SetUp() override { ASSERT_NO_FATAL_FAILURE(construct()); }
	void TearDown() override { teardown(); }
};

TEST_F(EfaXpuWrTest, prepare_send_formats_send_wqe)
{
	build_send();

	ASSERT_EQ(fi_xpu_wr_prepare(&ep_handle, &dev_attr, dev_wr.data(),
				    &dev_len, FI_XPU_WORK_ITEM, 0),
		  0);
	EXPECT_EQ(dev_len, efa_test_wr_tx_size());
	EXPECT_EQ(efa_test_wr_tx_op_type(dev_wr.data()),
		  efa_test_wr_op_type_send());
	EXPECT_EQ(efa_test_wr_tx_is_inline(dev_wr.data()), 0);
	EXPECT_EQ(efa_test_wr_tx_length(dev_wr.data()), 1);
	expect_peer();
	expect_sge(FI_OP_SEND, 0, iovs[0]);
	EXPECT_EQ(efa_test_wr_tx_has_imm(dev_wr.data()), 0);
}

TEST_F(EfaXpuWrTest, prepare_rejects_too_small_buffer)
{
	build_send();
	dev_len = efa_test_wr_tx_size() - 1;

	EXPECT_EQ(fi_xpu_wr_prepare(&ep_handle, &dev_attr, dev_wr.data(),
				    &dev_len, FI_XPU_WORK_ITEM, 0),
		  -FI_ETOOSMALL);
	EXPECT_EQ(dev_wr, std::vector<uint8_t>(dev_wr.size(), 0));
}

TEST_F(EfaXpuWrTest, prepare_rejects_unsupported_op_type)
{
	build_send();
	dev_attr.op_type = FI_OP_ATOMIC;

	EXPECT_EQ(fi_xpu_wr_prepare(&ep_handle, &dev_attr, dev_wr.data(),
				    &dev_len, FI_XPU_WORK_ITEM, 0),
		  -FI_ENOSYS);
}

struct efa_test_xpu_wr_rma_op {
	enum fi_op_type op_type;
	const char *name;
};

class EfaXpuWrRmaTest : public EfaXpuWrTestBase,
			public TestWithParam<efa_test_xpu_wr_rma_op>
{
	protected:
	void SetUp() override { ASSERT_NO_FATAL_FAILURE(construct()); }
	void TearDown() override { teardown(); }
};

TEST_P(EfaXpuWrRmaTest, prepare_rma_formats_rdma_op_type)
{
	int expected_op_type;

	build_rma(GetParam().op_type);

	expected_op_type = GetParam().op_type == FI_OP_WRITE
				   ? efa_test_wr_op_type_rdma_write()
				   : efa_test_wr_op_type_rdma_read();

	ASSERT_EQ(fi_xpu_wr_prepare(&ep_handle, &dev_attr, dev_wr.data(),
				    &dev_len, FI_XPU_WORK_ITEM, 0),
		  0);
	EXPECT_EQ(dev_len, efa_test_wr_tx_size());
	EXPECT_EQ(efa_test_wr_tx_op_type(dev_wr.data()), expected_op_type);
	expect_peer();
	expect_sge(GetParam().op_type, 0, iovs[0]);
}

INSTANTIATE_TEST_SUITE_P(
	, EfaXpuWrRmaTest,
	Values(efa_test_xpu_wr_rma_op{FI_OP_WRITE, "write"},
	       efa_test_xpu_wr_rma_op{FI_OP_READ, "read"}),
	[](const testing::TestParamInfo<efa_test_xpu_wr_rma_op> &info) {
		return std::string(info.param.name);
	});

TEST_F(EfaXpuWrTest, prepare_recv_formats_rx_descs)
{
	uint64_t addr;
	uint16_t len;
	uint32_t lkey;

	build_recv();

	ASSERT_EQ(fi_xpu_wr_prepare(&ep_handle, &dev_attr, dev_wr.data(),
				    &dev_len, FI_XPU_WORK_ITEM, 0),
		  0);
	efa_test_wr_rx_desc(dev_wr.data(), 0, &addr, &len, &lkey);
	EXPECT_EQ(addr, (uint64_t) (uintptr_t) iovs[0].iov_base);
	EXPECT_EQ(len, iovs[0].iov_len);
	EXPECT_EQ(lkey, xpu_desc.lkey);
}

/*
 * A receive with two buffers is formatted as two descriptors, FIRST on the
 * first only and LAST on the last only, as the host formats them.
 */
TEST_F(EfaXpuWrTest, prepare_recv_marks_only_the_first_descriptor_first)
{
	const struct efa_io_rx_desc *rqe;

	build_recv(2);

	ASSERT_EQ(fi_xpu_wr_prepare(&ep_handle, &dev_attr, dev_wr.data(),
				    &dev_len, FI_XPU_WORK_ITEM, 0),
		  0);
	EXPECT_EQ(dev_len, efa_test_wr_rx_size(2));
	rqe = (const struct efa_io_rx_desc *) dev_wr.data();
	EXPECT_TRUE(rqe[0].lkey_ctrl & EFA_IO_RX_DESC_FIRST_MASK);
	EXPECT_FALSE(rqe[0].lkey_ctrl & EFA_IO_RX_DESC_LAST_MASK);
	EXPECT_FALSE(rqe[1].lkey_ctrl & EFA_IO_RX_DESC_FIRST_MASK);
	EXPECT_TRUE(rqe[1].lkey_ctrl & EFA_IO_RX_DESC_LAST_MASK);
}

TEST_F(EfaXpuWrTest, prepare_recv_rejects_too_small_buffer)
{
	build_recv();
	dev_len = efa_test_wr_rx_size(1) - 1;

	EXPECT_EQ(fi_xpu_wr_prepare(&ep_handle, &dev_attr, dev_wr.data(),
				    &dev_len, FI_XPU_WORK_ITEM, 0),
		  -FI_ETOOSMALL);
}

TEST_F(EfaXpuWrTest, prepare_recv_rejects_missing_desc)
{
	build_recv(1, false);

	EXPECT_EQ(fi_xpu_wr_prepare(&ep_handle, &dev_attr, dev_wr.data(),
				    &dev_len, FI_XPU_WORK_ITEM, 0),
		  -FI_EINVAL);
}

TEST_F(EfaXpuWrTest, prepare_rejects_unsupported_flags)
{
	build_send(FI_MULTI_RECV);

	EXPECT_EQ(fi_xpu_wr_prepare(&ep_handle, &dev_attr, dev_wr.data(),
				    &dev_len, FI_XPU_WORK_ITEM, 0),
		  -FI_EBADFLAGS);
}

TEST_F(EfaXpuWrTest, prepare_send_rejects_high_pps)
{
	build_send(FI_EFA_WR_HIGH_PPS);

	EXPECT_EQ(fi_xpu_wr_prepare(&ep_handle, &dev_attr, dev_wr.data(),
				    &dev_len, FI_XPU_WORK_ITEM, 0),
		  -FI_EBADFLAGS);
}

TEST_P(EfaXpuWrRmaTest, prepare_rma_high_pps_applies_to_write_only)
{
	int expected;

	build_rma(GetParam().op_type, FI_EFA_WR_HIGH_PPS);
	expected = GetParam().op_type == FI_OP_WRITE ? 0 : -FI_EBADFLAGS;

	EXPECT_EQ(fi_xpu_wr_prepare(&ep_handle, &dev_attr, dev_wr.data(),
				    &dev_len, FI_XPU_WORK_ITEM, 0),
		  expected);
}

TEST_F(EfaXpuWrTest, queue_tx_rejects_null_wr)
{
	EXPECT_EQ(fi_xpu_wr_queue_tx(&ep_handle, nullptr, nullptr,
				     FI_XPU_WORK_ITEM, 0),
		  -FI_EINVAL);
}

TEST_F(EfaXpuWrTest, queue_tx_posts_prepared_send_without_ringing)
{
	build_send();
	ASSERT_EQ(fi_xpu_wr_prepare(&ep_handle, &dev_attr, dev_wr.data(),
				    &dev_len, FI_XPU_WORK_ITEM, 0),
		  0);

	ASSERT_EQ(fi_xpu_wr_queue_tx(&ep_handle, dev_wr.data(), nullptr,
				     FI_XPU_WORK_ITEM, 0),
		  0);

	EXPECT_EQ(efa_test_wr_tx_op_type(sq_ring.data()),
		  efa_test_wr_op_type_send());
	EXPECT_EQ(sq_db, 0u);
}

TEST_F(EfaXpuWrTest, queue_recv_rejects_null_wr)
{
	EXPECT_EQ(fi_xpu_wr_queue_recv(&ep_handle, nullptr, nullptr,
				       FI_XPU_WORK_ITEM, 0),
		  -FI_EINVAL);
}

TEST_F(EfaXpuWrTest, queue_recv_posts_prepared_recv)
{
	uint64_t addr;
	uint16_t len;
	uint32_t lkey;

	build_recv();
	ASSERT_EQ(fi_xpu_wr_prepare(&ep_handle, &dev_attr, dev_wr.data(),
				    &dev_len, FI_XPU_WORK_ITEM, 0),
		  0);

	ASSERT_EQ(fi_xpu_wr_queue_recv(&ep_handle, dev_wr.data(), nullptr,
				       FI_XPU_WORK_ITEM, 0),
		  0);

	efa_test_wr_rx_desc(rq_ring.data(), 0, &addr, &len, &lkey);
	EXPECT_EQ(addr, (uint64_t) (uintptr_t) iovs[0].iov_base);
	EXPECT_EQ(len, iovs[0].iov_len);
	EXPECT_EQ(lkey, xpu_desc.lkey);
}

TEST_F(EfaXpuWrTest, queue_recv_rejects_multi_segment_request)
{
	build_recv(2);
	ASSERT_EQ(fi_xpu_wr_prepare(&ep_handle, &dev_attr, dev_wr.data(),
				    &dev_len, FI_XPU_WORK_ITEM, 0),
		  0);

	EXPECT_EQ(fi_xpu_wr_queue_recv(&ep_handle, dev_wr.data(), nullptr,
				       FI_XPU_WORK_ITEM, 0),
		  -FI_EOPNOTSUPP);
}

TEST_F(EfaXpuWrTest, queue_tx_on_a_wide_queue_strides_and_keeps_the_whole_request)
{
	const size_t wide = 2 * XPU_TEST_SQ_ENTRY_SIZE;

	dev_ep.sq.entry_size = wide;
	build_send();
	ASSERT_EQ(fi_xpu_wr_prepare(&ep_handle, &dev_attr, dev_wr.data(),
				    &dev_len, FI_XPU_WORK_ITEM, 0),
		  0);
	dev_wr[wide - 1] = 0xab;

	ASSERT_EQ(fi_xpu_wr_queue_tx(&ep_handle, dev_wr.data(), nullptr,
				     FI_XPU_WORK_ITEM, 0),
		  0);
	ASSERT_EQ(fi_xpu_wr_queue_tx(&ep_handle, dev_wr.data(), nullptr,
				     FI_XPU_WORK_ITEM, 0),
		  0);

	EXPECT_EQ(sq_ring[wide - 1], 0xab);
	EXPECT_EQ(efa_test_wr_tx_op_type(sq_ring.data() + wide),
		  efa_test_wr_op_type_send());
	EXPECT_EQ(sq_ring[2 * wide - 1], 0xab);
}
