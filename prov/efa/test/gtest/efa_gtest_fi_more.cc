/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All
 * rights reserved. */

/*
 * FI_MORE on the transmit path: a work request must be staged without notifying
 * the device, and a later post without FI_MORE must submit the whole batch.
 *
 * Both arms of the efa_qp_post_* dispatch implement that same contract, so the
 * tests are written once and parameterized over the backend. Only where the
 * submission is observed differs: the direct data path rings the send queue
 * doorbell, the rdma-core path calls ibv_wr_complete, and efa_test_dp_probe
 * hides which of the two it is watching.
 *
 * These are the straight-through cases. EfaProtoOpeQueuedFiMoreTest in
 * efa_gtest_proto_ope.cc covers the different claim that an op queued in software
 * must not carry a stale FI_MORE when it is later reposted.
 */

#include "efa_gtest_common_helpers.h"
#include "efa_gtest_common_resource.h"
#include "efa_gtest_fi_more_helpers.h"
#include "efa_io_defs.h"
#if HAVE_EFA_DATA_PATH_DIRECT
#include "efa_data_path_direct_structs.h"
#endif
#include <gtest/gtest.h>
#include <string>
#include <tuple>
#include <rdma/fi_errno.h>
#include <rdma/fi_rma.h>
#include <rdma/fi_tagged.h>

using testing::Combine;
using testing::TestWithParam;
using testing::Values;

static constexpr size_t kBufSize = 4096;

/**
 * @brief The efa_test_device_supports_* helpers read the selected device list,
 * which the provider only populates on the first fi_getinfo. Probe with a
 * throwaway one so an answer does not depend on whether an earlier test
 * happened to run.
 */
static void probe_selected_device()
{
	struct fi_info *hints = efa_test_alloc_default_hints(
		FI_EP_RDM, EFA_DIRECT_FABRIC_NAME);
	struct fi_info *info = nullptr;

	if (hints) {
		fi_getinfo(FI_VERSION(2, 0), nullptr, nullptr, 0, hints, &info);
		fi_freeinfo(info);
		fi_freeinfo(hints);
	}
}

static bool device_supports_rdma_read()
{
	if (!efa_test_device_supports_rdma_read())
		probe_selected_device();
	return efa_test_device_supports_rdma_read();
}

static bool device_supports_rdma_write()
{
	if (!efa_test_device_supports_rdma_write())
		probe_selected_device();
	return efa_test_device_supports_rdma_write();
}

/* efa-direct advertises FI_RMA only when the device has both. */
static bool device_supports_rma()
{
	return device_supports_rdma_read() && device_supports_rdma_write();
}

using EfaFiMoreParam = std::tuple<int, int>;

static std::string efa_test_param_name(
	const testing::TestParamInfo<EfaFiMoreParam> &info)
{
	std::string name;

	switch (std::get<0>(info.param)) {
	case EFA_TEST_POST_SEND:
		name = "send";
		break;
	case EFA_TEST_POST_READ:
		name = "read";
		break;
	default:
		name = "write";
		break;
	}
	return name + (std::get<1>(info.param) == EFA_TEST_DP_DIRECT ?
			       "_direct" : "_rdma_core");
}

/**
 * @brief An efa-direct endpoint whose selected backend has had its device sink
 * redirected, so a post can be observed without reaching the hardware.
 *
 * efa-direct passes the caller's flags through to the QP post unchanged, which
 * is what makes it the right fabric for testing the submission decision itself.
 */
class EfaFiMoreTest : public TestWithParam<EfaFiMoreParam>
{
	protected:
	struct efa_resource resource = {};
	struct efa_test_dp_probe probe = {};
	fi_addr_t peer_addr = FI_ADDR_NOTAVAIL;
	uint8_t *buf = nullptr;
	struct fid_mr *mr = nullptr;
	void *desc = nullptr;
	int prev_track_mr = 0;

	int op() const { return std::get<0>(GetParam()); }
	int backend() const { return std::get<1>(GetParam()); }

	void SetUp() override
	{
		if (op() != EFA_TEST_POST_SEND && !device_supports_rma())
			GTEST_SKIP() << "device does not support RDMA read+write";

		memset(&resource, 0, sizeof(resource));
		/* Without MR tracking a post allocates no direct ope, so nothing
		 * is left outstanding for a completion nothing here reaps. */
		prev_track_mr = efa_test_set_track_mr(0);

		uint64_t mr_access = FI_SEND | FI_RECV;
		struct fi_info *hints = efa_test_alloc_default_hints(
			FI_EP_RDM, EFA_DIRECT_FABRIC_NAME);
		ASSERT_NE(hints, nullptr);
		if (op() != EFA_TEST_POST_SEND) {
			/* FI_RX_CQ_DATA is required alongside FI_RMA when the
			 * device lacks unsolicited-write-recv support. */
			hints->caps |= FI_RMA;
			hints->mode |= FI_RX_CQ_DATA;
			/* A device without RDMA support rejects a registration
			 * asking for RMA access outright, and the send case has
			 * no use for it. */
			mr_access |= FI_READ | FI_WRITE;
		}

		ASSERT_NO_FATAL_FAILURE(
			efa_test_resource_construct(&resource, hints));
		ASSERT_NE(resource.ep, nullptr);

		ASSERT_EQ(efa_test_av_insert_self(resource.ep, resource.av,
						  &peer_addr),
			  1);

		buf = (uint8_t *) calloc(kBufSize, 1);
		ASSERT_NE(buf, nullptr);
		int ret = fi_mr_reg(resource.domain, buf, kBufSize, mr_access,
				    0, 0, 0, &mr, NULL);
		ASSERT_EQ(ret, 0) << "fi_mr_reg failed: " << fi_strerror(-ret);
		desc = fi_mr_desc(mr);

		ret = efa_test_dp_probe_install(resource.ep, backend(), &probe);
		if (ret == -FI_EOPNOTSUPP)
			GTEST_SKIP() << "backend not available on this device";
		ASSERT_EQ(ret, 0);
	}

	void TearDown() override
	{
		efa_test_dp_probe_restore(&probe);
		if (mr) {
			EXPECT_EQ(fi_close(&mr->fid), 0);
			mr = nullptr;
		}
		free(buf);
		buf = nullptr;
		efa_test_resource_destruct(&resource);
		efa_test_set_track_mr(prev_track_mr);
	}

	bool submitted() const { return efa_test_dp_probe_submitted(&probe); }
	bool pending() const { return efa_test_dp_probe_pending(&probe); }

	/* fi_sendmsg / fi_readmsg / fi_writemsg: the only variants that can
	 * carry FI_MORE, since it is a per-call flag. */
	ssize_t post_msg(uint64_t flags)
	{
		struct iovec iov = {.iov_base = buf, .iov_len = kBufSize};

		if (op() == EFA_TEST_POST_SEND) {
			struct fi_msg msg = {};

			msg.msg_iov = &iov;
			msg.desc = &desc;
			msg.iov_count = 1;
			msg.addr = peer_addr;
			return fi_sendmsg(resource.ep, &msg, flags);
		}

		struct fi_rma_iov rma_iov = {};
		struct fi_msg_rma msg = {};

		rma_iov.addr = EFA_TEST_RADDR;
		rma_iov.len = kBufSize;
		rma_iov.key = EFA_TEST_RKEY;
		msg.msg_iov = &iov;
		msg.desc = &desc;
		msg.iov_count = 1;
		msg.addr = peer_addr;
		msg.rma_iov = &rma_iov;
		msg.rma_iov_count = 1;

		if (op() == EFA_TEST_POST_READ)
			return fi_readmsg(resource.ep, &msg, flags);
		return fi_writemsg(resource.ep, &msg, flags);
	}

	/* The variants with no flags argument. FI_MORE is not among EFA's
	 * advertised tx op_flags, so these can never defer. */
	ssize_t post_plain()
	{
		switch (op()) {
		case EFA_TEST_POST_SEND:
			return fi_send(resource.ep, buf, kBufSize, desc,
				       peer_addr, NULL);
		case EFA_TEST_POST_READ:
			return fi_read(resource.ep, buf, kBufSize, desc,
				       peer_addr, EFA_TEST_RADDR, EFA_TEST_RKEY,
				       NULL);
		default:
			return fi_write(resource.ep, buf, kBufSize, desc,
					peer_addr, EFA_TEST_RADDR,
					EFA_TEST_RKEY, NULL);
		}
	}
};

TEST_P(EfaFiMoreTest, fi_more_defers_submission)
{
	EXPECT_EQ(post_msg(FI_MORE), 0);

	EXPECT_TRUE(pending());
	EXPECT_FALSE(submitted());
}

TEST_P(EfaFiMoreTest, no_fi_more_submits)
{
	EXPECT_EQ(post_msg(0), 0);

	EXPECT_FALSE(pending());
	EXPECT_TRUE(submitted());
}

TEST_P(EfaFiMoreTest, fi_more_batch_submits_once)
{
	/* Nothing may be submitted while the batch is still being built. A
	 * submission at any point here would show up as either a rung doorbell
	 * or a completed work request session. */
	for (int i = 0; i < 3; i++) {
		ASSERT_EQ(post_msg(FI_MORE), 0) << "post " << i;
		ASSERT_TRUE(pending()) << "post " << i;
		ASSERT_FALSE(submitted()) << "post " << i;
	}

	EXPECT_EQ(post_msg(0), 0);

	EXPECT_FALSE(pending());
	EXPECT_TRUE(submitted());
}

TEST_P(EfaFiMoreTest, plain_call_submits)
{
	EXPECT_EQ(post_plain(), 0);

	EXPECT_FALSE(pending());
	EXPECT_TRUE(submitted());
}

/**
 * @brief A failed submission still ends the batch, so the work request session
 * must not be left open. Only the rdma-core path can fail this way; the direct
 * path writes a doorbell register, which reports nothing.
 */
TEST_P(EfaFiMoreTest, submit_failure_clears_wr_session)
{
	if (backend() != EFA_TEST_DP_RDMA_CORE)
		GTEST_SKIP() << "submission cannot fail on the direct path";

	efa_test_dp_probe_set_submit_error(&probe, EINVAL);
	EXPECT_NE(post_msg(0), 0);
	EXPECT_FALSE(pending());

	/* So the next post opens a new session rather than reusing a dead one. */
	efa_test_dp_probe_set_submit_error(&probe, 0);
	EXPECT_EQ(post_msg(FI_MORE), 0);
	EXPECT_TRUE(pending());
}

#if HAVE_EFA_DATA_PATH_DIRECT
/**
 * @brief On a queue of wide (128-byte) entries the whole entry is copied, so
 * every post must build its descriptor in the 128-byte layout. A post built in
 * the 64-byte layout would copy stack memory past it into the second half.
 */
TEST_P(EfaFiMoreTest, a_wide_entry_carries_nothing_past_the_descriptor)
{
	struct efa_data_path_direct_sq *sq;
	uint32_t saved_size;
	uint8_t *slot;

	if (backend() != EFA_TEST_DP_DIRECT)
		GTEST_SKIP() << "only the direct path copies entries itself";

	sq = (struct efa_data_path_direct_sq *) probe.sq;
	ASSERT_GE(sq->wq.wqe_cnt, 2u);
	saved_size = sq->wq.wqe_size;
	sq->wq.wqe_size = sizeof(struct efa_io_tx_wqe_128);
	slot = (uint8_t *) probe.scratch_desc +
	       (size_t) (sq->wq.pc & sq->wq.desc_mask) * sq->wq.wqe_size;
	memset(slot, 0xa5, sizeof(struct efa_io_tx_wqe_128));

	EXPECT_EQ(post_msg(0), 0);
	sq->wq.wqe_size = saved_size;

	for (size_t i = sizeof(struct efa_io_tx_wqe);
	     i < sizeof(struct efa_io_tx_wqe_128); i++)
		ASSERT_EQ(slot[i], 0) << "byte " << i;
}
#endif /* HAVE_EFA_DATA_PATH_DIRECT */

INSTANTIATE_TEST_SUITE_P(Ops, EfaFiMoreTest,
			 Combine(Values(EFA_TEST_POST_SEND, EFA_TEST_POST_READ,
					EFA_TEST_POST_WRITE),
				 Values(EFA_TEST_DP_DIRECT,
					EFA_TEST_DP_RDMA_CORE)),
			 efa_test_param_name);

/* -------------------------------------------------------------------------
 * efa-proto: which operations FI_MORE survives
 * ---------------------------------------------------------------------- */

/**
 * @brief efa-proto does not forward FI_MORE unconditionally, and the consequence
 * of dropping it is observable in the same place as everything above: whether
 * the operation was handed to the device or is still waiting.
 *
 * This is also the only fabric offering tagged operations, so fi_tsendmsg has to
 * be tested here.
 *
 * Only the RMA cases need a device that can do RMA, so they gate themselves
 * rather than the fixture: the send cases are worth running on the hardware
 * that cannot.
 */
class EfaFiMoreRdmTest : public TestWithParam<int>
{
	protected:
	struct efa_resource resource = {};
	struct efa_test_dp_probe probe = {};
	fi_addr_t peer_addr = FI_ADDR_NOTAVAIL;
	uint8_t *buf = nullptr;
	struct fid_mr *mr = nullptr;
	void *desc = nullptr;

	/* Small enough to be an eager RTM, which is the only packet type
	 * efa-proto honors FI_MORE for. */
	static constexpr size_t kEagerLen = 32;
	/*
	 * Above any plausible MTU so the message needs a medium RTM, and below
	 * max_medium_msg_size (64 KiB) so it does not become longcts.
	 */
	static constexpr size_t kMediumLen = 32768;
	static constexpr size_t kRdmBufSize = kMediumLen;

	int backend() const { return GetParam(); }

	void SetUp() override
	{
		memset(&resource, 0, sizeof(resource));

		struct fi_info *hints =
			efa_test_alloc_default_hints(FI_EP_RDM, EFA_FABRIC_NAME);
		ASSERT_NE(hints, nullptr);
		/* Asking for FI_TAGGED also leaves peer_may_have_zcpy_rx false,
		 * so a send does not stall waiting for a handshake. */
		hints->caps |= FI_MSG | FI_TAGGED | FI_RMA;

		ASSERT_NO_FATAL_FAILURE(efa_test_resource_construct_no_enable(
			&resource, hints));
		ASSERT_NE(resource.ep, nullptr);

		/* Keep traffic on the device rather than shm. */
		bool shm_permitted = false;
		ASSERT_EQ(fi_setopt(&resource.ep->fid, FI_OPT_ENDPOINT,
				    FI_OPT_SHARED_MEMORY_PERMITTED,
				    &shm_permitted, sizeof(shm_permitted)),
			  0);
		ASSERT_EQ(fi_enable(resource.ep), 0);

		ASSERT_EQ(efa_test_proto_setup_peer(resource.ep, resource.av,
						  &peer_addr),
			  0);

		buf = (uint8_t *) calloc(kRdmBufSize, 1);
		ASSERT_NE(buf, nullptr);
		/* Asking for access the device cannot provide fails the
		 * registration outright, so ask for what it has. The tests
		 * needing more than that skip themselves. */
		uint64_t mr_access = FI_SEND | FI_RECV;
		if (device_supports_rdma_read())
			mr_access |= FI_READ;
		if (device_supports_rdma_write())
			mr_access |= FI_WRITE;
		int ret = fi_mr_reg(resource.domain, buf, kRdmBufSize, mr_access,
				    0, 0, 0, &mr, NULL);
		ASSERT_EQ(ret, 0) << "fi_mr_reg failed: " << fi_strerror(-ret);
		desc = fi_mr_desc(mr);

		ret = efa_test_dp_probe_install(resource.ep, backend(), &probe);
		if (ret == -FI_EOPNOTSUPP)
			GTEST_SKIP() << "backend not available on this device";
		ASSERT_EQ(ret, 0);
	}

	void TearDown() override
	{
		efa_test_dp_probe_restore(&probe);
		if (mr) {
			EXPECT_EQ(fi_close(&mr->fid), 0);
			mr = nullptr;
		}
		free(buf);
		buf = nullptr;
		efa_test_resource_destruct(&resource);
	}

	bool submitted() const { return efa_test_dp_probe_submitted(&probe); }
	bool pending() const { return efa_test_dp_probe_pending(&probe); }

	ssize_t tsendmsg(size_t len, uint64_t flags)
	{
		struct iovec iov = {.iov_base = buf, .iov_len = len};
		struct fi_msg_tagged tmsg = {};

		tmsg.msg_iov = &iov;
		tmsg.desc = &desc;
		tmsg.iov_count = 1;
		tmsg.addr = peer_addr;
		tmsg.tag = 0x1234;
		return fi_tsendmsg(resource.ep, &tmsg, flags);
	}

	ssize_t sendmsg(size_t len, uint64_t flags)
	{
		struct iovec iov = {.iov_base = buf, .iov_len = len};
		struct fi_msg msg = {};

		msg.msg_iov = &iov;
		msg.desc = &desc;
		msg.iov_count = 1;
		msg.addr = peer_addr;
		return fi_sendmsg(resource.ep, &msg, flags);
	}

	ssize_t writemsg(size_t len, uint64_t flags)
	{
		return rma(len, flags, /* is_read */ false);
	}

	ssize_t readmsg(size_t len, uint64_t flags)
	{
		return rma(len, flags, /* is_read */ true);
	}

	ssize_t rma(size_t len, uint64_t flags, bool is_read)
	{
		struct iovec iov = {.iov_base = buf, .iov_len = len};
		struct fi_rma_iov rma_iov = {};
		struct fi_msg_rma msg = {};

		rma_iov.addr = EFA_TEST_RADDR;
		rma_iov.len = len;
		rma_iov.key = EFA_TEST_RKEY;
		msg.msg_iov = &iov;
		msg.desc = &desc;
		msg.iov_count = 1;
		msg.addr = peer_addr;
		msg.rma_iov = &rma_iov;
		msg.rma_iov_count = 1;
		return is_read ? fi_readmsg(resource.ep, &msg, flags) :
				 fi_writemsg(resource.ep, &msg, flags);
	}
};

TEST_P(EfaFiMoreRdmTest, eager_tsendmsg_fi_more_defers_submission)
{
	EXPECT_EQ(tsendmsg(kEagerLen, FI_MORE), 0);

	EXPECT_TRUE(pending());
	EXPECT_FALSE(submitted());
}

TEST_P(EfaFiMoreRdmTest, eager_tsendmsg_without_fi_more_submits)
{
	EXPECT_EQ(tsendmsg(kEagerLen, 0), 0);

	EXPECT_FALSE(pending());
	EXPECT_TRUE(submitted());
}

/**
 * @brief A read the application issued honors FI_MORE like a write does.
 */
TEST_P(EfaFiMoreRdmTest, readmsg_fi_more_defers_submission)
{
	if (!device_supports_rdma_read())
		GTEST_SKIP() << "device does not support RDMA read";

	EXPECT_EQ(readmsg(kEagerLen, FI_MORE), 0);

	EXPECT_TRUE(pending());
	EXPECT_FALSE(submitted());
}

TEST_P(EfaFiMoreRdmTest, readmsg_without_fi_more_submits)
{
	if (!device_supports_rdma_read())
		GTEST_SKIP() << "device does not support RDMA read";

	EXPECT_EQ(readmsg(kEagerLen, 0), 0);

	EXPECT_FALSE(pending());
	EXPECT_TRUE(submitted());
}

TEST_P(EfaFiMoreRdmTest, writemsg_fi_more_defers_submission)
{
	if (!device_supports_rdma_write())
		GTEST_SKIP() << "device does not support RDMA write";

	EXPECT_EQ(writemsg(kEagerLen, FI_MORE), 0);

	EXPECT_TRUE(pending());
	EXPECT_FALSE(submitted());
}

TEST_P(EfaFiMoreRdmTest, writemsg_without_fi_more_submits)
{
	if (!device_supports_rdma_write())
		GTEST_SKIP() << "device does not support RDMA write";

	EXPECT_EQ(writemsg(kEagerLen, 0), 0);

	EXPECT_FALSE(pending());
	EXPECT_TRUE(submitted());
}

/**
 * @brief FI_MORE is forwarded only for eager packet types. Honoring it for a
 * medium RTM would leave the last packet of the message carrying it, so nothing
 * would flush the message at all.
 */
TEST_P(EfaFiMoreRdmTest, non_eager_sendmsg_submits_despite_fi_more)
{
	EXPECT_EQ(sendmsg(kMediumLen, FI_MORE), 0);

	EXPECT_FALSE(pending());
	EXPECT_TRUE(submitted());
}

/**
 * @brief An rxe drops FI_MORE from the fi_recv flags, so reads posted for it
 * by receive-side protocols such as longread are submitted.
 */
TEST_P(EfaFiMoreRdmTest, srx_update_rxe_clears_fi_more)
{
	uint64_t fi_flags = efa_test_proto_srx_update_rxe_flags(
		resource.ep, peer_addr, FI_MORE | FI_COMPLETION);

	EXPECT_FALSE(fi_flags & FI_MORE);
	EXPECT_TRUE(fi_flags & FI_COMPLETION);
}

INSTANTIATE_TEST_SUITE_P(Backends, EfaFiMoreRdmTest,
			 Values(EFA_TEST_DP_DIRECT, EFA_TEST_DP_RDMA_CORE),
			 [](const testing::TestParamInfo<int> &info) {
				 return info.param == EFA_TEST_DP_DIRECT ?
						"direct" : "rdma_core";
			 });
