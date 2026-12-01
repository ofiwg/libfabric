/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include <config.h>
#include "efa_gtest_common_helpers.h"
#include "efa_gtest_common_mocks.h"
#include "efa_gtest_common_resource.h"
#include "efa_gtest_xpu_utils.h"
#include <gtest/gtest.h>
#include <rdma/fi_xpu.h>
/*
 * A host build has no group to broadcast across, so a batch of N work item
 * posts is emulated by calling the post once per rank (see batch_rank()). The
 * leader runs first and records every value it broadcasts; each later rank
 * replays them in order, as a real broadcast would have handed them over.
 */
struct efa_xpu_group;
static uint32_t efa_test_bcast(struct efa_xpu_group *g, uint32_t val);
#define EFA_XPU_TEST_BCAST(g, val) efa_test_bcast(g, val)
#include "fi_xpu_device_efa.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

static std::vector<uint32_t> g_bcast_log;
static size_t g_bcast_next;
/* What a later rank receives once the log is used up (batch_rank()). */
static uint32_t g_bcast_rest;
/* Run after the leader's broadcast number @i, to act between its steps. */
static std::function<void(size_t i)> g_bcast_hook;

static uint32_t efa_test_bcast(struct efa_xpu_group *g, uint32_t val)
{
	if (g->kind != EFA_XPU_GROUP_BLOCK || g->leader) {
		if (g->kind == EFA_XPU_GROUP_BLOCK) {
			g_bcast_log.push_back(val);
			if (g_bcast_hook)
				g_bcast_hook(g_bcast_log.size() - 1);
		}
		return val;
	}
	return g_bcast_next < g_bcast_log.size() ?
	       g_bcast_log[g_bcast_next++] : g_bcast_rest;
}

using testing::Invoke;
using testing::Return;
using testing::StrictMock;
using testing::Test;
using testing::Values;

/* NIC geometry the mocked efadv queries report. */
#define XPU_TEST_SQ_ENTRIES	32u
#define XPU_TEST_SQ_ENTRY_SIZE	64u
#define XPU_TEST_SQ_MAX_BATCH	8u
#define XPU_TEST_SQ_SHIFT	5 /* log2(XPU_TEST_SQ_ENTRIES) */
#define XPU_TEST_RQ_ENTRIES	64u
#define XPU_TEST_RQ_ENTRY_SIZE	16u
#define XPU_TEST_RQ_MAX_BATCH	16u
#define XPU_TEST_RQ_SHIFT	6 /* log2(XPU_TEST_RQ_ENTRIES) */
#define XPU_TEST_CQ_ENTRIES	128u
#define XPU_TEST_QP_MAP_ROWS	256u	/* a hand-built CQ's QP map */
#define XPU_TEST_CQ_ENTRY_SIZE	32u
#define XPU_TEST_CQ_SHIFT	7 /* log2(XPU_TEST_CQ_ENTRIES) */

namespace
{

/*
 * fi_xpu_ops backed by host memory.
 *
 * The provider only stores and copies what these callbacks hand back, so a
 * host-backed allocator exercises the host side of the XPU API without an XPU
 * runtime, and lets a test read back the device-side structs the provider
 * published. It also counts calls and tracks live allocations, so an error path
 * can be checked for a leaked device struct.
 */
struct XpuHostOps {
	std::set<void *> live;
	/* Handed-out address -> allocation, for an allocator told to misalign. */
	std::map<void *, void *> shifted;
	int alloc_error = 0;
	int import_error = 0;
	/* fd alloc hands back, for a dmabuf the NIC must then refuse. */
	int alloc_fd = -1;
	/* Bytes to offset what alloc returns by, to break the alignment asked
	 * for. */
	size_t misalign = 0;
	/* Byte alloc fills new memory with. */
	int fill = 0;
	unsigned alloc_calls = 0;
	unsigned import_calls = 0;
	unsigned unimport_calls = 0;
	unsigned free_calls = 0;

	void free_all()
	{
		for (void *addr : live)
			free(addr);
		live.clear();
		shifted.clear();
	}

	void reset()
	{
		free_all();
		alloc_error = 0;
		import_error = 0;
		alloc_fd = -1;
		fill = 0;
		misalign = 0;
		alloc_calls = 0;
		import_calls = 0;
		unimport_calls = 0;
		free_calls = 0;
	}
};

XpuHostOps g_xpu;

void *xpu_test_device_alloc(size_t size)
{
	void *addr;

	if (posix_memalign(&addr, 64, size))
		return nullptr;

	memset(addr, g_xpu.fill, size);
	g_xpu.live.insert(addr);
	return addr;
}

int xpu_test_alloc(uint64_t device, uint64_t size, uint64_t alignment,
		   uint64_t flags, void **addr, int *fd, uint64_t *offset)
{
	void *buf;

	g_xpu.alloc_calls++;
	if (g_xpu.alloc_error)
		return g_xpu.alloc_error;

	buf = xpu_test_device_alloc(size + g_xpu.misalign);
	if (!buf)
		return -FI_ENOMEM;

	if (g_xpu.misalign) {
		*addr = (char *) buf + g_xpu.misalign;
		g_xpu.shifted[*addr] = buf;
	} else {
		*addr = buf;
	}
	if (fd)
		*fd = g_xpu.alloc_fd;
	if (offset)
		*offset = 0;
	return 0;
}

int xpu_test_import(uint64_t device, void *host_addr, uint64_t size, int fd,
		    uint64_t flags, void **dev_addr)
{
	/* EFA maps everything by address, never through a dmabuf. */
	EXPECT_EQ(fd, -1);

	g_xpu.import_calls++;
	if (g_xpu.import_error)
		return g_xpu.import_error;

	/* Host memory is already reachable from the "device". */
	*dev_addr = host_addr;
	return 0;
}

int xpu_test_unimport(uint64_t device, void *host_addr)
{
	g_xpu.unimport_calls++;
	/* Host memory was already reachable, so there is nothing to undo. */
	return 0;
}

void xpu_test_free(uint64_t device, void *addr)
{
	auto it = g_xpu.shifted.find(addr);

	g_xpu.free_calls++;
	if (it != g_xpu.shifted.end()) {
		addr = it->second;
		g_xpu.shifted.erase(it);
	}
	if (addr && g_xpu.live.erase(addr))
		free(addr);
}

struct fi_xpu_ops g_xpu_ops = { sizeof(struct fi_xpu_ops), xpu_test_alloc,
				xpu_test_import, xpu_test_unimport,
				xpu_test_free };

/*
 * Whether the provider advertises FI_XPU, i.e. whether the device can expose
 * its queues. That is only readable once the provider has initialized, which
 * the first fi_getinfo() does.
 */
bool xpu_available()
{
	struct fi_info *hints, *info = nullptr;
	int ret;

	hints = efa_test_alloc_default_hints(FI_EP_RDM, EFA_DIRECT_FABRIC_NAME);
	if (!hints)
		return false;

	ret = fi_getinfo(FI_VERSION(2, 7), NULL, NULL, 0ULL, hints, &info);
	fi_freeinfo(hints);
	if (ret)
		return false;
	fi_freeinfo(info);

	return efa_test_xpu_device_support();
}

} /* namespace */

/*
 * fi_getinfo negotiation: FI_XPU is an opt-in capability of the efa-direct
 * fabric that the provider only returns when the application asked for it and
 * the device can support it.
 */
class EfaXpuInfoTest : public Test
{
	protected:
	struct fi_info *hints = nullptr;
	struct fi_info *info = nullptr;

	void TearDown() override
	{
		if (info)
			fi_freeinfo(info);
		if (hints)
			fi_freeinfo(hints);
	}

	/**
	 * @brief Run fi_getinfo for the given fabric with the given caps hints.
	 *
	 * @param fabric_name	fabric to request, or NULL for any
	 * @param caps		hints->caps
	 * @param domain_caps	hints->domain_attr->caps
	 * @return the fi_getinfo return code
	 */
	int getinfo(const char *fabric_name, uint64_t caps, uint64_t domain_caps)
	{
		hints = efa_test_alloc_default_hints(FI_EP_RDM, fabric_name);
		if (!hints)
			return -FI_ENOMEM;
		hints->caps = caps;
		hints->domain_attr->caps = domain_caps;
		/* The provider only offers FI_XPU to an application that
		 * accepts FI_MR_XPU_DESC, because the device path reads the
		 * memory key out of a descriptor. */
		if (caps & FI_XPU)
			hints->domain_attr->mr_mode |= FI_MR_XPU_DESC;

		return fi_getinfo(FI_VERSION(2, 7), NULL, NULL, 0ULL, hints,
				  &info);
	}
};

/*
 * A device that cannot expose its queues must not be offered FI_XPU, so assert
 * the correspondence in both directions rather than only the supported path.
 */
TEST_F(EfaXpuInfoTest, advertisement_follows_device_support)
{
	bool expect_xpu;

	/* Reads device state, so the provider must be initialized first. */
	ASSERT_EQ(getinfo(EFA_DIRECT_FABRIC_NAME, 0, 0), 0);
	expect_xpu = efa_test_xpu_device_support();

	fi_freeinfo(info);
	info = nullptr;
	fi_freeinfo(hints);
	hints = nullptr;

	if (expect_xpu)
		EXPECT_EQ(getinfo(EFA_DIRECT_FABRIC_NAME, FI_XPU, 0), 0);
	else
		EXPECT_EQ(getinfo(EFA_DIRECT_FABRIC_NAME, FI_XPU, 0),
			  -FI_ENODATA);
}

TEST_F(EfaXpuInfoTest, direct_without_hint_reports_no_xpu)
{
	ASSERT_EQ(getinfo(EFA_DIRECT_FABRIC_NAME, 0, 0), 0);

	for (struct fi_info *cur = info; cur; cur = cur->next) {
		EXPECT_FALSE(cur->caps & FI_XPU);
		EXPECT_FALSE(cur->domain_attr->caps & FI_XPU);
		EXPECT_EQ(cur->domain_attr->max_xpu_ctx_cnt, 0u);
	}
}

/* The XPU data path bypasses the rdm protocol layer, so efa cannot offer it. */
TEST_F(EfaXpuInfoTest, rdm_fabric_rejects_xpu_hint)
{
	EXPECT_EQ(getinfo(EFA_FABRIC_NAME, FI_XPU, 0), -FI_ENODATA);
	EXPECT_EQ(info, nullptr);
}

TEST_F(EfaXpuInfoTest, requested_xpu_is_reported_on_direct)
{
	if (!xpu_available())
		GTEST_SKIP() << "provider does not advertise FI_XPU";

	ASSERT_EQ(getinfo(EFA_DIRECT_FABRIC_NAME, FI_XPU, 0), 0);

	for (struct fi_info *cur = info; cur; cur = cur->next) {
		EXPECT_TRUE(cur->caps & FI_XPU);
		/* One XPU context per domain, i.e. per NIC. */
		EXPECT_EQ(cur->domain_attr->max_xpu_ctx_cnt, 1u);
	}
}

/*
 * A kernel takes the memory key from a descriptor, so an XPU-capable info has
 * to say so in mr_mode - and an info without FI_XPU must not, or every
 * application would be told it needs XPU descriptors.
 */
TEST_F(EfaXpuInfoTest, xpu_info_reports_mr_xpu_desc)
{
	if (!xpu_available())
		GTEST_SKIP() << "provider does not advertise FI_XPU";

	ASSERT_EQ(getinfo(EFA_DIRECT_FABRIC_NAME, FI_XPU, 0), 0);
	for (struct fi_info *cur = info; cur; cur = cur->next)
		EXPECT_TRUE(cur->domain_attr->mr_mode & FI_MR_XPU_DESC);

	fi_freeinfo(info);
	info = nullptr;
	fi_freeinfo(hints);
	hints = nullptr;

	ASSERT_EQ(getinfo(EFA_DIRECT_FABRIC_NAME, 0, 0), 0);
	for (struct fi_info *cur = info; cur; cur = cur->next)
		EXPECT_FALSE(cur->domain_attr->mr_mode & FI_MR_XPU_DESC);
}

/*
 * An application that does not accept FI_MR_XPU_DESC cannot pass a descriptor
 * to a kernel, so it must not be handed a device data path at all.
 */
TEST_F(EfaXpuInfoTest, xpu_without_mr_xpu_desc_is_refused)
{
	if (!xpu_available())
		GTEST_SKIP() << "provider does not advertise FI_XPU";

	hints = efa_test_alloc_default_hints(FI_EP_RDM,
					     EFA_DIRECT_FABRIC_NAME);
	ASSERT_NE(hints, nullptr);
	hints->caps = FI_XPU;
	hints->domain_attr->mr_mode &= ~FI_MR_XPU_DESC;

	EXPECT_EQ(fi_getinfo(FI_VERSION(2, 7), NULL, NULL, 0ULL, hints, &info),
		  -FI_ENODATA);
	EXPECT_EQ(info, nullptr);
}

/*
 * FI_SOURCE needs a completion's address handle index turned back into an
 * fi_addr_t, which the host does by a reverse lookup the AV does not export to
 * a device. It is out of scope for the XPU data path, so asking for both is an
 * error rather than a silently source-less endpoint.
 */
TEST_F(EfaXpuInfoTest, xpu_with_fi_source_is_refused)
{
	if (!xpu_available())
		GTEST_SKIP() << "provider does not advertise FI_XPU";

	hints = efa_test_alloc_default_hints(FI_EP_RDM,
					     EFA_DIRECT_FABRIC_NAME);
	ASSERT_NE(hints, nullptr);
	hints->caps = FI_XPU | FI_SOURCE;
	hints->domain_attr->mr_mode |= FI_MR_XPU_DESC;

	EXPECT_EQ(fi_getinfo(FI_VERSION(2, 7), NULL, NULL, 0ULL, hints, &info),
		  -FI_ENODATA);
	EXPECT_EQ(info, nullptr);
}

/*
 * A kernel posting into the NIC rings is the direct data path extended to
 * the device, so with that path turned off at runtime the capability is not
 * offered at all: the host half of the endpoint would be posting through
 * rdma-core while the device half wrote the rings.
 */
TEST_F(EfaXpuInfoTest, xpu_without_direct_data_path_is_refused)
{
	if (!xpu_available())
		GTEST_SKIP() << "provider does not advertise FI_XPU";

	int saved = efa_test_xpu_set_use_data_path_direct(0);

	EXPECT_EQ(getinfo(EFA_DIRECT_FABRIC_NAME, FI_XPU, 0), -FI_ENODATA);
	efa_test_xpu_set_use_data_path_direct(saved);

	EXPECT_EQ(info, nullptr);
}

/*
 * FI_XPU is only offered from the 2.7 API on. An info carrying it says the
 * endpoint does not require FI_CONTEXT2 - a kernel puts the context in the
 * descriptor's 64-bit request ID - and reports inject unavailable, neither of
 * which an older API can state, since below 2.7 efa-direct still requires
 * FI_CONTEXT2.
 */
TEST_F(EfaXpuInfoTest, xpu_before_api_2_7_is_refused)
{
	if (!xpu_available())
		GTEST_SKIP() << "provider does not advertise FI_XPU";

	hints = efa_test_alloc_default_hints(FI_EP_RDM,
					     EFA_DIRECT_FABRIC_NAME);
	ASSERT_NE(hints, nullptr);
	hints->caps = FI_XPU;
	hints->domain_attr->mr_mode |= FI_MR_XPU_DESC;

	EXPECT_EQ(fi_getinfo(FI_VERSION(2, 6), NULL, NULL, 0ULL, hints, &info),
		  -FI_ENODATA);
	EXPECT_EQ(info, nullptr);
}

/*
 * And at 2.7 the info states that contract, even for an application that
 * offered FI_CONTEXT2: an XPU endpoint does not hold it to one.
 */
TEST_F(EfaXpuInfoTest, xpu_info_requires_no_context2_and_disables_inject)
{
	if (!xpu_available())
		GTEST_SKIP() << "provider does not advertise FI_XPU";

	hints = efa_test_alloc_default_hints(FI_EP_RDM,
					     EFA_DIRECT_FABRIC_NAME);
	ASSERT_NE(hints, nullptr);
	hints->caps = FI_XPU;
	hints->domain_attr->mr_mode |= FI_MR_XPU_DESC;
	hints->mode |= FI_CONTEXT2;

	ASSERT_EQ(fi_getinfo(FI_VERSION(2, 7), NULL, NULL, 0ULL, hints, &info),
		  0);

	for (struct fi_info *cur = info; cur; cur = cur->next) {
		EXPECT_FALSE(cur->mode & FI_CONTEXT2);
		EXPECT_FALSE(cur->tx_attr->mode & FI_CONTEXT2);
		EXPECT_FALSE(cur->rx_attr->mode & FI_CONTEXT2);
		EXPECT_EQ(cur->tx_attr->inject_size, 0u);
	}
}

/* FI_XPU in hints must select the fabric that implements it. */
TEST_F(EfaXpuInfoTest, xpu_hint_selects_direct_fabric_only)
{
	if (!xpu_available())
		GTEST_SKIP() << "provider does not advertise FI_XPU";

	ASSERT_EQ(getinfo(NULL, FI_XPU, 0), 0);

	for (struct fi_info *cur = info; cur; cur = cur->next) {
		EXPECT_STREQ(cur->fabric_attr->name, EFA_DIRECT_FABRIC_NAME);
		EXPECT_TRUE(cur->caps & FI_XPU);
	}
}

/*
 * An application that asks for FI_XPU at domain level must get it back there,
 * because that is where it binds the XPU context.
 */
TEST_F(EfaXpuInfoTest, domain_caps_hint_is_reported)
{
	if (!xpu_available())
		GTEST_SKIP() << "provider does not advertise FI_XPU";

	ASSERT_EQ(getinfo(EFA_DIRECT_FABRIC_NAME, FI_XPU, FI_XPU), 0);

	for (struct fi_info *cur = info; cur; cur = cur->next) {
		EXPECT_TRUE(cur->domain_attr->caps & FI_XPU);
		EXPECT_EQ(cur->domain_attr->max_xpu_ctx_cnt, 1u);
	}
}

/*
 * Export tests.
 *
 * The exported handle is opaque to the application, but it is the contract
 * between the host and the device code: the kernel casts prov_ctx to the
 * device-side struct and reads the geometry out of it. The XPU memory ops are
 * host-backed (g_xpu_ops), so the "device" struct is readable here and is
 * asserted field by field.
 *
 * Exporting needs the efadv queue geometry queries, which the direct data path
 * needs too, and so do the mocks that stand in for them.
 */
#if HAVE_EFA_DATA_PATH_DIRECT
class EfaXpuExportTest : public Test
{
	protected:
	struct efa_resource resource = {};
	StrictMock<MockEfa> mock_efa;
	struct fi_xpu_attr xpu_attr = {};
	struct fid_xpu_ctx *xpu_ctx = nullptr;
	struct fid_cntr *cntr = nullptr;
	/* Stand-ins for the QP's rings and doorbells, which are BAR MMIO. */
	std::vector<uint8_t> sq_ring;
	std::vector<uint8_t> rq_ring;
	uint32_t sq_db = 0;
	uint32_t rq_db = 0;
	struct efa_test_xpu_wq_geometry sq_geo = {};
	struct efa_test_xpu_wq_geometry rq_geo = {};
	/* Cleared by the test that wants an export refused. */
	int sq_has_req_id_64_bit = 1;

	void SetUp() override
	{
		memset(&resource, 0, sizeof(resource));

		if (!xpu_available())
			GTEST_SKIP() << "provider does not advertise FI_XPU";

		g_xpu.reset();
		ASSERT_NO_FATAL_FAILURE(construct());
	}

	void TearDown() override
	{
		MockEfa::set(nullptr);
		efa_test_xpu_restore_hw_cntr_limits();

		/* A counter is still bound to the endpoint, so the endpoint has
		 * to go first. */
		if (resource.ep) {
			EXPECT_EQ(fi_close(&resource.ep->fid), 0);
			resource.ep = nullptr;
		}
		if (cntr) {
			EXPECT_EQ(fi_close(&cntr->fid), 0);
			cntr = nullptr;
		}
		/* Closing the CQ and counter releases the state installed on
		 * them through the context's memory ops, so the context must
		 * outlive them; the context holds a reference on the domain, so
		 * it must close before the domain. */
		if (resource.cq) {
			EXPECT_EQ(fi_close(&resource.cq->fid), 0);
			resource.cq = nullptr;
		}
		if (xpu_ctx) {
			EXPECT_EQ(fi_close(&xpu_ctx->fid), 0);
			xpu_ctx = nullptr;
		}
		efa_test_resource_destruct(&resource);

		/* The provider has no unexport call, so the device structs a
		 * successful export allocates are still live here. */
		g_xpu.free_all();
	}

	/*
	 * Build the resources by hand: the endpoint must be opened with FI_XPU
	 * and from info that already carries the XPU context, which is how an
	 * application asks for one, and fi_enable is left to the test.
	 */
	void construct()
	{
		struct fi_info *hints;
		struct fi_av_attr av_attr = {};
		struct fi_cq_attr cq_attr = {};
		int ret;

		hints = efa_test_alloc_default_hints(FI_EP_RDM,
						     EFA_DIRECT_FABRIC_NAME);
		ASSERT_NE(hints, nullptr);
		hints->caps |= FI_XPU;
		hints->domain_attr->mr_mode |= FI_MR_XPU_DESC;
		resource.hints = hints;

		ret = fi_getinfo(FI_VERSION(2, 7), NULL, NULL, 0ULL, hints,
				 &resource.info);
		ASSERT_EQ(ret, 0) << "fi_getinfo failed: " << fi_strerror(-ret);
		ASSERT_TRUE(resource.info->caps & FI_XPU);

		ret = fi_fabric(resource.info->fabric_attr, &resource.fabric,
				NULL);
		ASSERT_EQ(ret, 0) << "fi_fabric failed: " << fi_strerror(-ret);

		ret = fi_domain(resource.fabric, resource.info,
				&resource.domain, NULL);
		ASSERT_EQ(ret, 0) << "fi_domain failed: " << fi_strerror(-ret);

		xpu_attr.iface = FI_HMEM_SYSTEM;
		xpu_attr.device = 0;
		xpu_attr.ops = &g_xpu_ops;
		ret = fi_xpu_ctx(resource.domain, &xpu_attr, &xpu_ctx, NULL);
		ASSERT_EQ(ret, 0) << "fi_xpu_ctx failed: " << fi_strerror(-ret);

		resource.info->ep_attr->xpu_ctx = xpu_ctx;

		ret = fi_endpoint2(resource.domain, resource.info, &resource.ep,
				   FI_XPU, NULL);
		ASSERT_EQ(ret, 0) << "fi_endpoint2 failed: "
				  << fi_strerror(-ret);

		ret = fi_av_open(resource.domain, &av_attr, &resource.av, NULL);
		ASSERT_EQ(ret, 0) << "fi_av_open failed: " << fi_strerror(-ret);
		ASSERT_EQ(fi_ep_bind(resource.ep, &resource.av->fid, 0), 0);

		cq_attr.format = FI_CQ_FORMAT_DATA;
		ret = fi_cq_open(resource.domain, &cq_attr, &resource.cq, NULL);
		ASSERT_EQ(ret, 0) << "fi_cq_open failed: " << fi_strerror(-ret);
		ASSERT_EQ(fi_ep_bind(resource.ep, &resource.cq->fid,
				     FI_SEND | FI_RECV),
			  0);
	}

	void enable_ep()
	{
		int ret = fi_enable(resource.ep);

		ASSERT_EQ(ret, 0) << "fi_enable failed: " << fi_strerror(-ret);
	}

	/**
	 * @brief Arm the queue geometry query with a fabricated SQ and, when
	 * asked for, RQ. A QP with no receive queue reports num_entries 0 and a
	 * NULL buffer.
	 */
	void expect_qp_wqs_query(bool with_rq)
	{
		sq_ring.assign(XPU_TEST_SQ_ENTRIES * XPU_TEST_SQ_ENTRY_SIZE, 0);
		rq_ring.assign(XPU_TEST_RQ_ENTRIES * XPU_TEST_RQ_ENTRY_SIZE, 0);

		sq_geo = { XPU_TEST_SQ_ENTRIES, XPU_TEST_SQ_ENTRY_SIZE,
			   XPU_TEST_SQ_MAX_BATCH, sq_ring.data(), &sq_db,
			   sq_has_req_id_64_bit };
		if (with_rq)
			rq_geo = { XPU_TEST_RQ_ENTRIES, XPU_TEST_RQ_ENTRY_SIZE,
				   XPU_TEST_RQ_MAX_BATCH, rq_ring.data(),
				   &rq_db };
		else
			rq_geo = {};

		MockEfa::set(&mock_efa);
		EFA_EXPECT_CALL(mock_efa, efadv_query_qp_wqs)
			.WillOnce(Invoke([this](struct ibv_qp *qp,
						struct efadv_wq_attr *sq_attr,
						struct efadv_wq_attr *rq_attr,
						uint32_t inlen) {
				return efa_test_xpu_fill_wq_attrs(
					sq_attr, rq_attr, &sq_geo, &rq_geo);
			}));
	}

	static struct efa_xpu_ep *device_ep(const struct fid_xpu_ep &handle)
	{
		return (struct efa_xpu_ep *) (uintptr_t) handle.fid.prov_ctx;
	}
};

/*
 * Without the send queue's 64-bit request ID a kernel's work request cannot
 * carry its context, so the send queue gets a context table, as the receive
 * queue always does, rather than the export being refused. Both tables are
 * read by the host here, so the host poll is pointed at the same memory the
 * device writes.
 */
TEST_F(EfaXpuExportTest, ep_export_without_64_bit_request_id_uses_a_send_context_table)
{
	struct fid_xpu_ep xpu_ep = {};
	struct efa_xpu_ep *dev_ep;

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	sq_has_req_id_64_bit = 0;
	expect_qp_wqs_query(true);

	ASSERT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), 0);
	dev_ep = device_ep(xpu_ep);

	ASSERT_NE(dev_ep->sq.ctx, nullptr);
	ASSERT_NE(dev_ep->rq.ctx, nullptr);
	EXPECT_EQ((const void *) dev_ep->sq.ctx,
		  efa_test_xpu_qp_ctx(resource.ep, false));
	EXPECT_EQ((const void *) dev_ep->rq.ctx,
		  efa_test_xpu_qp_ctx(resource.ep, true));

	/* Each table comes with its per-slot completion counts, all zero. */
	ASSERT_NE(dev_ep->sq.slot_done, nullptr);
	ASSERT_NE(dev_ep->rq.slot_done, nullptr);
	EXPECT_EQ(dev_ep->sq.slot_done[0], 0u);
	EXPECT_EQ(dev_ep->rq.slot_done[dev_ep->rq.queue_mask], 0u);
}

/* With 64-bit request IDs the send queue carries its contexts itself. */
TEST_F(EfaXpuExportTest, ep_export_with_64_bit_request_id_has_only_a_receive_context_table)
{
	struct fid_xpu_ep xpu_ep = {};
	struct efa_xpu_ep *dev_ep;

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	expect_qp_wqs_query(true);

	ASSERT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), 0);
	dev_ep = device_ep(xpu_ep);

	EXPECT_EQ(dev_ep->sq.ctx, nullptr);
	EXPECT_EQ(dev_ep->sq.slot_done, nullptr);
	EXPECT_EQ(efa_test_xpu_qp_ctx(resource.ep, false), nullptr);
	ASSERT_NE(dev_ep->rq.ctx, nullptr);
	EXPECT_NE(dev_ep->rq.slot_done, nullptr);
	EXPECT_EQ((const void *) dev_ep->rq.ctx,
		  efa_test_xpu_qp_ctx(resource.ep, true));
}

/* The endpoint, not the negotiation, is what decides the data path it uses. */
TEST_F(EfaXpuExportTest, ep_export_requires_the_direct_data_path)
{
	struct fid_xpu_ep xpu_ep = {};
	int saved;

	/* No query is armed: the check comes before the driver is asked. */
	ASSERT_NO_FATAL_FAILURE(enable_ep());

	saved = efa_test_xpu_set_ep_data_path_direct(resource.ep, 0);
	ASSERT_GE(saved, 0);

	EXPECT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), -FI_EOPNOTSUPP);
	EXPECT_EQ(xpu_ep.fid.prov_ctx, 0u);

	efa_test_xpu_set_ep_data_path_direct(resource.ep, saved);
}

TEST_F(EfaXpuExportTest, ep_export_publishes_queue_geometry)
{
	struct fid_xpu_ep xpu_ep = {};
	struct efa_xpu_ep *dev_ep;

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	expect_qp_wqs_query(true);

	ASSERT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), 0);

	EXPECT_EQ(xpu_ep.fid.fclass, (uint32_t) FI_CLASS_EP);
	EXPECT_EQ(xpu_ep.fid.prov_id, (uint32_t) FI_XPU_PROV_EFA);
	ASSERT_NE(xpu_ep.fid.prov_ctx, 0u);

	/*
	 * The device struct and the done cursors a host CQ read publishes
	 * allocated; both rings, both doorbells and the receive context table,
	 * which the host reads here, mapped.
	 */
	EXPECT_EQ(g_xpu.alloc_calls, 2u);
	EXPECT_EQ(g_xpu.import_calls, 5u);

	dev_ep = device_ep(xpu_ep);
	/* Stamped with the exporting library's version, and accepted by the
	 * device-side compatibility check compiled from the same header. */
	EXPECT_EQ(dev_ep->version, fi_version());
	EXPECT_TRUE(efa_xpu_ep_compat(dev_ep));

	EXPECT_EQ(dev_ep->sq.queue_mask, XPU_TEST_SQ_ENTRIES - 1);
	EXPECT_EQ(dev_ep->sq.queue_size_shift, (uint32_t) XPU_TEST_SQ_SHIFT);

	/* The QP generation a host CQ read checks in a 16-bit request ID. */
	EXPECT_EQ(dev_ep->sq.shifted_gen,
		  efa_test_xpu_ep_shifted_gen(resource.ep, 0));
	EXPECT_EQ(dev_ep->rq.shifted_gen,
		  efa_test_xpu_ep_shifted_gen(resource.ep, 1));
	EXPECT_EQ(dev_ep->sq.max_batch, XPU_TEST_SQ_MAX_BATCH);
	EXPECT_EQ(dev_ep->sq.entry_size, XPU_TEST_SQ_ENTRY_SIZE);
	EXPECT_EQ(dev_ep->sq.buf, sq_ring.data());
	EXPECT_EQ(dev_ep->sq.db, &sq_db);
	/*
	 * Nothing reserved, nothing handed on, no doorbell rung, and the first
	 * pass over the ring carries phase 0 - the three cursors a kernel needs
	 * to produce into the queue without a lock.
	 */
	EXPECT_EQ(dev_ep->sq.pc, 0u);
	EXPECT_EQ(dev_ep->sq.released, 0u);
	EXPECT_EQ(dev_ep->sq.db_rung, 0u);
	EXPECT_EQ(dev_ep->sq.init_phase, 0);
	EXPECT_EQ(dev_ep->sq.queue_mask, XPU_TEST_SQ_ENTRIES - 1);

	EXPECT_EQ(dev_ep->rq.queue_mask, XPU_TEST_RQ_ENTRIES - 1);
	EXPECT_EQ(dev_ep->rq.queue_size_shift, (uint32_t) XPU_TEST_RQ_SHIFT);
	EXPECT_EQ(dev_ep->rq.max_batch, XPU_TEST_RQ_MAX_BATCH);
	EXPECT_EQ(dev_ep->rq.entry_size, XPU_TEST_RQ_ENTRY_SIZE);
	EXPECT_EQ(dev_ep->rq.buf, rq_ring.data());
	EXPECT_EQ(dev_ep->rq.db, &rq_db);
	EXPECT_EQ(dev_ep->rq.pc, 0u);
	EXPECT_EQ(dev_ep->rq.released, 0u);
	EXPECT_EQ(dev_ep->rq.db_rung, 0u);
	EXPECT_EQ(dev_ep->rq.init_phase, 0);
}

/*
 * Completions read on the host free queue slots the device posts into, so an
 * endpoint whose CQ the host reads gets a done cursor per queue: device memory
 * the CQ read publishes into, and the depth a poster waits against.
 */
TEST_F(EfaXpuExportTest, ep_export_with_a_host_cq_publishes_done_cursors)
{
	struct fid_xpu_ep xpu_ep = {};
	struct efa_xpu_ep *dev_ep;

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	expect_qp_wqs_query(true);

	ASSERT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), 0);
	dev_ep = device_ep(xpu_ep);

	ASSERT_NE(dev_ep->sq.done, nullptr);
	ASSERT_NE(dev_ep->rq.done, nullptr);
	EXPECT_NE(dev_ep->sq.done, dev_ep->rq.done);
	EXPECT_EQ(*dev_ep->sq.done, 0u);
	EXPECT_EQ(*dev_ep->rq.done, 0u);
	EXPECT_EQ(dev_ep->sq.depth, XPU_TEST_SQ_ENTRIES);
	EXPECT_EQ(dev_ep->rq.depth, XPU_TEST_RQ_ENTRIES);
	EXPECT_EQ(dev_ep->sq.done_seen, 0u);

	/* One CQ serves both queues, so it publishes for two. */
	EXPECT_EQ(efa_test_xpu_cq_publishers(resource.cq), 2);
}

/*
 * A kernel's receive carries its receive queue slot as the request ID, with no
 * host generation bits and no host wrid entry, so once the receive queue is
 * exported a host poll has to take the IDs as they are.
 */
TEST_F(EfaXpuExportTest, ep_export_hands_the_receive_queue_to_the_device)
{
	struct fid_xpu_ep xpu_ep = {};

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	EXPECT_EQ(efa_test_xpu_qp_ctx(resource.ep, true), nullptr);
	expect_qp_wqs_query(true);
	ASSERT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), 0);
	EXPECT_NE(efa_test_xpu_qp_ctx(resource.ep, true), nullptr);
}

/*
 * Each consumed completion advances its own queue's cursor, and only that, and
 * on a queue with a context table the count of the slot its request ID names.
 * The cursors are published once, when the read ends, and the slot counts at
 * once.
 */
TEST_F(EfaXpuExportTest, a_consumed_completion_advances_its_queue_cursor)
{
	struct fid_xpu_ep xpu_ep = {};
	struct efa_xpu_ep *dev_ep;

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	expect_qp_wqs_query(true);
	ASSERT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), 0);
	dev_ep = device_ep(xpu_ep);

	efa_test_xpu_ep_update_wq_credit(resource.ep, false, 0);
	efa_test_xpu_ep_update_wq_credit(resource.ep, false, 1);
	efa_test_xpu_ep_update_wq_credit(resource.ep, false, 2);
	efa_test_xpu_ep_update_wq_credit(resource.ep, true, 5);

	EXPECT_EQ(*dev_ep->sq.done, 0u);
	EXPECT_EQ(*dev_ep->rq.done, 0u);
	efa_test_xpu_cq_flush_done(resource.cq);

	EXPECT_EQ(*dev_ep->sq.done, 3u);
	EXPECT_EQ(*dev_ep->rq.done, 1u);
	ASSERT_NE(dev_ep->rq.slot_done, nullptr);
	EXPECT_EQ(dev_ep->rq.slot_done[5], 1u);
	EXPECT_EQ(dev_ep->rq.slot_done[0], 0u);
}

/*
 * A read that stops at an error CQE still publishes the cursors it advanced
 * before it: the read lets go of the CQ, and nothing else may be left pointing
 * at the endpoint once it does. The error CQE counts when readerr consumes it.
 */
TEST_F(EfaXpuExportTest, a_read_stopped_by_an_error_publishes_what_it_counted)
{
	struct fid_xpu_ep xpu_ep = {};
	struct fi_cq_data_entry entry[2];
	struct fi_cq_err_entry err_entry = {};
	struct efa_xpu_ep *dev_ep;
	struct efa_ibv_cq *ibv_cq;
	ssize_t ret;

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	expect_qp_wqs_query(true);
	ASSERT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), 0);
	dev_ep = device_ep(xpu_ep);

	efa_test_arm_inert_data_path(mock_efa);
	ibv_cq = efa_test_get_ibv_cq(resource.cq);
	efa_test_xpu_set_cur_cqe(resource.cq, 0);
	efa_test_set_ibv_cq_ex(ibv_cq, 0, 0);
	EFA_EXPECT_CALL(mock_efa, efa_ibv_cq_wc_read_qp_num)
		.WillRepeatedly(Return(efa_test_get_qp_num(resource.ep)));
	EFA_EXPECT_CALL(mock_efa, efa_ibv_cq_start_poll).WillOnce(Return(0));
	EFA_EXPECT_CALL(mock_efa, efa_ibv_cq_next_poll)
		.WillOnce(Invoke([ibv_cq](struct efa_ibv_cq *) {
			efa_test_set_ibv_cq_ex(ibv_cq, 1, 0);
			return 0;
		}));

	/* The successful send is consumed, reported or not (FI_CONTEXT2). */
	ret = fi_cq_readfrom(resource.cq, entry, 2, nullptr);
	EXPECT_TRUE(ret == 1 || ret == -FI_EAVAIL) << ret;
	EXPECT_EQ(*dev_ep->sq.done, 1u);

	ASSERT_EQ(fi_cq_readerr(resource.cq, &err_entry, 0), 1);
	EXPECT_EQ(*dev_ep->sq.done, 2u);
	EXPECT_EQ(*dev_ep->rq.done, 0u);
}

/*
 * Completions can come back out of order, so a slot's count follows the
 * completions consumed there and not the order they were posted in: a late
 * completion for an older slot still counts against that slot.
 */
TEST_F(EfaXpuExportTest, an_out_of_order_completion_counts_against_its_own_slot)
{
	struct fid_xpu_ep xpu_ep = {};
	struct efa_xpu_ep *dev_ep;

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	sq_has_req_id_64_bit = 0;
	expect_qp_wqs_query(true);
	ASSERT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), 0);
	dev_ep = device_ep(xpu_ep);
	ASSERT_NE(dev_ep->sq.slot_done, nullptr);

	efa_test_xpu_ep_update_wq_credit(resource.ep, false, 1);
	efa_test_xpu_ep_update_wq_credit(resource.ep, false, 2);
	EXPECT_EQ(dev_ep->sq.slot_done[0], 0u);
	efa_test_xpu_ep_update_wq_credit(resource.ep, false, 0);
	efa_test_xpu_cq_flush_done(resource.cq);

	EXPECT_EQ(*dev_ep->sq.done, 3u);
	EXPECT_EQ(dev_ep->sq.slot_done[0], 1u);
	EXPECT_EQ(dev_ep->sq.slot_done[1], 1u);
	EXPECT_EQ(dev_ep->sq.slot_done[2], 1u);
}

/*
 * An endpoint is exported once. A second call hands back the same handle,
 * without querying the queues again, touching the mappings a kernel may be
 * using, or adding a second set of done cursor publishers to the CQ.
 */
TEST_F(EfaXpuExportTest, ep_export_twice_returns_the_same_handle)
{
	struct fid_xpu_ep first = {}, second = {};
	unsigned allocs, imports;

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	expect_qp_wqs_query(true);
	ASSERT_EQ(fi_ep_export_xpu(resource.ep, 0, &first), 0);
	allocs = g_xpu.alloc_calls;
	imports = g_xpu.import_calls;

	/* The strict mock fails the test if the queues are queried again. */
	ASSERT_EQ(fi_ep_export_xpu(resource.ep, 0, &second), 0);

	EXPECT_EQ(second.fid.fclass, first.fid.fclass);
	EXPECT_EQ(second.fid.prov_id, first.fid.prov_id);
	EXPECT_EQ(second.fid.prov_ctx, first.fid.prov_ctx);
	EXPECT_EQ(g_xpu.alloc_calls, allocs);
	EXPECT_EQ(g_xpu.import_calls, imports);
	EXPECT_EQ(g_xpu.free_calls, 0u);
	EXPECT_EQ(g_xpu.unimport_calls, 0u);
	EXPECT_EQ(efa_test_xpu_cq_publishers(resource.cq), 2);
}

/*
 * EFA creates every QP with a send and a receive queue, so a QP missing either
 * is refused before anything is allocated or mapped.
 */
TEST_F(EfaXpuExportTest, ep_export_without_rq_returns_einval)
{
	struct fid_xpu_ep xpu_ep = {};

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	expect_qp_wqs_query(false);

	EXPECT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), -FI_EINVAL);
	EXPECT_EQ(xpu_ep.fid.prov_ctx, 0u);
	EXPECT_EQ(g_xpu.alloc_calls, 0u);
	EXPECT_EQ(g_xpu.import_calls, 0u);
	EXPECT_TRUE(g_xpu.live.empty());
}

TEST_F(EfaXpuExportTest, ep_export_without_sq_returns_einval)
{
	struct fid_xpu_ep xpu_ep = {};

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	expect_qp_wqs_query(true);
	sq_geo = {};

	EXPECT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), -FI_EINVAL);
	EXPECT_EQ(xpu_ep.fid.prov_ctx, 0u);
	EXPECT_EQ(g_xpu.alloc_calls, 0u);
	EXPECT_EQ(g_xpu.import_calls, 0u);
	EXPECT_TRUE(g_xpu.live.empty());
}

TEST_F(EfaXpuExportTest, ep_export_without_context_returns_einval)
{
	struct fid_xpu_ep xpu_ep = {};
	struct fid_ep *ep = nullptr;

	/* A plain endpoint drives its queues from the host, so it has nothing
	 * to export to a device. */
	resource.info->ep_attr->xpu_ctx = nullptr;
	ASSERT_EQ(fi_endpoint(resource.domain, resource.info, &ep, NULL), 0);
	resource.info->ep_attr->xpu_ctx = xpu_ctx;

	EXPECT_EQ(fi_ep_export_xpu(ep, 0, &xpu_ep), -FI_EINVAL);
	EXPECT_EQ(xpu_ep.fid.prov_ctx, 0u);
	EXPECT_TRUE(g_xpu.live.empty());

	EXPECT_EQ(fi_close(&ep->fid), 0);
}

/*
 * FI_XPU and ep_attr->xpu_ctx are only meaningful together, so an endpoint
 * opened with one of them is refused rather than opened as something else.
 */
TEST_F(EfaXpuExportTest, endpoint2_rejects_xpu_flag_without_context)
{
	struct fid_ep *ep = nullptr;

	resource.info->ep_attr->xpu_ctx = nullptr;
	EXPECT_EQ(fi_endpoint2(resource.domain, resource.info, &ep, FI_XPU,
			       NULL),
		  -FI_EINVAL);
	resource.info->ep_attr->xpu_ctx = xpu_ctx;

	EXPECT_EQ(ep, nullptr);
}

TEST_F(EfaXpuExportTest, endpoint_rejects_context_without_xpu_flag)
{
	struct fid_ep *ep = nullptr;

	EXPECT_EQ(fi_endpoint(resource.domain, resource.info, &ep, NULL),
		  -FI_EINVAL);
	EXPECT_EQ(fi_endpoint2(resource.domain, resource.info, &ep, 0, NULL),
		  -FI_EINVAL);
	EXPECT_EQ(ep, nullptr);
}

TEST_F(EfaXpuExportTest, endpoint_rejects_a_context_of_another_domain)
{
	struct fid_domain *other = nullptr;
	struct fid_xpu_ctx *other_ctx = nullptr;
	struct fid_ep *ep = nullptr;

	ASSERT_EQ(fi_domain(resource.fabric, resource.info, &other, NULL), 0);
	ASSERT_EQ(fi_xpu_ctx(other, &xpu_attr, &other_ctx, NULL), 0);
	resource.info->ep_attr->xpu_ctx = other_ctx;
	EXPECT_EQ(fi_endpoint2(resource.domain, resource.info, &ep, FI_XPU,
			       NULL),
		  -FI_EINVAL);
	resource.info->ep_attr->xpu_ctx = xpu_ctx;
	EXPECT_EQ(ep, nullptr);
	EXPECT_EQ(fi_close(&other_ctx->fid), 0);
	EXPECT_EQ(fi_close(&other->fid), 0);
}

TEST_F(EfaXpuExportTest, endpoint2_rejects_unsupported_flags)
{
	struct fid_ep *ep = nullptr;

	EXPECT_EQ(fi_endpoint2(resource.domain, resource.info, &ep,
			       FI_XPU | FI_PEER, NULL),
		  -FI_EBADFLAGS);
	EXPECT_EQ(fi_endpoint2(resource.domain, resource.info, &ep, FI_PEER,
			       NULL),
		  -FI_EBADFLAGS);
	EXPECT_EQ(ep, nullptr);
}

/* The context stays open until a counter opened with it is closed. */
TEST_F(EfaXpuExportTest, ctx_close_waits_for_the_counter_opened_with_it)
{
	struct fi_cntr_attr cntr_attr = {};
	void *value_dev, *err_dev;

	value_dev = xpu_test_device_alloc(sizeof(uint64_t));
	err_dev = xpu_test_device_alloc(sizeof(uint64_t));
	ASSERT_NE(value_dev, nullptr);
	ASSERT_NE(err_dev, nullptr);
	ASSERT_EQ(fi_cntr_open(resource.domain, &cntr_attr, &cntr, NULL), 0);
	ASSERT_EQ(efa_test_xpu_install_cntr_state(cntr, xpu_ctx, value_dev,
						  err_dev),
		  0);

	ASSERT_EQ(fi_close(&resource.ep->fid), 0);
	resource.ep = nullptr;
	EXPECT_EQ(fi_close(&xpu_ctx->fid), -FI_EBUSY);
	ASSERT_EQ(fi_close(&cntr->fid), 0);
	cntr = nullptr;
	EXPECT_EQ(fi_close(&xpu_ctx->fid), 0);
	xpu_ctx = nullptr;
}

TEST_F(EfaXpuExportTest, cntr_export_rejects_null_handle)
{
	struct fi_cntr_attr cntr_attr = {};

	ASSERT_EQ(fi_cntr_open(resource.domain, &cntr_attr, &cntr, NULL), 0);
	EXPECT_EQ(fi_cntr_export_xpu(cntr, 0, nullptr), -FI_EINVAL);
}

/* A counter opened without FI_XPU has no device-side values to export. */
TEST_F(EfaXpuExportTest, cntr_export_without_xpu_state_returns_enodata)
{
	struct fi_cntr_attr cntr_attr = {};
	struct fid_xpu_cntr xpu_cntr = {};

	ASSERT_EQ(fi_cntr_open(resource.domain, &cntr_attr, &cntr, NULL), 0);
	EXPECT_EQ(fi_cntr_export_xpu(cntr, 0, &xpu_cntr), -FI_ENODATA);
	EXPECT_EQ(xpu_cntr.fid.prov_ctx, 0u);
	EXPECT_TRUE(g_xpu.live.empty());
}

TEST_F(EfaXpuExportTest, cntr_export_publishes_counter_pointers)
{
	struct fi_cntr_attr cntr_attr = {};
	struct fid_xpu_cntr xpu_cntr = {}, again = {};
	struct efa_xpu_cntr *dev_cntr;
	void *value_dev, *err_dev;
	unsigned allocs;

	value_dev = xpu_test_device_alloc(sizeof(uint64_t));
	err_dev = xpu_test_device_alloc(sizeof(uint64_t));
	ASSERT_NE(value_dev, nullptr);
	ASSERT_NE(err_dev, nullptr);

	ASSERT_EQ(fi_cntr_open(resource.domain, &cntr_attr, &cntr, NULL), 0);
	ASSERT_EQ(efa_test_xpu_install_cntr_state(cntr, xpu_ctx, value_dev,
						  err_dev),
		  0);

	ASSERT_EQ(fi_cntr_export_xpu(cntr, 0, &xpu_cntr), 0);

	EXPECT_EQ(xpu_cntr.fid.fclass, (uint32_t) FI_CLASS_CNTR);
	EXPECT_EQ(xpu_cntr.fid.prov_id, (uint32_t) FI_XPU_PROV_EFA);
	ASSERT_NE(xpu_cntr.fid.prov_ctx, 0u);

	dev_cntr = (struct efa_xpu_cntr *) (uintptr_t) xpu_cntr.fid.prov_ctx;
	EXPECT_EQ(dev_cntr->version, fi_version());
	EXPECT_TRUE(FI_VERSION_GE(dev_cntr->version, EFA_XPU_VERSION_MIN));
	EXPECT_EQ((void *) dev_cntr->value, value_dev);
	EXPECT_EQ((void *) dev_cntr->err_value, err_dev);

	/* Exported once: a second call hands back the same handle. */
	allocs = g_xpu.alloc_calls;
	ASSERT_EQ(fi_cntr_export_xpu(cntr, 0, &again), 0);
	EXPECT_EQ(again.fid.prov_ctx, xpu_cntr.fid.prov_ctx);
	EXPECT_EQ(g_xpu.alloc_calls, allocs);
	EXPECT_EQ(g_xpu.free_calls, 0u);
}

TEST_F(EfaXpuExportTest, xpu_cntr_open_without_context_returns_einval)
{
	struct fi_cntr_attr attr = {};

	attr.flags = FI_XPU;
	EXPECT_EQ(fi_cntr_open(resource.domain, &attr, &cntr, NULL),
		  -FI_EINVAL);
	EXPECT_EQ(cntr, nullptr);
	EXPECT_EQ(g_xpu.alloc_calls, 0u);
}

#if HAVE_EFADV_CREATE_COMP_CNTR
/* Every failed open gives back what it allocated and its context reference. */
TEST_F(EfaXpuExportTest, xpu_cntr_open_failures_release_both_values)
{
	struct fi_cntr_attr attr = {};
	int fd;

	attr.flags = FI_XPU;
	attr.xpu_ctx = xpu_ctx;

	g_xpu.alloc_error = -FI_ENOMEM;
	EXPECT_EQ(fi_cntr_open(resource.domain, &attr, &cntr, NULL),
		  -FI_ENOMEM);
	g_xpu.alloc_error = 0;

	/* An allocation without a dmabuf fd is refused. */
	EXPECT_EQ(fi_cntr_open(resource.domain, &attr, &cntr, NULL),
		  -FI_EINVAL);

	/* Both values allocated, then the NIC refuses the fd. */
	fd = open("/dev/null", O_RDONLY);
	ASSERT_GE(fd, 0);
	g_xpu.alloc_fd = fd;
	EXPECT_NE(fi_cntr_open(resource.domain, &attr, &cntr, NULL), 0);
	g_xpu.alloc_fd = -1;
	close(fd);

	EXPECT_EQ(cntr, nullptr);
	EXPECT_EQ(g_xpu.alloc_calls, 4u);
	EXPECT_TRUE(g_xpu.live.empty());

	ASSERT_EQ(fi_close(&resource.ep->fid), 0);
	resource.ep = nullptr;
	EXPECT_EQ(fi_close(&xpu_ctx->fid), 0);
	xpu_ctx = nullptr;
}

static struct ibv_comp_cntr mock_comp_cntr;

static void open_xpu_cntr_on_mock_nic(MockEfa &mock, struct fid_domain *domain,
				      struct fid_xpu_ctx *xpu_ctx,
				      struct fid_cntr **cntr)
{
	struct fi_cntr_attr attr = {};
	int fd;

	attr.flags = FI_XPU;
	attr.xpu_ctx = xpu_ctx;
	fd = open("/dev/null", O_RDONLY);
	ASSERT_GE(fd, 0);
	g_xpu.alloc_fd = fd;
	efa_test_xpu_fake_hw_cntr_limits(domain);
	MockEfa::set(&mock);
	EFA_EXPECT_CALL(mock, efadv_create_comp_cntr)
		.WillOnce(Return(&mock_comp_cntr));
	EXPECT_EQ(fi_cntr_open(domain, &attr, cntr, NULL), 0);
	g_xpu.alloc_fd = -1;
	close(fd);
	ASSERT_NE(*cntr, nullptr);
}

TEST_F(EfaXpuExportTest, xpu_cntr_values_start_at_zero)
{
	struct fid_xpu_cntr xpu_cntr = {};
	struct efa_xpu_cntr *dev_cntr;

	g_xpu.fill = 0xff;
	ASSERT_NO_FATAL_FAILURE(open_xpu_cntr_on_mock_nic(
		mock_efa, resource.domain, xpu_ctx, &cntr));
	ASSERT_EQ(fi_cntr_export_xpu(cntr, 0, &xpu_cntr), 0);

	dev_cntr = (struct efa_xpu_cntr *) (uintptr_t) xpu_cntr.fid.prov_ctx;
	EXPECT_EQ(*dev_cntr->value, 0u);
	EXPECT_EQ(*dev_cntr->err_value, 0u);

	EFA_EXPECT_CALL(mock_efa, ibv_destroy_comp_cntr).WillOnce(Return(0));
	EXPECT_EQ(fi_close(&cntr->fid), 0);
	cntr = nullptr;
}

TEST_F(EfaXpuExportTest, xpu_cntr_close_keeps_values_the_nic_still_holds)
{
	size_t live;

	ASSERT_NO_FATAL_FAILURE(open_xpu_cntr_on_mock_nic(
		mock_efa, resource.domain, xpu_ctx, &cntr));
	live = g_xpu.live.size();

	EFA_EXPECT_CALL(mock_efa, ibv_destroy_comp_cntr)
		.WillOnce(Return(EBUSY))
		.WillOnce(Return(0));
	EXPECT_EQ(fi_close(&cntr->fid), -FI_EBUSY);
	EXPECT_EQ(g_xpu.live.size(), live);

	ASSERT_EQ(fi_close(&resource.ep->fid), 0);
	resource.ep = nullptr;
	EXPECT_EQ(fi_close(&xpu_ctx->fid), -FI_EBUSY);

	EXPECT_EQ(fi_close(&cntr->fid), 0);
	cntr = nullptr;
	EXPECT_EQ(g_xpu.live.size(), live - 2);
}
#endif

/*
 * The device struct is allocated before the rings are mapped, so a failure to
 * map must not leak it.
 */
TEST_F(EfaXpuExportTest, ep_export_releases_device_struct_when_mapping_fails)
{
	struct fid_xpu_ep xpu_ep = {};

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	expect_qp_wqs_query(true);
	g_xpu.import_error = -FI_EIO;

	EXPECT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), -FI_EIO);

	EXPECT_EQ(xpu_ep.fid.prov_ctx, 0u);
	EXPECT_EQ(g_xpu.alloc_calls, 1u);
	EXPECT_TRUE(g_xpu.live.empty());
}

TEST_F(EfaXpuExportTest, ep_export_propagates_alloc_failure)
{
	struct fid_xpu_ep xpu_ep = {};

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	expect_qp_wqs_query(true);
	g_xpu.alloc_error = -FI_ENOMEM;

	EXPECT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), -FI_ENOMEM);

	EXPECT_EQ(xpu_ep.fid.prov_ctx, 0u);
	EXPECT_EQ(g_xpu.import_calls, 0u);
	EXPECT_TRUE(g_xpu.live.empty());
}

/*
 * An application allocator that ignores the alignment asked of it would leave a
 * kernel reading a handle at the wrong place, which nothing reports. The
 * allocation is refused, handed back through the application's free, and
 * nothing is exported.
 */
TEST_F(EfaXpuExportTest, ep_export_refuses_misaligned_allocation)
{
	struct fid_xpu_ep xpu_ep = {};

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	expect_qp_wqs_query(true);
	g_xpu.misalign = 8;

	EXPECT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), -FI_EINVAL);

	EXPECT_EQ(xpu_ep.fid.prov_ctx, 0u);
	EXPECT_EQ(g_xpu.alloc_calls, 1u);
	EXPECT_EQ(g_xpu.free_calls, 1u);
	EXPECT_EQ(g_xpu.import_calls, 0u);
	EXPECT_TRUE(g_xpu.live.empty());
}

struct EfaXpuQueryFailure {
	/* errno the efadv query reports */
	int efadv_error;
	int expected;
	const char *name;
};

class EfaXpuExportQueryFailureTest
	: public EfaXpuExportTest,
	  public testing::WithParamInterface<EfaXpuQueryFailure>
{
};

/*
 * A device that cannot describe its queues must be reported as unsupported
 * rather than as a generic error, so an application can fall back.
 */
TEST_P(EfaXpuExportQueryFailureTest, ep_export_maps_query_failure)
{
	const EfaXpuQueryFailure &param = GetParam();
	struct fid_xpu_ep xpu_ep = {};

	ASSERT_NO_FATAL_FAILURE(enable_ep());

	MockEfa::set(&mock_efa);
	EFA_EXPECT_CALL(mock_efa, efadv_query_qp_wqs)
		.WillOnce(testing::Return(param.efadv_error));

	EXPECT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), param.expected);

	EXPECT_EQ(xpu_ep.fid.prov_ctx, 0u);
	/* Nothing was allocated before the query, so nothing can leak. */
	EXPECT_EQ(g_xpu.alloc_calls, 0u);
	EXPECT_TRUE(g_xpu.live.empty());
}

INSTANTIATE_TEST_SUITE_P(
	, EfaXpuExportQueryFailureTest,
	Values(EfaXpuQueryFailure{ EOPNOTSUPP, -FI_EOPNOTSUPP, "eopnotsupp" },
	       EfaXpuQueryFailure{ EINVAL, -FI_EINVAL, "einval" },
	       EfaXpuQueryFailure{ EIO, -FI_EINVAL, "other_errno" }),
	[](const testing::TestParamInfo<EfaXpuQueryFailure> &info) {
		return std::string(info.param.name);
	});

#endif /* HAVE_EFA_DATA_PATH_DIRECT */

/*
 * Device-side queue protocol.
 *
 * The device header is compiled here as host code, so the posting protocol,
 * the phase bookkeeping and the cooperative scopes can be driven directly
 * against stand-in rings rather than from a kernel. A host build of the header
 * is a single-threaded group of one, which is enough to pin what a poster does
 * with the cursors, which slot it writes and when it rings the doorbell.
 */
class EfaXpuDeviceTest : public Test
{
	protected:
	struct efa_xpu_ep dev_ep = {};
	struct fid_xpu_ep ep_handle = {};
	std::vector<uint8_t> sq_ring;
	std::vector<uint8_t> rq_ring;
	uint32_t sq_db = 0;
	uint32_t sq_done_cnt = 0;
	uint32_t rq_done_cnt = 0;
	uint32_t rq_db = 0;
	uint8_t data_buf[64] = {};
	struct efa_xpu_desc desc = {};
	struct efa_xpu_peer peer = {};

	void SetUp() override
	{
		sq_ring.assign(XPU_TEST_SQ_ENTRIES * XPU_TEST_SQ_ENTRY_SIZE, 0);
		rq_ring.assign(XPU_TEST_RQ_ENTRIES * XPU_TEST_RQ_ENTRY_SIZE, 0);

		dev_ep.version = fi_version();
		dev_ep.sq.queue_mask = XPU_TEST_SQ_ENTRIES - 1;
		dev_ep.sq.queue_size_shift = XPU_TEST_SQ_SHIFT;
		dev_ep.sq.max_batch = XPU_TEST_SQ_MAX_BATCH;
		dev_ep.sq.entry_size = XPU_TEST_SQ_ENTRY_SIZE;
		dev_ep.sq.buf = sq_ring.data();
		dev_ep.sq.db = &sq_db;
		dev_ep.rq.queue_mask = XPU_TEST_RQ_ENTRIES - 1;
		dev_ep.rq.queue_size_shift = XPU_TEST_RQ_SHIFT;
		dev_ep.rq.max_batch = XPU_TEST_RQ_MAX_BATCH;
		dev_ep.rq.entry_size = XPU_TEST_RQ_ENTRY_SIZE;
		dev_ep.rq.buf = rq_ring.data();
		dev_ep.rq.db = &rq_db;
		/*
		 * Every exported queue has a done cursor. Give each one whose
		 * depth never limits a test; the flow control tests set their
		 * own.
		 */
		dev_ep.sq.done = &sq_done_cnt;
		dev_ep.sq.depth = 1u << 30;
		dev_ep.rq.done = &rq_done_cnt;
		dev_ep.rq.depth = 1u << 30;
		ep_handle.fid.prov_ctx = (uint64_t) (uintptr_t) &dev_ep;
		g_bcast_log.clear();
		g_bcast_next = 0;
		g_bcast_hook = nullptr;
	}

	void TearDown() override
	{
		g_bcast_hook = nullptr;
	}

	/* The descriptor in @slot, at the queue's entry size (64 or 128). */
	struct efa_io_tx_wqe_128 wqe_at(uint32_t slot) const
	{
		struct efa_io_tx_wqe_128 wqe = {};

		memcpy(&wqe,
		       sq_ring.data() +
			       (slot & dev_ep.sq.queue_mask) * dev_ep.sq.entry_size,
		       std::min<size_t>(dev_ep.sq.entry_size, sizeof(wqe)));
		return wqe;
	}

	struct efa_io_rx_desc rqe_at(uint32_t slot) const
	{
		struct efa_io_rx_desc rqe;

		memcpy(&rqe,
		       rq_ring.data() + (slot & dev_ep.rq.queue_mask) *
						sizeof(struct efa_io_rx_desc),
		       sizeof(rqe));
		return rqe;
	}

	/* Put the SQ where it stands after one full pass over the ring. */
	void fill_sq()
	{
		dev_ep.sq.pc = XPU_TEST_SQ_ENTRIES;
		dev_ep.sq.released = XPU_TEST_SQ_ENTRIES;
		dev_ep.sq.db_rung = XPU_TEST_SQ_ENTRIES;
	}

	/*
	 * A batch of one thread, as efa_xpu_group_coalesce() makes for a post
	 * made alone, which a host build collapses every post to.
	 */
	struct efa_xpu_group solo_group()
	{
		struct efa_xpu_group g = {};

		efa_xpu_group_coalesce(&g, &dev_ep);
		return g;
	}

	/*
	 * One rank of a batch of @size work item posts, to be driven a rank at
	 * a time.
	 *
	 * There are no threads here to form a real batch from - every device
	 * intrinsic collapses to a batch of one in a host build - so a batch of
	 * @size is emulated by making the same call once per rank. The scope is
	 * FI_XPU_WORK_GROUP, a group the test's broadcast emulation recognizes:
	 * the leader runs first and its broadcasts - the base and the granted
	 * count - are replayed to every later rank (see efa_test_bcast()).
	 *
	 * The barriers are no-ops here, so what this covers is the slot
	 * arithmetic and the doorbell bookkeeping: which slot each rank writes,
	 * and that one claim and one doorbell serve all of them. It does not
	 * cover the write-before-ring ordering the barriers exist to enforce.
	 */
	struct efa_xpu_group batch_rank(int rank, int size, uint32_t base = 0)
	{
		struct efa_xpu_group g = {};

		/* The leader starts a new log; each later rank replays it. */
		if (rank == 0)
			g_bcast_log.clear();
		g_bcast_next = 0;

		g.kind = EFA_XPU_GROUP_BLOCK;
		g.rank = rank;
		g.size = size;
		g.leader = (rank == 0);
		/* Each rank is one lane of its own, as its vote is. */
		g.mask = 1;
		g_bcast_rest = base;
		return g;
	}

	int post_one(uint64_t flags, uint64_t context = 0,
		     int sharing_mode = FI_XPU_SHARE_SAFE)
	{
		struct efa_io_tx_wqe_128 wqe = {};
		struct efa_xpu_group g = solo_group();

		efa_xpu_set_wrid(&wqe.meta, (void *) (uintptr_t) context);
		return efa_xpu_post_wqe_batch(&dev_ep, &g, &wqe, (void *) (uintptr_t) context, flags,
					      sharing_mode);
	}

	/* Post one send descriptor per rank of a batch of @size. */
	uint32_t post_batch(int size, uint64_t flags)
	{
		struct efa_xpu_group lead = batch_rank(0, size);
		struct efa_io_tx_wqe_128 wqe = {};
		uint32_t base;

		wqe.meta.length = 1;
		/* Each rank marks its descriptor with its own rank, which is how
		 * a test tells whose descriptor landed in which slot. */
		efa_xpu_set_wrid(&wqe.meta, (void *) 0);
		EXPECT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &lead, &wqe, NULL, flags, FI_XPU_SHARE_SAFE), 0);
		/* The claim's first broadcast is the base. */
		base = g_bcast_log.empty() ? 0 : g_bcast_log[0];

		for (int r = 1; r < size; r++) {
			struct efa_xpu_group g = batch_rank(r, size, base);
			struct efa_io_tx_wqe_128 w = {};

			w.meta.length = 1;
			efa_xpu_set_wrid(&w.meta, (void *) (uintptr_t) r);
			EXPECT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &g, &w, (void *) (uintptr_t) r, flags, FI_XPU_SHARE_SAFE), 0);
		}

		return base;
	}

	/* Post one receive descriptor per rank of a batch of @size. */
	uint32_t recv_batch(int size, uint64_t flags)
	{
		struct efa_xpu_group lead = batch_rank(0, size);
		uint32_t base;

		EXPECT_EQ(efa_xpu_post_rqe_batch(&dev_ep, &lead, data_buf,
					   sizeof(data_buf), desc.lkey, NULL,
					   flags, FI_XPU_SHARE_SAFE),
			  0);
		base = g_bcast_log.empty() ? 0 : g_bcast_log[0];

		for (int r = 1; r < size; r++) {
			struct efa_xpu_group g = batch_rank(r, size, base);

			EXPECT_EQ(efa_xpu_post_rqe_batch(&dev_ep, &g, data_buf,
						   sizeof(data_buf), desc.lkey,
						   NULL, flags, FI_XPU_SHARE_SAFE),
				  0);
		}

		return base;
	}
};

/*
 * A queue with a done cursor posts while the descriptors not yet completed fit
 * in its depth, and a poster that finds its cached view full goes back to the
 * cursor - the CQ reader may have moved it on - rather than wait on the cache.
 */
TEST_F(EfaXpuDeviceTest, a_post_goes_back_to_the_done_cursor_when_its_cache_is_full)
{
	uint32_t done = 1;

	fill_sq();
	dev_ep.sq.done = &done;
	dev_ep.sq.depth = XPU_TEST_SQ_ENTRIES;
	dev_ep.sq.done_seen = 0;

	ASSERT_EQ(post_one(0), 0);

	EXPECT_EQ(dev_ep.sq.pc, XPU_TEST_SQ_ENTRIES + 1);
	EXPECT_EQ(dev_ep.sq.done_seen, 1u);
	EXPECT_EQ(sq_db, XPU_TEST_SQ_ENTRIES + 1);
}

/*
 * A post that finds the queue full is refused with -FI_EAGAIN rather than
 * waiting for the CQ reader, and claims nothing, so a retry once the reader
 * has moved done on takes the slot the refused post would have had.
 */
TEST_F(EfaXpuDeviceTest, a_post_to_a_full_queue_returns_eagain_and_claims_nothing)
{
	uint32_t done = 0;

	fill_sq();
	dev_ep.sq.done = &done;
	dev_ep.sq.depth = XPU_TEST_SQ_ENTRIES;
	dev_ep.sq.done_seen = 0;

	EXPECT_EQ(post_one(0), -FI_EAGAIN);
	EXPECT_EQ(dev_ep.sq.pc, XPU_TEST_SQ_ENTRIES);
	EXPECT_EQ(sq_db, 0u);

	done = 1;
	ASSERT_EQ(post_one(0), 0);
	EXPECT_EQ(dev_ep.sq.pc, XPU_TEST_SQ_ENTRIES + 1);
	EXPECT_EQ(sq_db, XPU_TEST_SQ_ENTRIES + 1);
}

/*
 * With a context table, a slot whose previous occupant's completion has not
 * been consumed is refused too, even where done says the queue has room:
 * completions come back out of order, so the count can include later slots.
 */
TEST_F(EfaXpuDeviceTest, a_post_to_a_slot_still_outstanding_returns_eagain)
{
	std::vector<uint64_t> sq_ctx(XPU_TEST_SQ_ENTRIES, 0);
	std::vector<uint32_t> sq_done(XPU_TEST_SQ_ENTRIES, 0);
	uint32_t done = 1;

	fill_sq();
	dev_ep.sq.ctx = sq_ctx.data();
	dev_ep.sq.slot_done = sq_done.data();
	dev_ep.sq.done = &done;
	dev_ep.sq.depth = XPU_TEST_SQ_ENTRIES;
	/* Slot 1's first occupant completed, slot 0's has not. */
	sq_done[1] = 1;

	EXPECT_EQ(post_one(0, 0x1234), -FI_EAGAIN);
	EXPECT_EQ(dev_ep.sq.pc, XPU_TEST_SQ_ENTRIES);
	EXPECT_EQ(sq_ctx[0], 0u);

	sq_done[0] = 1;
	ASSERT_EQ(post_one(0, 0x1234), 0);
	EXPECT_EQ(dev_ep.sq.pc, XPU_TEST_SQ_ENTRIES + 1);
	EXPECT_EQ(sq_ctx[0], 0x1234u);
}

/* A receive is refused the same way once its queue is full. */
TEST_F(EfaXpuDeviceTest, a_receive_to_a_full_queue_returns_eagain)
{
	std::vector<uint64_t> rq_ctx(XPU_TEST_RQ_ENTRIES, 0);
	std::vector<uint32_t> rq_done(XPU_TEST_RQ_ENTRIES, 0);
	uint32_t done = 0;

	dev_ep.rq.ctx = rq_ctx.data();
	dev_ep.rq.slot_done = rq_done.data();
	dev_ep.rq.done = &done;
	dev_ep.rq.depth = 1;

	ASSERT_EQ(fi_xpu_recv_efa(&ep_handle, data_buf, sizeof(data_buf), &desc,
				  NULL, (void *) (uintptr_t) 1, 0,
				  FI_XPU_WORK_ITEM, FI_XPU_SHARE_SAFE), 0);
	EXPECT_EQ(fi_xpu_recv_efa(&ep_handle, data_buf, sizeof(data_buf), &desc,
				  NULL, (void *) (uintptr_t) 2, 0,
				  FI_XPU_WORK_ITEM, FI_XPU_SHARE_SAFE),
		  -FI_EAGAIN);
	EXPECT_EQ(dev_ep.rq.pc, 1u);
	EXPECT_EQ(rq_ctx[1], 0u);
}

/* While the cache shows room, the cursor itself is not read at all. */
TEST_F(EfaXpuDeviceTest, a_post_with_room_in_its_cache_leaves_the_cursor_alone)
{
	dev_ep.sq.done = (const uint32_t *) 0x8; /* never dereferenced */
	dev_ep.sq.depth = XPU_TEST_SQ_ENTRIES;
	dev_ep.sq.done_seen = 0;

	ASSERT_EQ(post_one(0), 0);
	EXPECT_EQ(dev_ep.sq.done_seen, 0u);
}

TEST_F(EfaXpuDeviceTest, posting_hands_out_successive_slots)
{
	for (uint32_t i = 0; i < 3; i++)
		ASSERT_EQ(post_one(FI_MORE, i), 0);

	EXPECT_EQ(dev_ep.sq.pc, 3u);
	EXPECT_EQ(wqe_at(0).meta.req_id, 0);
	EXPECT_EQ(wqe_at(1).meta.req_id, 1);
	EXPECT_EQ(wqe_at(2).meta.req_id, 2);
}

TEST_F(EfaXpuDeviceTest, post_wqe_writes_the_claimed_slot_and_rings_the_doorbell)
{
	struct efa_io_tx_wqe_128 wqe = {};
	struct efa_xpu_group g = solo_group();

	wqe.meta.length = 1;

	EXPECT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &g, &wqe, NULL, 0, FI_XPU_SHARE_SAFE), 0);

	/* No 64-bit request ID on this endpoint, so it carries the slot. */
	EXPECT_EQ(wqe_at(0).meta.req_id, 0);
	EXPECT_EQ(wqe_at(0).meta.length, 1);
	EXPECT_EQ(wqe_at(0).meta.ctrl2 & EFA_IO_TX_META_DESC_PHASE_MASK, 0);
	EXPECT_EQ(sq_db, 1u);
	EXPECT_EQ(dev_ep.sq.db_rung, 1u);
	EXPECT_EQ(dev_ep.sq.released, 1u);
}

/*
 * A WQE is built in the 128-byte layout, as on the host, and the queue's entry
 * size decides how much of it goes to the slot: the first 64 bytes on a regular
 * queue, all 128 on a wide one (inline data or completion actions).
 */
TEST_F(EfaXpuDeviceTest, a_post_copies_only_what_a_regular_entry_holds)
{
	struct efa_io_tx_wqe_128 wqe = {};
	struct efa_xpu_group g = solo_group();

	wqe.meta.length = 1;
	wqe.data.inline_data[sizeof(wqe.data.inline_data) - 1] = 0xab;
	ASSERT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &g, &wqe, NULL, 0, FI_XPU_SHARE_SAFE), 0);

	/* Slot 1 starts at byte 64 and was not written. */
	for (size_t i = XPU_TEST_SQ_ENTRY_SIZE; i < 2 * XPU_TEST_SQ_ENTRY_SIZE; i++)
		ASSERT_EQ(sq_ring[i], 0) << "byte " << i;
	EXPECT_EQ(wqe_at(0).meta.length, 1);
}

TEST_F(EfaXpuDeviceTest, a_wide_queue_gets_the_whole_entry_at_its_stride)
{
	struct efa_io_tx_wqe_128 wqe = {};
	struct efa_xpu_group g = solo_group();
	const uint8_t mark = 0xab;

	sq_ring.assign(XPU_TEST_SQ_ENTRIES * sizeof(wqe), 0);
	dev_ep.sq.buf = sq_ring.data();
	dev_ep.sq.entry_size = sizeof(wqe);

	wqe.meta.length = 1;
	wqe.data.inline_data[sizeof(wqe.data.inline_data) - 1] = mark;
	ASSERT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &g, &wqe, NULL, 0, FI_XPU_SHARE_SAFE), 0);
	g = solo_group();
	ASSERT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &g, &wqe, NULL, 0, FI_XPU_SHARE_SAFE), 0);

	/* The marked byte of each entry made it, and slot 1 is at byte 128. */
	const size_t at = (const uint8_t *) &wqe.data.inline_data[
		sizeof(wqe.data.inline_data) - 1] - (const uint8_t *) &wqe;
	EXPECT_EQ(sq_ring[at], mark);
	EXPECT_EQ(sq_ring[sizeof(wqe) + at], mark);
	EXPECT_EQ(wqe_at(1).meta.length, 1);
	EXPECT_EQ(sq_db, 2u);
}

TEST_F(EfaXpuDeviceTest, post_wqe_holds_the_doorbell_back_for_fi_more)
{
	for (uint32_t i = 0; i < 3; i++)
		ASSERT_EQ(post_one(FI_MORE), 0);

	EXPECT_EQ(sq_db, 0u);
	EXPECT_EQ(dev_ep.sq.released, 3u);

	ASSERT_EQ(post_one(0), 0);

	EXPECT_EQ(sq_db, 4u);
	EXPECT_EQ(dev_ep.sq.db_rung, 4u);
}

/*
 * A deferred post that leaves the queue full rings anyway: the next post is
 * refused, and only completions of the rung work would free room.
 */
TEST_F(EfaXpuDeviceTest, a_deferred_post_that_fills_the_queue_rings)
{
	dev_ep.sq.depth = 2;

	ASSERT_EQ(post_one(FI_MORE), 0);
	EXPECT_EQ(sq_db, 0u);

	ASSERT_EQ(post_one(FI_MORE), 0);
	EXPECT_EQ(sq_db, 2u);

	EXPECT_EQ(post_one(FI_MORE), -FI_EAGAIN);
	EXPECT_EQ(sq_db, 2u);
}

/*
 * So does a deferred batch the queue could take only part of: the lane left
 * out gets -FI_EAGAIN, and the granted lanes' descriptors are rung.
 */
TEST_F(EfaXpuDeviceTest, a_deferred_batch_cut_short_by_the_queue_rings)
{
	struct efa_xpu_group lead = batch_rank(0, 3);
	struct efa_io_tx_wqe_128 wqe = {};
	uint32_t base;

	dev_ep.sq.depth = 2;
	wqe.meta.length = 1;
	ASSERT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &lead, &wqe, NULL, FI_MORE, FI_XPU_SHARE_SAFE), 0);
	base = g_bcast_log.empty() ? 0 : g_bcast_log[0];

	for (int r = 1; r < 3; r++) {
		struct efa_xpu_group g = batch_rank(r, 3, base);
		struct efa_io_tx_wqe_128 w = {};

		w.meta.length = 1;
		EXPECT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &g, &w,
						 (void *) (uintptr_t) r, FI_MORE, FI_XPU_SHARE_SAFE),
			  r < 2 ? 0 : -FI_EAGAIN);
	}

	EXPECT_EQ(dev_ep.sq.pc, 2u);
	EXPECT_EQ(sq_db, 2u);
}

/*
 * It rings even if the CQ reader frees room between its claim and its
 * handoff: the lane left out returns an error, which must flush the deferred
 * descriptors.
 */
TEST_F(EfaXpuDeviceTest, a_deferred_batch_cut_short_rings_though_room_frees)
{
	struct efa_xpu_group lead = batch_rank(0, 3);
	struct efa_io_tx_wqe_128 wqe = {};
	uint32_t base;

	/* Slots 0 and 1 are rung and outstanding. */
	dev_ep.sq.pc = dev_ep.sq.released = dev_ep.sq.db_rung = sq_db = 2;
	dev_ep.sq.depth = 4;
	/* Broadcast 1 is the granted count; slot 0 completes right after. */
	g_bcast_hook = [this](size_t i) {
		if (i == 1)
			sq_done_cnt = 1;
	};

	wqe.meta.length = 1;
	ASSERT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &lead, &wqe, NULL, FI_MORE, FI_XPU_SHARE_SAFE), 0);
	g_bcast_hook = nullptr;
	ASSERT_EQ(g_bcast_log.size() > 1 ? g_bcast_log[1] : 0u, 2u);
	base = g_bcast_log[0];

	for (int r = 1; r < 3; r++) {
		struct efa_xpu_group g = batch_rank(r, 3, base);
		struct efa_io_tx_wqe_128 w = {};

		w.meta.length = 1;
		EXPECT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &g, &w,
						 (void *) (uintptr_t) r, FI_MORE, FI_XPU_SHARE_SAFE),
			  r < 2 ? 0 : -FI_EAGAIN);
	}

	EXPECT_EQ(dev_ep.sq.pc, 4u);
	EXPECT_EQ(sq_db, 4u);
}

/*
 * A post refused while an earlier poster is between its claim and its handoff
 * waits for that handoff and looks again. Here the CQ reader frees a slot
 * first, so the earlier poster defers and the refused post now fits.
 */
TEST_F(EfaXpuDeviceTest, a_refused_post_looks_again_after_posters_in_flight)
{
	/* Slots 0 and 1 rung; slots 2 and 3 claimed by a poster in flight. */
	dev_ep.sq.released = dev_ep.sq.db_rung = sq_db = 2;
	dev_ep.sq.pc = 4;
	dev_ep.sq.depth = 4;

	std::thread in_flight([this] {
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
		__atomic_store_n(&sq_done_cnt, 1u, __ATOMIC_SEQ_CST);
		efa_xpu_wq_handoff(&dev_ep.sq, 2, 2, 1, 0, FI_XPU_SHARE_SAFE);
	});
	EXPECT_EQ(post_one(FI_MORE), 0);
	in_flight.join();

	EXPECT_EQ(dev_ep.sq.pc, 5u);
	/* The refused post's own deferred post filled the queue, so it rang. */
	EXPECT_EQ(sq_db, 5u);
}

/*
 * If no room frees, the earlier poster finds the queue full and rings, so the
 * post refused again returns -FI_EAGAIN with nothing left unrung.
 */
TEST_F(EfaXpuDeviceTest, a_refused_post_returns_eagain_once_posters_in_flight_ring)
{
	dev_ep.sq.released = dev_ep.sq.db_rung = sq_db = 2;
	dev_ep.sq.pc = 4;
	dev_ep.sq.depth = 4;

	std::thread in_flight([this] {
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
		efa_xpu_wq_handoff(&dev_ep.sq, 2, 2, 1, 0, FI_XPU_SHARE_SAFE);
	});
	EXPECT_EQ(post_one(FI_MORE), -FI_EAGAIN);
	in_flight.join();

	EXPECT_EQ(dev_ep.sq.pc, 4u);
	EXPECT_EQ(sq_db, 4u);
}

/*
 * A refusal reads done before released, so the poster below it can see room
 * and defer its doorbell in between. The refused post looks once more, reads
 * the room the handoff saw, and its own post rings the deferred run.
 */
TEST_F(EfaXpuDeviceTest, a_refused_post_looks_again_after_a_handoff_it_raced)
{
	struct efa_xpu_group lead = batch_rank(0, 1);
	struct efa_io_tx_wqe_128 wqe = {};

	/* Slots 2 and 3 handed off unrung by a poster that saw slot 0 done. */
	dev_ep.sq.pc = dev_ep.sq.released = 4;
	dev_ep.sq.db_rung = sq_db = 2;
	dev_ep.sq.depth = 4;
	/* Broadcast 1 is the refusal: the done it missed is visible after. */
	g_bcast_hook = [this](size_t i) {
		if (i == 1)
			sq_done_cnt = 1;
	};

	wqe.meta.length = 1;
	EXPECT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &lead, &wqe, NULL, FI_MORE, FI_XPU_SHARE_SAFE), 0);
	g_bcast_hook = nullptr;

	EXPECT_EQ(dev_ep.sq.pc, 5u);
	EXPECT_EQ(sq_db, 5u);
}

/*
 * FI_XPU_SHARE_SINGLE moves a cursor with a plain store; the other modes
 * compare and swap, so a stale expected value claims nothing.
 */
TEST_F(EfaXpuDeviceTest, cursor_cas_stores_only_for_a_single_sharer)
{
	uint32_t cur = 5;

	EXPECT_EQ(efa_xpu_cursor_cas(&cur, 4, 6, FI_XPU_SHARE_SAFE), 5u);
	EXPECT_EQ(cur, 5u);
	EXPECT_EQ(efa_xpu_cursor_cas(&cur, 4, 6, FI_XPU_SHARE_GROUP), 5u);
	EXPECT_EQ(cur, 5u);
	EXPECT_EQ(efa_xpu_cursor_cas(&cur, 5, 6, FI_XPU_SHARE_GROUP), 5u);
	EXPECT_EQ(cur, 6u);
	EXPECT_EQ(efa_xpu_cursor_cas(&cur, 6, 8, FI_XPU_SHARE_SINGLE), 6u);
	EXPECT_EQ(cur, 8u);
}

/*
 * A single poster is the only one on the queue, so it neither waits for its
 * turn nor for posters in flight: a release cursor behind pc, which would hold
 * a shared post forever, is ignored.
 */
TEST_F(EfaXpuDeviceTest, a_single_poster_does_not_wait_for_its_turn)
{
	dev_ep.sq.pc = dev_ep.sq.db_rung = sq_db = 2;
	dev_ep.sq.released = 0;

	ASSERT_EQ(post_one(0, 0, FI_XPU_SHARE_SINGLE), 0);
	EXPECT_EQ(dev_ep.sq.pc, 3u);
	EXPECT_EQ(dev_ep.sq.released, 3u);
	EXPECT_EQ(sq_db, 3u);
}

TEST_F(EfaXpuDeviceTest, a_single_poster_refused_returns_eagain_without_waiting)
{
	dev_ep.sq.released = dev_ep.sq.db_rung = sq_db = 2;
	dev_ep.sq.pc = 4;
	dev_ep.sq.depth = 4;

	EXPECT_EQ(post_one(FI_MORE, 0, FI_XPU_SHARE_SINGLE), -FI_EAGAIN);
	EXPECT_EQ(dev_ep.sq.pc, 4u);
}

TEST_F(EfaXpuDeviceTest, post_wqe_rings_the_doorbell_once_a_batch_has_gathered)
{
	for (uint32_t i = 0; i < XPU_TEST_SQ_MAX_BATCH; i++)
		ASSERT_EQ(post_one(FI_MORE), 0);

	EXPECT_EQ(sq_db, XPU_TEST_SQ_MAX_BATCH);
}

TEST_F(EfaXpuDeviceTest, post_wqe_stamps_the_phase_of_the_second_pass)
{
	fill_sq();

	ASSERT_EQ(post_one(0), 0);

	EXPECT_EQ(dev_ep.sq.pc, XPU_TEST_SQ_ENTRIES + 1);
	EXPECT_TRUE(wqe_at(0).meta.ctrl2 & EFA_IO_TX_META_DESC_PHASE_MASK);
	EXPECT_EQ(sq_db, XPU_TEST_SQ_ENTRIES + 1);
}

/*
 * What batching is for: N work item posts that reach a queue together are N
 * operations, the same as if each had arrived alone. The batch only makes
 * them cheaper - one claim and one doorbell between them.
 */
TEST_F(EfaXpuDeviceTest, a_batch_posts_one_descriptor_per_thread)
{
	const int size = 4;
	uint32_t base = post_batch(size, 0);

	EXPECT_EQ(base, 0u);
	EXPECT_EQ(dev_ep.sq.pc, (uint32_t) size);

	for (int r = 0; r < size; r++) {
		SCOPED_TRACE(r);
		EXPECT_EQ(wqe_at(base + r).meta.length, 1);
		EXPECT_EQ(wqe_at(base + r).meta.req_id, r);
	}

	EXPECT_EQ(sq_db, (uint32_t) size);
	EXPECT_EQ(dev_ep.sq.released, (uint32_t) size);
}

/* One atomic add for the batch, so its slots are one contiguous run. */
TEST_F(EfaXpuDeviceTest, a_batch_claims_its_slots_in_one_contiguous_run)
{
	EXPECT_EQ(post_batch(3, 0), 0u);
	EXPECT_EQ(dev_ep.sq.pc, 3u);

	EXPECT_EQ(post_batch(5, 0), 3u);
	EXPECT_EQ(dev_ep.sq.pc, 8u);
}

/*
 * A batch can be larger than the number of descriptors the NIC stages
 * between doorbells, so it is posted in chunks of at most max_batch - and no
 * thread's operation may be dropped on the way.
 */
TEST_F(EfaXpuDeviceTest, a_batch_larger_than_max_batch_is_posted_in_chunks)
{
	const int size = 2 * (int) XPU_TEST_SQ_MAX_BATCH;

	ASSERT_EQ(post_batch(size, 0), 0u);

	for (int r = 0; r < size; r++) {
		SCOPED_TRACE(r);
		EXPECT_EQ(wqe_at(r).meta.req_id, r);
		EXPECT_EQ(wqe_at(r).meta.length, 1);
	}

	EXPECT_EQ(sq_db, (uint32_t) size);
	EXPECT_EQ(dev_ep.sq.released, (uint32_t) size);
}

/*
 * A batch whose run straddles the end of the ring wraps, and the phase bit each
 * rank stamps follows its own slot rather than the batch's first.
 */
TEST_F(EfaXpuDeviceTest, a_batch_that_wraps_stamps_the_phase_per_rank)
{
	const uint32_t first = XPU_TEST_SQ_ENTRIES - 2;

	dev_ep.sq.pc = first;
	dev_ep.sq.released = first;
	dev_ep.sq.db_rung = first;

	ASSERT_EQ(post_batch(4, 0), first);

	EXPECT_EQ(wqe_at(XPU_TEST_SQ_ENTRIES - 2).meta.ctrl2 &
			  EFA_IO_TX_META_DESC_PHASE_MASK,
		  0);
	EXPECT_EQ(wqe_at(XPU_TEST_SQ_ENTRIES - 1).meta.ctrl2 &
			  EFA_IO_TX_META_DESC_PHASE_MASK,
		  0);
	EXPECT_TRUE(wqe_at(0).meta.ctrl2 & EFA_IO_TX_META_DESC_PHASE_MASK);
	EXPECT_TRUE(wqe_at(1).meta.ctrl2 & EFA_IO_TX_META_DESC_PHASE_MASK);
}

/* A batch defers as one: nothing is rung until it has gathered. */
TEST_F(EfaXpuDeviceTest, a_batch_posting_with_fi_more_holds_the_doorbell_back)
{
	ASSERT_EQ(post_batch(3, FI_MORE), 0u);

	EXPECT_EQ(sq_db, 0u);
	EXPECT_EQ(dev_ep.sq.released, 3u);

	ASSERT_EQ(post_one(0), 0);

	EXPECT_EQ(sq_db, 4u);
}

/* The receive queue posts one descriptor per thread the same way. */
TEST_F(EfaXpuDeviceTest, a_batch_posts_one_receive_descriptor_per_thread)
{
	const int size = 4;
	uint32_t base;

	desc.lkey = 0x21;
	base = recv_batch(size, 0);

	EXPECT_EQ(base, 0u);
	EXPECT_EQ(dev_ep.rq.pc, (uint32_t) size);

	for (int r = 0; r < size; r++) {
		SCOPED_TRACE(r);
		EXPECT_EQ(rqe_at(base + r).req_id, base + r);
		EXPECT_EQ(rqe_at(base + r).length, sizeof(data_buf));
		EXPECT_EQ(rqe_at(base + r).lkey_ctrl &
				  EFA_IO_RX_DESC_LKEY_MASK,
			  0x21u);
	}

	EXPECT_EQ(rq_db, (uint32_t) size);
	EXPECT_EQ(dev_ep.rq.released, (uint32_t) size);
}

TEST_F(EfaXpuDeviceTest, send_posts_one_descriptor_to_the_send_queue)
{
	peer.ahn = 3;
	peer.remote_qpn = 5;
	peer.remote_qkey = 7;
	desc.lkey = 0xabc;

	EXPECT_EQ(fi_xpu_send_efa(&ep_handle, data_buf, sizeof(data_buf), &desc,
				  0, &peer, NULL, 0, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 0);

	EXPECT_EQ(dev_ep.sq.pc, 1u);
	EXPECT_EQ(sq_db, 1u);
	EXPECT_EQ(wqe_at(0).meta.ctrl1 & EFA_IO_TX_META_DESC_OP_TYPE_MASK,
		  EFA_IO_SEND);
	EXPECT_EQ(wqe_at(0).meta.ctrl1 & EFA_IO_TX_META_DESC_HAS_IMM_MASK, 0);
	EXPECT_EQ(wqe_at(0).meta.ah, 3);
	EXPECT_EQ(wqe_at(0).meta.dest_qp_num, 5);
	EXPECT_EQ(wqe_at(0).meta.qkey, 7u);
	EXPECT_EQ(wqe_at(0).meta.req_id, 0);
	EXPECT_EQ(wqe_at(0).data.sgl[0].lkey, 0xabcu);
	EXPECT_EQ(wqe_at(0).data.sgl[0].length, 64u);
	EXPECT_EQ(wqe_at(0).data.sgl[0].buf_addr_lo,
		  (uint32_t) ((uintptr_t) data_buf & 0xFFFFFFFF));
}

/*
 * A call at any scope is one operation for whoever makes it: at a group scope
 * the leader posts the group's one descriptor. A host build is a group of one,
 * so what this pins is that no scope turns a call into more than one post.
 */
TEST_F(EfaXpuDeviceTest, a_call_at_any_scope_posts_one_descriptor)
{
	uint32_t posted = 0;

	for (int scope : { FI_XPU_WORK_ITEM, FI_XPU_SUBGROUP,
			   FI_XPU_WORK_GROUP }) {
		SCOPED_TRACE(scope);
		EXPECT_EQ(fi_xpu_send_efa(&ep_handle, data_buf,
					  sizeof(data_buf), &desc, 0, &peer,
					  NULL, 0, scope, FI_XPU_SHARE_SAFE),
			  0);
		posted++;
		EXPECT_EQ(dev_ep.sq.pc, posted);
		EXPECT_EQ(sq_db, posted);
	}
}

/*
 * Work item posts that coalesce share one doorbell, so the batch may only leave
 * the ring to a later post if every lane in it asked to.
 */
TEST_F(EfaXpuDeviceTest, a_batch_defers_only_if_every_lane_passed_fi_more)
{
	struct efa_xpu_group g = {};

	/* A thread alone at the call is a batch of one. */
	efa_xpu_group_coalesce(&g, &dev_ep);
	EXPECT_EQ(g.size, 1);
	EXPECT_TRUE(g.leader);
	EXPECT_TRUE(efa_xpu_group_all(&g, 1));
	EXPECT_FALSE(efa_xpu_group_all(&g, 0));
}

TEST_F(EfaXpuDeviceTest, send_with_remote_cq_data_carries_the_immediate)
{
	EXPECT_EQ(fi_xpu_send_efa(&ep_handle, data_buf, sizeof(data_buf), &desc,
				  0x12345678, &peer, NULL, FI_REMOTE_CQ_DATA,
				  FI_XPU_WORK_ITEM, FI_XPU_SHARE_SAFE), 0);

	/* Byte swapped, as efa_send_wr_set_imm_data() stores it on the host. */
	EXPECT_TRUE(wqe_at(0).meta.ctrl1 & EFA_IO_TX_META_DESC_HAS_IMM_MASK);
	EXPECT_EQ(wqe_at(0).meta.immediate_data, 0x78563412u);
}

TEST_F(EfaXpuDeviceTest, write_describes_both_ends_of_the_transfer)
{
	desc.lkey = 0xabc;

	EXPECT_EQ(fi_xpu_write_efa(&ep_handle, data_buf, sizeof(data_buf),
				   &desc, 0, &peer, 0x1000, 0xdef, NULL, 0,
				   FI_XPU_WORK_ITEM, FI_XPU_SHARE_SAFE), 0);

	EXPECT_EQ(wqe_at(0).meta.ctrl1 & EFA_IO_TX_META_DESC_OP_TYPE_MASK,
		  EFA_IO_RDMA_WRITE);
	EXPECT_EQ(wqe_at(0).data.rdma_req.remote_mem.rkey, 0xdefu);
	EXPECT_EQ(wqe_at(0).data.rdma_req.remote_mem.buf_addr_lo, 0x1000u);
	EXPECT_EQ(wqe_at(0).data.rdma_req.local_mem[0].lkey, 0xabcu);
	EXPECT_EQ(wqe_at(0).data.rdma_req.local_mem[0].length, 64u);
}

TEST_F(EfaXpuDeviceTest, read_posts_an_rdma_read_descriptor)
{
	EXPECT_EQ(fi_xpu_read_efa(&ep_handle, data_buf, sizeof(data_buf), &desc,
				  &peer, 0x1000, 0xdef, NULL, 0,
				  FI_XPU_WORK_ITEM, FI_XPU_SHARE_SAFE), 0);

	EXPECT_EQ(wqe_at(0).meta.ctrl1 & EFA_IO_TX_META_DESC_OP_TYPE_MASK,
		  EFA_IO_RDMA_READ);
	EXPECT_EQ(wqe_at(0).data.rdma_req.remote_mem.buf_addr_lo, 0x1000u);
}

TEST_F(EfaXpuDeviceTest, recv_posts_to_the_receive_queue_and_rings_its_doorbell)
{
	desc.lkey = 0xabc;

	EXPECT_EQ(fi_xpu_recv_efa(&ep_handle, data_buf, sizeof(data_buf), &desc,
				  NULL, NULL, 0, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 0);

	EXPECT_EQ(dev_ep.rq.pc, 1u);
	EXPECT_EQ(dev_ep.rq.released, 1u);
	EXPECT_EQ(rq_db, 1u);
	EXPECT_EQ(sq_db, 0u);
	EXPECT_EQ(rqe_at(0).req_id, 0);
	EXPECT_EQ(rqe_at(0).length, 64u);
	EXPECT_EQ(rqe_at(0).lkey_ctrl,
		  0xabcu | EFA_IO_RX_DESC_FIRST_MASK | EFA_IO_RX_DESC_LAST_MASK);
	/* The send queue's doorbell must stay untouched by a receive. */
	EXPECT_EQ(sq_db, 0u);
	EXPECT_EQ(dev_ep.sq.db_rung, 0u);
}

TEST_F(EfaXpuDeviceTest, recv_holds_the_doorbell_back_for_fi_more)
{
	EXPECT_EQ(fi_xpu_recv_efa(&ep_handle, data_buf, sizeof(data_buf), &desc,
				  NULL, NULL, FI_MORE, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 0);
	EXPECT_EQ(rq_db, 0u);
	EXPECT_EQ(dev_ep.rq.released, 1u);

	EXPECT_EQ(fi_xpu_recv_efa(&ep_handle, data_buf, sizeof(data_buf), &desc,
				  NULL, NULL, 0, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 0);
	EXPECT_EQ(rq_db, 2u);
}

/*
 * Lanes that post at the work item scope may each name an endpoint of their
 * own, so a batch is the lanes that name the same one. A host build has one
 * lane, which is a batch of one whatever it names, and match finds it alone;
 * the partition across lanes is the fabtest's to drive on a GPU.
 */
TEST_F(EfaXpuDeviceTest, a_batch_is_the_lanes_naming_one_endpoint)
{
	struct efa_xpu_ep other = {};
	struct efa_xpu_group g = {};

	EXPECT_EQ(efa_xpu_subgroup_match(1ull, 0x1234ull), 1ull);
	efa_xpu_group_coalesce(&g, &other);
	EXPECT_EQ(g.size, 1);
	EXPECT_TRUE(g.leader);
}

TEST_F(EfaXpuDeviceTest, group_enter_accepts_the_scopes_efa_can_make_collective)
{
	const struct {
		int scope;
		enum efa_xpu_group_kind kind;
	} cases[] = {
		{ FI_XPU_WORK_ITEM, EFA_XPU_GROUP_SELF },
		{ FI_XPU_SUBGROUP, EFA_XPU_GROUP_LANES },
		{ FI_XPU_WORK_GROUP, EFA_XPU_GROUP_BLOCK },
	};

	for (const auto &c : cases) {
		int scope = c.scope;
		struct efa_xpu_group g = {};

		EXPECT_EQ(efa_xpu_group_enter(&g, scope), 0) << "scope "
							     << scope;
		EXPECT_EQ(g.kind, c.kind) << "scope " << scope;
		EXPECT_TRUE(g.leader);
		EXPECT_EQ(efa_xpu_group_leave(&g, 7), 7);
	}
}

TEST_F(EfaXpuDeviceTest, group_enter_refuses_a_value_that_is_not_a_scope)
{
	struct efa_xpu_group g = {};

	EXPECT_EQ(efa_xpu_group_enter(&g, FI_XPU_WORK_GROUP + 1), -FI_EOPNOTSUPP);
	EXPECT_FALSE(g.leader);

	EXPECT_EQ(efa_xpu_group_enter(&g, 0x7fff), -FI_EOPNOTSUPP);
	EXPECT_FALSE(g.leader);
}

class EfaXpuCntrTest : public Test
{
	protected:
	volatile uint64_t value = 0, err_value = 0;
	struct efa_xpu_cntr cntr = {};
	struct fid_xpu_cntr handle = {};

	void SetUp() override
	{
		cntr.version = fi_version();
		cntr.value = &value;
		cntr.err_value = &err_value;
		handle.fid.prov_ctx = (uint64_t) (uintptr_t) &cntr;
	}
};

TEST_F(EfaXpuCntrTest, counter_calls_ignore_the_scope)
{
	value = 42;
	err_value = 3;
	for (int scope : { FI_XPU_WORK_ITEM, FI_XPU_SUBGROUP,
			   FI_XPU_WORK_GROUP }) {
		SCOPED_TRACE(scope);
		EXPECT_EQ(fi_xpu_cntr_read_efa(&handle, scope,
					       FI_XPU_SHARE_SAFE), 42u);
		EXPECT_EQ(fi_xpu_cntr_readerr_efa(&handle, scope,
						  FI_XPU_SHARE_SAFE), 3u);
		EXPECT_EQ(fi_xpu_cntr_wait_efa(&handle, 42, -1, scope,
					       FI_XPU_SHARE_SAFE), 0);
	}
}

/* A wait ends at the threshold the NIC reaches while it spins. */
TEST_F(EfaXpuCntrTest, counter_wait_returns_once_the_threshold_is_reached)
{
	std::thread nic([&] {
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
		value = 2;
	});
	EXPECT_EQ(fi_xpu_cntr_wait_efa(&handle, 2, -1, FI_XPU_WORK_ITEM,
				       FI_XPU_SHARE_SAFE),
		  0);
	nic.join();
}

/* As fi_cntr_wait(), an error counted during the wait ends it. */
TEST_F(EfaXpuCntrTest, counter_wait_returns_eavail_when_an_error_is_counted)
{
	err_value = 3;
	std::thread nic([&] {
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
		err_value = 4;
	});
	EXPECT_EQ(fi_xpu_cntr_wait_efa(&handle, 1, -1, FI_XPU_WORK_ITEM,
				       FI_XPU_SHARE_SAFE),
		  -FI_EAVAIL);
	nic.join();
}

TEST_F(EfaXpuCntrTest, counter_calls_refuse_a_value_that_is_not_a_scope)
{
	value = 42;
	EXPECT_EQ(fi_xpu_cntr_read_efa(&handle, 0x7fff, FI_XPU_SHARE_SAFE), 0u);
	EXPECT_EQ(fi_xpu_cntr_wait_efa(&handle, 1, -1, 0x7fff,
				       FI_XPU_SHARE_SAFE),
		  -FI_EOPNOTSUPP);
}

/* As fi_cntr_wait(), a wait that the counter does not reach in time ends. */
TEST_F(EfaXpuCntrTest, counter_wait_times_out)
{
	auto start = std::chrono::steady_clock::now();

	EXPECT_EQ(fi_xpu_cntr_wait_efa(&handle, 1, 20, FI_XPU_WORK_ITEM,
				       FI_XPU_SHARE_SAFE),
		  -FI_ETIMEDOUT);
	EXPECT_GE(std::chrono::steady_clock::now() - start,
		  std::chrono::milliseconds(20));

	/* A zero timeout only checks, and a reached threshold wins. */
	EXPECT_EQ(fi_xpu_cntr_wait_efa(&handle, 1, 0, FI_XPU_WORK_ITEM,
				       FI_XPU_SHARE_SAFE),
		  -FI_ETIMEDOUT);
	value = 1;
	EXPECT_EQ(fi_xpu_cntr_wait_efa(&handle, 1, 0, FI_XPU_WORK_ITEM,
				       FI_XPU_SHARE_SAFE),
		  0);
}

/* A handle from a library older than this header's layouts is refused. */
TEST_F(EfaXpuCntrTest, counter_wait_refuses_a_handle_from_an_older_library)
{
	cntr.version = FI_VERSION(2, 6);
	EXPECT_EQ(fi_xpu_cntr_wait_efa(&handle, 1, -1, FI_XPU_WORK_ITEM,
				       FI_XPU_SHARE_SAFE),
		  -FI_EOPNOTSUPP);
}
