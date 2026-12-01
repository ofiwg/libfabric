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
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>

/* The provider's own message for an EFA error code (prov/efa/src/efa_errno.h). */
extern "C" const char *efa_strerror(enum efa_errno err);
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <thread>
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
	/* dmabuf fd alloc hands back, -1 for none */
	int alloc_fd = -1;
	int import_error = 0;
	/* Bytes to offset what alloc returns by, to break the alignment asked
	 * for. */
	size_t misalign = 0;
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
		alloc_fd = -1;
		import_error = 0;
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

	memset(addr, 0, size);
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

/* A CQ the host reads has no device ring to export. */
TEST_F(EfaXpuExportTest, cq_export_of_a_host_read_cq_is_refused)
{
	struct fid_xpu_cq xpu_cq = {};

	ASSERT_NE(resource.cq, nullptr);
	EXPECT_EQ(fi_cq_export_xpu(resource.cq, FI_XPU, &xpu_cq), -FI_ENODATA);
}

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

	efa_test_xpu_ep_note_done(resource.ep, false, 0);
	efa_test_xpu_ep_note_done(resource.ep, false, 1);
	efa_test_xpu_ep_note_done(resource.ep, false, 2);
	efa_test_xpu_ep_note_done(resource.ep, true, 5);

	EXPECT_EQ(*dev_ep->sq.done, 0u);
	EXPECT_EQ(*dev_ep->rq.done, 0u);
	efa_test_xpu_cq_flush(resource.cq);

	EXPECT_EQ(*dev_ep->sq.done, 3u);
	EXPECT_EQ(*dev_ep->rq.done, 1u);
	ASSERT_NE(dev_ep->rq.slot_done, nullptr);
	EXPECT_EQ(dev_ep->rq.slot_done[5], 1u);
	EXPECT_EQ(dev_ep->rq.slot_done[0], 0u);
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

	efa_test_xpu_ep_note_done(resource.ep, false, 1);
	efa_test_xpu_ep_note_done(resource.ep, false, 2);
	EXPECT_EQ(dev_ep->sq.slot_done[0], 0u);
	efa_test_xpu_ep_note_done(resource.ep, false, 0);
	efa_test_xpu_cq_flush(resource.cq);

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
 * A CQ opened for an XPU is read on the device, which advances the queues'
 * cursors itself, so they live in plain device memory and nothing on the host
 * publishes them.
 */
TEST_F(EfaXpuExportTest, ep_export_with_an_xpu_cq_bounds_queues_on_the_device)
{
	struct fid_xpu_ep xpu_ep = {};
	struct efa_xpu_ep *dev_ep;
	void *cq_buf;

	cq_buf = xpu_test_device_alloc(XPU_TEST_CQ_ENTRIES *
				       XPU_TEST_CQ_ENTRY_SIZE);
	ASSERT_NE(cq_buf, nullptr);
	ASSERT_EQ(efa_test_xpu_install_cq_state(resource.cq, xpu_ctx, cq_buf),
		  0);

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	expect_qp_wqs_query(true);
	ASSERT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), 0);
	dev_ep = device_ep(xpu_ep);

	ASSERT_NE(dev_ep->sq.done, nullptr);
	ASSERT_NE(dev_ep->rq.done, nullptr);
	EXPECT_NE(dev_ep->rq.done, dev_ep->sq.done);
	EXPECT_EQ(*dev_ep->sq.done, 0u);
	EXPECT_EQ(*dev_ep->rq.done, 0u);
	EXPECT_EQ(dev_ep->sq.depth, XPU_TEST_SQ_ENTRIES);
	EXPECT_EQ(efa_test_xpu_cq_publishers(resource.cq), 0);
	/*
	 * The device struct, a cursor per queue, the receive context table and
	 * its slot counts, all device memory, and the CQ's QP map, which the
	 * endpoint's row goes into although the CQ is not exported yet.
	 */
	EXPECT_EQ(g_xpu.alloc_calls, 6u);
	EXPECT_NE(dev_ep->rq.ctx, nullptr);
	EXPECT_NE(dev_ep->rq.slot_done, nullptr);
	EXPECT_EQ(efa_test_xpu_qp_ctx(resource.ep, true), nullptr);
}

/*
 * An endpoint exported before its CQ is in the CQ's QP map once the CQ is
 * exported: the QP's row points at the cursors and the context tables the
 * endpoint export placed for the device.
 */
TEST_F(EfaXpuExportTest, cq_export_maps_the_exported_endpoints_bound_to_it)
{
	struct fid_xpu_ep xpu_ep = {};
	struct fid_xpu_cq xpu_cq = {};
	struct efa_xpu_ep *dev_ep;
	struct efa_xpu_cq *dev_cq;
	const struct efa_xpu_cq_qp *row = nullptr;
	void *cq_buf;
	int live = 0;

	cq_buf = xpu_test_device_alloc(XPU_TEST_CQ_ENTRIES *
				       XPU_TEST_CQ_ENTRY_SIZE);
	ASSERT_NE(cq_buf, nullptr);
	ASSERT_EQ(efa_test_xpu_install_cq_state(resource.cq, xpu_ctx, cq_buf),
		  0);

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	expect_qp_wqs_query(true);
	ASSERT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), 0);
	dev_ep = device_ep(xpu_ep);

	EFA_EXPECT_CALL(mock_efa, efadv_query_cq)
		.WillOnce(Invoke([](struct ibv_cq *cq,
				    struct efadv_cq_attr *attr, uint32_t inlen) {
			return efa_test_xpu_fill_cq_attr(attr,
							 XPU_TEST_CQ_ENTRIES,
							 XPU_TEST_CQ_ENTRY_SIZE,
							 nullptr);
		}));
	ASSERT_EQ(fi_cq_export_xpu(resource.cq, 0, &xpu_cq), 0);
	dev_cq = (struct efa_xpu_cq *) (uintptr_t) xpu_cq.fid.prov_ctx;
	ASSERT_NE(dev_cq->qp_map, nullptr);

	for (uint32_t i = 0; i <= dev_cq->qp_map_mask; i++) {
		if (dev_cq->qp_map[i].state == EFA_XPU_CQ_QP_LIVE) {
			row = &dev_cq->qp_map[i];
			live++;
		}
	}
	ASSERT_EQ(live, 1);
	EXPECT_EQ(row - dev_cq->qp_map,
		  (ptrdiff_t) (row->qpn & dev_cq->qp_map_mask));
	EXPECT_EQ(row->sq_done, dev_ep->sq.done);
	EXPECT_EQ(row->rq_done, dev_ep->rq.done);
	EXPECT_EQ((const void *) row->rq_ctx, (const void *) dev_ep->rq.ctx);
	EXPECT_EQ((const void *) row->rq_slot_done,
		  (const void *) dev_ep->rq.slot_done);
	EXPECT_EQ(row->rq_mask, dev_ep->rq.queue_mask);
	/* 64-bit request IDs: the send queue carries its contexts itself. */
	EXPECT_EQ(row->sq_ctx, nullptr);
}

TEST_F(EfaXpuExportTest, ep_export_without_rq_leaves_rq_empty)
{
	struct fid_xpu_ep xpu_ep = {};
	struct efa_xpu_ep *dev_ep;

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	expect_qp_wqs_query(false);

	ASSERT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), 0);

	/* Only the send ring and its doorbell are mapped. */
	EXPECT_EQ(g_xpu.import_calls, 2u);

	dev_ep = device_ep(xpu_ep);
	EXPECT_EQ(dev_ep->sq.buf, sq_ring.data());
	EXPECT_EQ(dev_ep->rq.buf, nullptr);
	EXPECT_EQ(dev_ep->rq.db, nullptr);
	EXPECT_EQ(dev_ep->rq.queue_mask, 0u);
	EXPECT_EQ(dev_ep->rq.entry_size, 0u);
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

/* The context stays open until every object opened with it is closed. */
TEST_F(EfaXpuExportTest, ctx_close_waits_for_the_objects_opened_with_it)
{
	struct fi_cntr_attr cntr_attr = {};
	void *cq_buf, *value_dev, *err_dev;

	cq_buf = xpu_test_device_alloc(XPU_TEST_CQ_ENTRIES *
				       XPU_TEST_CQ_ENTRY_SIZE);
	value_dev = xpu_test_device_alloc(sizeof(uint64_t));
	err_dev = xpu_test_device_alloc(sizeof(uint64_t));
	ASSERT_NE(cq_buf, nullptr);
	ASSERT_NE(value_dev, nullptr);
	ASSERT_NE(err_dev, nullptr);
	ASSERT_EQ(efa_test_xpu_install_cq_state(resource.cq, xpu_ctx, cq_buf),
		  0);
	ASSERT_EQ(fi_cntr_open(resource.domain, &cntr_attr, &cntr, NULL), 0);
	ASSERT_EQ(efa_test_xpu_install_cntr_state(cntr, xpu_ctx, value_dev,
						  err_dev),
		  0);

	EXPECT_EQ(fi_close(&xpu_ctx->fid), -FI_EBUSY);
	ASSERT_EQ(fi_close(&resource.ep->fid), 0);
	resource.ep = nullptr;
	EXPECT_EQ(fi_close(&xpu_ctx->fid), -FI_EBUSY);
	ASSERT_EQ(fi_close(&resource.cq->fid), 0);
	resource.cq = nullptr;
	EXPECT_EQ(fi_close(&xpu_ctx->fid), -FI_EBUSY);
	ASSERT_EQ(fi_close(&cntr->fid), 0);
	cntr = nullptr;
	EXPECT_EQ(fi_close(&xpu_ctx->fid), 0);
	xpu_ctx = nullptr;
}

TEST_F(EfaXpuExportTest, export_rejects_null_handle)
{
	struct fi_cntr_attr cntr_attr = {};

	EXPECT_EQ(fi_ep_export_xpu(resource.ep, 0, nullptr), -FI_EINVAL);
	EXPECT_EQ(fi_cq_export_xpu(resource.cq, 0, nullptr), -FI_EINVAL);

	ASSERT_EQ(fi_cntr_open(resource.domain, &cntr_attr, &cntr, NULL), 0);
	EXPECT_EQ(fi_cntr_export_xpu(cntr, 0, nullptr), -FI_EINVAL);
}


/* The row of the only live QP in an exported CQ's map, or NULL. */
static const struct efa_xpu_cq_qp *xpu_test_only_row(struct efa_xpu_cq *dev_cq,
						    int *live)
{
	const struct efa_xpu_cq_qp *row = nullptr;

	*live = 0;
	for (uint32_t i = 0; i <= dev_cq->qp_map_mask; i++) {
		if (dev_cq->qp_map[i].state == EFA_XPU_CQ_QP_LIVE) {
			row = &dev_cq->qp_map[i];
			(*live)++;
		}
	}
	return row;
}

/*
 * The map is live, so the order of the exports does not matter: an endpoint
 * exported after its CQ is in the map the CQ already published, and a second
 * export of the CQ returns the same handle without rebuilding anything.
 */
TEST_F(EfaXpuExportTest, an_endpoint_exported_after_its_cq_is_in_the_map)
{
	struct fid_xpu_ep xpu_ep = {};
	struct fid_xpu_cq xpu_cq = {}, again = {};
	struct efa_xpu_ep *dev_ep;
	struct efa_xpu_cq *dev_cq;
	const struct efa_xpu_cq_qp *row;
	void *cq_buf;
	unsigned allocs;
	int live;

	cq_buf = xpu_test_device_alloc(XPU_TEST_CQ_ENTRIES *
				       XPU_TEST_CQ_ENTRY_SIZE);
	ASSERT_NE(cq_buf, nullptr);
	ASSERT_EQ(efa_test_xpu_install_cq_state(resource.cq, xpu_ctx, cq_buf),
		  0);

	MockEfa::set(&mock_efa);
	EFA_EXPECT_CALL(mock_efa, efadv_query_cq)
		.WillOnce(Invoke([](struct ibv_cq *cq,
				    struct efadv_cq_attr *attr, uint32_t inlen) {
			return efa_test_xpu_fill_cq_attr(attr,
							 XPU_TEST_CQ_ENTRIES,
							 XPU_TEST_CQ_ENTRY_SIZE,
							 nullptr);
		}));
	ASSERT_EQ(fi_cq_export_xpu(resource.cq, 0, &xpu_cq), 0);
	dev_cq = (struct efa_xpu_cq *) (uintptr_t) xpu_cq.fid.prov_ctx;
	ASSERT_NE(dev_cq->qp_map, nullptr);
	xpu_test_only_row(dev_cq, &live);
	EXPECT_EQ(live, 0);

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	expect_qp_wqs_query(true);
	ASSERT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), 0);
	dev_ep = device_ep(xpu_ep);

	row = xpu_test_only_row(dev_cq, &live);
	ASSERT_EQ(live, 1);
	EXPECT_EQ(row->sq_done, dev_ep->sq.done);
	EXPECT_EQ(row->rq_done, dev_ep->rq.done);
	EXPECT_EQ((const void *) row->rq_ctx, (const void *) dev_ep->rq.ctx);

	/* The strict mock fails the test if the CQ is queried again. */
	allocs = g_xpu.alloc_calls;
	ASSERT_EQ(fi_cq_export_xpu(resource.cq, 0, &again), 0);
	EXPECT_EQ(again.fid.prov_ctx, xpu_cq.fid.prov_ctx);
	EXPECT_EQ(g_xpu.alloc_calls, allocs);
}

/*
 * Closing an endpoint takes its row out of the map, and leaves the memory the
 * row pointed at to the CQ, since a kernel that found the row before it was
 * cleared may still be advancing through it.
 */
TEST_F(EfaXpuExportTest, closing_an_endpoint_clears_its_row_and_keeps_its_memory)
{
	struct fid_xpu_ep xpu_ep = {};
	struct fid_xpu_cq xpu_cq = {};
	struct efa_xpu_cq *dev_cq;
	void *cq_buf;
	unsigned frees;
	int live;

	cq_buf = xpu_test_device_alloc(XPU_TEST_CQ_ENTRIES *
				       XPU_TEST_CQ_ENTRY_SIZE);
	ASSERT_NE(cq_buf, nullptr);
	ASSERT_EQ(efa_test_xpu_install_cq_state(resource.cq, xpu_ctx, cq_buf),
		  0);

	ASSERT_NO_FATAL_FAILURE(enable_ep());
	expect_qp_wqs_query(true);
	ASSERT_EQ(fi_ep_export_xpu(resource.ep, 0, &xpu_ep), 0);

	EFA_EXPECT_CALL(mock_efa, efadv_query_cq)
		.WillOnce(Invoke([](struct ibv_cq *cq,
				    struct efadv_cq_attr *attr, uint32_t inlen) {
			return efa_test_xpu_fill_cq_attr(attr,
							 XPU_TEST_CQ_ENTRIES,
							 XPU_TEST_CQ_ENTRY_SIZE,
							 nullptr);
		}));
	ASSERT_EQ(fi_cq_export_xpu(resource.cq, 0, &xpu_cq), 0);
	dev_cq = (struct efa_xpu_cq *) (uintptr_t) xpu_cq.fid.prov_ctx;
	xpu_test_only_row(dev_cq, &live);
	ASSERT_EQ(live, 1);

	frees = g_xpu.free_calls;
	EXPECT_EQ(fi_close(&resource.ep->fid), 0);
	resource.ep = nullptr;

	xpu_test_only_row(dev_cq, &live);
	EXPECT_EQ(live, 0);
	/*
	 * The device struct is freed; a cursor per queue and the receive
	 * context table and its slot counts are the CQ's now.
	 */
	EXPECT_EQ(g_xpu.free_calls, frees + 1);
	EXPECT_EQ(efa_test_xpu_cq_retired(resource.cq), 4u);
}

/* A CQ or counter opened without FI_XPU has no device-side ring to export. */
TEST_F(EfaXpuExportTest, export_without_xpu_state_returns_enodata)
{
	struct fi_cntr_attr cntr_attr = {};
	struct fid_xpu_cq xpu_cq = {};
	struct fid_xpu_cntr xpu_cntr = {};

	EXPECT_EQ(fi_cq_export_xpu(resource.cq, 0, &xpu_cq), -FI_ENODATA);
	EXPECT_EQ(xpu_cq.fid.prov_ctx, 0u);

	ASSERT_EQ(fi_cntr_open(resource.domain, &cntr_attr, &cntr, NULL), 0);
	EXPECT_EQ(fi_cntr_export_xpu(cntr, 0, &xpu_cntr), -FI_ENODATA);
	EXPECT_EQ(xpu_cntr.fid.prov_ctx, 0u);

	EXPECT_TRUE(g_xpu.live.empty());
}

TEST_F(EfaXpuExportTest, cq_export_publishes_ring_geometry)
{
	struct fid_xpu_cq xpu_cq = {};
	struct efa_xpu_cq *dev_cq;
	void *cq_buf;

	cq_buf = xpu_test_device_alloc(XPU_TEST_CQ_ENTRIES *
				       XPU_TEST_CQ_ENTRY_SIZE);
	ASSERT_NE(cq_buf, nullptr);
	ASSERT_EQ(efa_test_xpu_install_cq_state(resource.cq, xpu_ctx, cq_buf),
		  0);

	MockEfa::set(&mock_efa);
	EFA_EXPECT_CALL(mock_efa, efadv_query_cq)
		.WillOnce(Invoke([](struct ibv_cq *cq,
				    struct efadv_cq_attr *attr, uint32_t inlen) {
			return efa_test_xpu_fill_cq_attr(attr,
							 XPU_TEST_CQ_ENTRIES,
							 XPU_TEST_CQ_ENTRY_SIZE,
							 nullptr);
		}));

	ASSERT_EQ(fi_cq_export_xpu(resource.cq, 0, &xpu_cq), 0);

	EXPECT_EQ(xpu_cq.fid.fclass, (uint32_t) FI_CLASS_CQ);
	EXPECT_EQ(xpu_cq.fid.prov_id, (uint32_t) FI_XPU_PROV_EFA);
	ASSERT_NE(xpu_cq.fid.prov_ctx, 0u);

	dev_cq = (struct efa_xpu_cq *) (uintptr_t) xpu_cq.fid.prov_ctx;
	EXPECT_EQ(dev_cq->version, fi_version());
	EXPECT_TRUE(efa_xpu_cq_compat(dev_cq));

	/* The kernel polls the ring the CQ was opened with, not the one the
	 * query reports, which is the host mapping. */
	EXPECT_EQ(dev_cq->buf, cq_buf);
	EXPECT_EQ(dev_cq->entry_size, XPU_TEST_CQ_ENTRY_SIZE);
	EXPECT_EQ(dev_cq->queue_mask, XPU_TEST_CQ_ENTRIES - 1);
	EXPECT_EQ(dev_cq->queue_size_shift, (uint32_t) XPU_TEST_CQ_SHIFT);
	EXPECT_EQ(dev_cq->cc, 0u);
	/* Completions start in phase 1, so an untouched ring reads as empty. */
	EXPECT_EQ(dev_cq->init_phase, 1);
}

TEST_F(EfaXpuExportTest, cntr_export_publishes_counter_pointers)
{
	struct fi_cntr_attr cntr_attr = {};
	struct fid_xpu_cntr xpu_cntr = {};
	struct efa_xpu_cntr *dev_cntr;
	void *value_dev, *err_dev;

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
	struct fid_xpu_cntr again = {};
	unsigned allocs = g_xpu.alloc_calls;

	ASSERT_EQ(fi_cntr_export_xpu(cntr, 0, &again), 0);
	EXPECT_EQ(again.fid.prov_ctx, xpu_cntr.fid.prov_ctx);
	EXPECT_EQ(g_xpu.alloc_calls, allocs);
	EXPECT_EQ(g_xpu.free_calls, 0u);
}

TEST_F(EfaXpuExportTest, xpu_cq_open_without_context_returns_einval)
{
	struct fi_cq_attr attr = {};
	struct fid_cq *cq = nullptr;

	attr.format = FI_CQ_FORMAT_DATA;
	attr.flags = FI_XPU;
	EXPECT_EQ(fi_cq_open(resource.domain, &attr, &cq, NULL), -FI_EINVAL);
	EXPECT_EQ(cq, nullptr);
	EXPECT_EQ(g_xpu.alloc_calls, 0u);
}

/*
 * An FI_XPU CQ's ring comes from the context's allocator. However the open
 * fails, the ring and the context reference are given back, so the context
 * can close once the endpoint has.
 */
TEST_F(EfaXpuExportTest, xpu_cq_open_failures_release_the_ring)
{
	struct fi_cq_attr attr = {};
	struct fid_cq *cq = nullptr;
	int fd;

	attr.format = FI_CQ_FORMAT_DATA;
	attr.flags = FI_XPU;
	attr.xpu_ctx = xpu_ctx;

	g_xpu.alloc_error = -FI_ENOMEM;
	EXPECT_EQ(fi_cq_open(resource.domain, &attr, &cq, NULL), -FI_ENOMEM);
	g_xpu.alloc_error = 0;

	/* Memory without the dmabuf fd the NIC needs. */
	EXPECT_EQ(fi_cq_open(resource.domain, &attr, &cq, NULL), -FI_EINVAL);

	/* An fd the NIC refuses: it is not a dmabuf. */
	fd = open("/dev/null", O_RDONLY);
	ASSERT_GE(fd, 0);
	g_xpu.alloc_fd = fd;
	EXPECT_NE(fi_cq_open(resource.domain, &attr, &cq, NULL), 0);
	g_xpu.alloc_fd = -1;
	close(fd);

	EXPECT_EQ(cq, nullptr);
	EXPECT_EQ(g_xpu.alloc_calls, 3u);
	EXPECT_TRUE(g_xpu.live.empty());

	ASSERT_EQ(fi_close(&resource.ep->fid), 0);
	resource.ep = nullptr;
	EXPECT_EQ(fi_close(&xpu_ctx->fid), 0);
	xpu_ctx = nullptr;
}

/*
 * Endpoints are exported and closed while another thread reads the CQ, as a
 * kernel would, first with 64-bit send request IDs and then with a send
 * context table. The reader never reaches freed memory, since the CQ keeps
 * what a closed endpoint's row named; it reports a completion only with the
 * context posted for it, even when the row clears after the claim; and once
 * every endpoint is closed, it drops what is left for them.
 */
TEST_F(EfaXpuExportTest, endpoints_come_and_go_while_the_cq_is_read)
{
	constexpr int eps_cnt = 4, rounds = 64;
	struct Rec {
		uint32_t qpn;
		uint16_t gen;
		uint64_t tag;	/* in the context table at slot 0, or 0 */
	};
	std::vector<Rec> recs(2 * rounds);
	struct fid_xpu_cq xpu_cq = {};
	struct fid_ep *eps[eps_cnt] = {};
	std::atomic<int> cur[eps_cnt];
	std::atomic<bool> stop{false};
	std::atomic<unsigned> reported{0}, bad{0};
	struct efa_xpu_cq *dev_cq;
	std::thread reader;
	void *cq_buf;

	for (auto &c : cur)
		c = -1;

	cq_buf = xpu_test_device_alloc(XPU_TEST_CQ_ENTRIES *
				       XPU_TEST_CQ_ENTRY_SIZE);
	ASSERT_NE(cq_buf, nullptr);
	ASSERT_EQ(efa_test_xpu_install_cq_state(resource.cq, xpu_ctx, cq_buf),
		  0);
	MockEfa::set(&mock_efa);
	EFA_EXPECT_CALL(mock_efa, efadv_query_cq)
		.WillOnce(Invoke([](struct ibv_cq *cq,
				    struct efadv_cq_attr *attr, uint32_t inlen) {
			return efa_test_xpu_fill_cq_attr(attr,
							 XPU_TEST_CQ_ENTRIES,
							 XPU_TEST_CQ_ENTRY_SIZE,
							 nullptr);
		}));
	ASSERT_EQ(fi_cq_export_xpu(resource.cq, 0, &xpu_cq), 0);
	dev_cq = (struct efa_xpu_cq *) (uintptr_t) xpu_cq.fid.prov_ctx;

	/* What the NIC would write for a send of @qpn. */
	auto post_cqe = [dev_cq](uint32_t qpn, uint64_t req_id) {
		uint32_t cc = dev_cq->cc;
		struct efa_io_tx_cdesc tx = {};
		int phase = dev_cq->init_phase ^
			    ((cc >> dev_cq->queue_size_shift) & 1);

		tx.common.req_id = (uint16_t) req_id;
		tx.common.qp_num = (uint16_t) qpn;
		tx.common.flags =
			(uint8_t) ((phase ? EFA_IO_CDESC_COMMON_PHASE_MASK : 0) |
				   (EFA_IO_SEND_QUEUE << 1) | (EFA_IO_SEND << 4));
		tx.req_id_ex.w[0] = (uint16_t) (req_id >> 16);
		tx.req_id_ex.w[1] = (uint16_t) (req_id >> 32);
		tx.req_id_ex.w[2] = (uint16_t) (req_id >> 48);
		memcpy(dev_cq->buf + (cc & dev_cq->queue_mask) *
					     dev_cq->entry_size,
		       &tx, sizeof(tx));
	};
	/*
	 * A completion is either reported with its context or dropped. With a
	 * context table it names slot 0 in its queue's generation; with 64-bit
	 * IDs the ID is the context.
	 */
	auto read_one = [&](const Rec &r, uint64_t id) {
		uint64_t want = r.tag ? r.tag : id;
		struct fi_cq_data_entry e;
		int64_t ret;

		post_cqe(r.qpn, r.tag ? r.gen : id);
		ret = efa_xpu_cq_read(&xpu_cq, &e, 1, FI_XPU_WORK_ITEM,
				      FI_XPU_SHARE_SAFE);
		if (ret == 1 && (uint64_t) (uintptr_t) e.op_context == want)
			reported++;
		else if (ret != -FI_EAGAIN)
			bad++;
		return ret;
	};

	reader = std::thread([&] {
		for (uint64_t n = 0; !stop; n++) {
			int idx = cur[n % eps_cnt];

			if (idx >= 0)
				read_one(recs[idx], (n << 8) | 0x5a);
		}
	});
	struct Join {
		std::thread &t;
		std::atomic<bool> &stop;
		~Join()
		{
			stop = true;
			if (t.joinable())
				t.join();
		}
	} join{reader, stop};

	for (int ctx_table = 0; ctx_table < 2; ctx_table++) {
		sq_has_req_id_64_bit = !ctx_table;
		for (int round = 0; round < rounds; round++) {
			int i = round % eps_cnt, idx = ctx_table * rounds + round;
			struct fid_xpu_ep xpu_ep = {};
			struct efa_xpu_ep *dev_ep;

			/* The reader keeps writing for the closed QP. */
			if (eps[i]) {
				ASSERT_EQ(fi_close(&eps[i]->fid), 0);
				eps[i] = nullptr;
			}
			/* Opening the QP queries its queues too: not the
			 * mock's. */
			MockEfa::set(nullptr);
			ASSERT_EQ(fi_endpoint2(resource.domain, resource.info,
					       &eps[i], FI_XPU, NULL),
				  0);
			ASSERT_EQ(fi_ep_bind(eps[i], &resource.av->fid, 0), 0);
			ASSERT_EQ(fi_ep_bind(eps[i], &resource.cq->fid,
					     FI_SEND | FI_RECV),
				  0);
			ASSERT_EQ(fi_enable(eps[i]), 0);
			expect_qp_wqs_query(true);
			ASSERT_EQ(fi_ep_export_xpu(eps[i], 0, &xpu_ep), 0);
			dev_ep = device_ep(xpu_ep);
			ASSERT_EQ(!dev_ep->sq.ctx, !ctx_table);

			recs[idx].qpn = efa_test_xpu_ep_qpn(eps[i]);
			recs[idx].gen = (uint16_t) dev_ep->sq.shifted_gen;
			if (ctx_table) {
				recs[idx].tag = 0xc0de0000u + (uint64_t) idx;
				dev_ep->sq.ctx[0] = recs[idx].tag;
			}
			cur[i] = idx;
		}
		/* The next phase's reads start from its own endpoints. */
		for (int i = 0; i < eps_cnt; i++) {
			cur[i] = -1;
			ASSERT_EQ(fi_close(&eps[i]->fid), 0);
			eps[i] = nullptr;
		}
	}
	stop = true;
	reader.join();

	EXPECT_EQ(bad, 0u);
	EXPECT_GT(reported, 0u);
	EXPECT_GT(efa_test_xpu_cq_retired(resource.cq), 0u);

	/* With every endpoint closed, their completions are dropped. */
	for (const Rec &r : recs)
		EXPECT_EQ(read_one(r, 0x5a), -FI_EAGAIN);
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
/* The counter equivalent of xpu_cq_open_failures_release_the_ring. */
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
	struct fid_xpu_ep ep_handle = {};
	struct fid_xpu_cq cq_handle = {};
	struct efa_xpu_ep dev_ep = {};
	struct efa_xpu_cq dev_cq = {};
	std::vector<uint8_t> sq_ring;
	std::vector<uint8_t> rq_ring;
	std::vector<uint8_t> cq_ring;
	uint32_t sq_db = 0;
	uint32_t sq_done_cnt = 0;
	uint32_t rq_done_cnt = 0;
	uint32_t rq_db = 0;
	uint8_t data_buf[64] = {};
	struct efa_xpu_desc desc = {};
	struct efa_xpu_peer peer = {};
	/*
	 * The CQ's QP map, as fi_cq_export_xpu() builds it, with a row for
	 * QP 0, the QP number the completions here carry unless a test sets
	 * one. The row has no context tables and no cursors, so the reads take
	 * the context from the request ID and advance nothing; the tests of the
	 * tables and cursors build maps of their own.
	 */
	std::vector<struct efa_xpu_cq_qp> default_map;

	void SetUp() override
	{
		sq_ring.assign(XPU_TEST_SQ_ENTRIES * XPU_TEST_SQ_ENTRY_SIZE, 0);
		rq_ring.assign(XPU_TEST_RQ_ENTRIES * XPU_TEST_RQ_ENTRY_SIZE, 0);
		cq_ring.assign(XPU_TEST_CQ_ENTRIES * XPU_TEST_CQ_ENTRY_SIZE, 0);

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
		dev_cq.version = fi_version();
		dev_cq.queue_mask = XPU_TEST_CQ_ENTRIES - 1;
		dev_cq.queue_size_shift = XPU_TEST_CQ_SHIFT;
		dev_cq.entry_size = XPU_TEST_CQ_ENTRY_SIZE;
		dev_cq.init_phase = 1;
		dev_cq.buf = cq_ring.data();
		/*
		 * The widest format, so one fixture can check every field a
		 * completion carries; the narrower formats are set per test.
		 */
		dev_cq.format = FI_CQ_FORMAT_DATA;
		dev_cq.user_entry_size = sizeof(struct fi_cq_data_entry);
		default_map.assign(XPU_TEST_QP_MAP_ROWS, {});
		default_map[0].state = EFA_XPU_CQ_QP_LIVE;
		dev_cq.qp_map = default_map.data();
		dev_cq.qp_map_mask = XPU_TEST_QP_MAP_ROWS - 1;
		cq_handle.fid.prov_ctx = (uint64_t) (uintptr_t) &dev_cq;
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

	void write_cqe(uint32_t slot, int phase)
	{
		cq_ring[(slot & dev_cq.queue_mask) * dev_cq.entry_size + 3] =
			phase ? EFA_IO_CDESC_COMMON_PHASE_MASK : 0;
	}

	uint8_t *cqe_at(uint32_t slot)
	{
		return cq_ring.data() +
		       (slot & dev_cq.queue_mask) * dev_cq.entry_size;
	}

	static uint8_t cqe_flags(int phase, enum efa_io_queue_type q_type,
				 enum efa_io_send_op_type op_type)
	{
		return (uint8_t) ((phase ? EFA_IO_CDESC_COMMON_PHASE_MASK : 0) |
				  (q_type << 1) | (op_type << 4));
	}

	/* A send-queue completion carrying a 64-bit request ID. */
	void write_tx_cqe(uint32_t slot, int phase,
			  enum efa_io_send_op_type op_type, uint64_t req_id,
			  uint8_t status = 0)
	{
		struct efa_io_tx_cdesc tx = {};

		tx.common.req_id = (uint16_t) req_id;
		tx.common.status = status;
		tx.common.flags = cqe_flags(phase, EFA_IO_SEND_QUEUE, op_type);
		tx.req_id_ex.w[0] = (uint16_t) (req_id >> 16);
		tx.req_id_ex.w[1] = (uint16_t) (req_id >> 32);
		tx.req_id_ex.w[2] = (uint16_t) (req_id >> 48);
		memcpy(cqe_at(slot), &tx, sizeof(tx));
	}

	void write_rx_cqe(uint32_t slot, int phase,
			  enum efa_io_send_op_type op_type, uint16_t req_id,
			  uint32_t length, uint32_t imm = 0,
			  bool unsolicited = false)
	{
		struct efa_io_rx_cdesc_ex rx = {};

		rx.base.common.req_id = req_id;
		rx.base.common.flags =
			cqe_flags(phase, EFA_IO_RECV_QUEUE, op_type);
		if (imm)
			rx.base.common.flags |= EFA_IO_CDESC_COMMON_HAS_IMM_MASK;
		if (unsolicited)
			rx.base.common.flags |=
				EFA_IO_CDESC_COMMON_UNSOLICITED_MASK;
		rx.base.length = (uint16_t) length;
		rx.base.imm = imm;
		rx.u.rdma_write.length_hi = (uint16_t) (length >> 16);
		memcpy(cqe_at(slot), &rx, sizeof(rx));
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

	int post_one(uint64_t flags, uint64_t context = 0)
	{
		struct efa_io_tx_wqe_128 wqe = {};
		struct efa_xpu_group g = solo_group();

		efa_xpu_set_wrid(&wqe.meta, (void *) (uintptr_t) context);
		return efa_xpu_post_wqe_batch(&dev_ep, &g, &wqe, (void *) (uintptr_t) context, flags);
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
		EXPECT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &lead, &wqe, NULL, flags), 0);
		/* The claim's first broadcast is the base. */
		base = g_bcast_log.empty() ? 0 : g_bcast_log[0];

		for (int r = 1; r < size; r++) {
			struct efa_xpu_group g = batch_rank(r, size, base);
			struct efa_io_tx_wqe_128 w = {};

			w.meta.length = 1;
			efa_xpu_set_wrid(&w.meta, (void *) (uintptr_t) r);
			EXPECT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &g, &w, (void *) (uintptr_t) r, flags), 0);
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
					   flags),
			  0);
		base = g_bcast_log.empty() ? 0 : g_bcast_log[0];

		for (int r = 1; r < size; r++) {
			struct efa_xpu_group g = batch_rank(r, size, base);

			EXPECT_EQ(efa_xpu_post_rqe_batch(&dev_ep, &g, data_buf,
						   sizeof(data_buf), desc.lkey,
						   NULL, flags),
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

	ASSERT_EQ(efa_xpu_recv(&ep_handle, data_buf, sizeof(data_buf), &desc,
			       NULL, (void *) (uintptr_t) 1, 0,
			       FI_XPU_WORK_ITEM, FI_XPU_SHARE_SAFE),
		  0);
	EXPECT_EQ(efa_xpu_recv(&ep_handle, data_buf, sizeof(data_buf), &desc,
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

/*
 * Without 64-bit request IDs a send's context goes in the queue's context
 * table at its slot, and the slot goes in the request ID; a device-side read
 * finds the table through the CQ's QP map, hands the context back and counts
 * the completion against the slot. The post is on the ring's second pass, so
 * it needs the slot's first occupant to have been completed.
 */
TEST_F(EfaXpuDeviceTest, a_send_context_goes_through_the_send_context_table)
{
	std::vector<uint64_t> sq_ctx(XPU_TEST_SQ_ENTRIES, 0);
	std::vector<uint32_t> sq_done(XPU_TEST_SQ_ENTRIES, 0);
	std::vector<struct efa_xpu_cq_qp> map(XPU_TEST_QP_MAP_ROWS);
	struct fi_cq_data_entry e = {};
	struct fi_cq_err_entry err = {};
	const uint16_t qpn = 7;

	fill_sq();
	dev_ep.sq.ctx = sq_ctx.data();
	dev_ep.sq.slot_done = sq_done.data();
	/* A generation of 5 in the bits above the slot index. */
	dev_ep.sq.shifted_gen = 5u << XPU_TEST_SQ_SHIFT;
	sq_done[0] = 1;	/* the first pass's occupant has completed */
	ASSERT_EQ(post_one(0, 0xfeedbeefcafe0001ull), 0);

	/*
	 * The slot index, not the context, is the request ID, with the QP
	 * generation above it: the second pass's first post is slot 0.
	 */
	EXPECT_EQ(wqe_at(XPU_TEST_SQ_ENTRIES).meta.req_id,
		  (uint16_t) dev_ep.sq.shifted_gen);
	EXPECT_EQ(wqe_at(XPU_TEST_SQ_ENTRIES).meta.req_id_ex.w[0], 0);
	EXPECT_EQ(sq_ctx[XPU_TEST_SQ_ENTRIES & dev_ep.sq.queue_mask],
		  0xfeedbeefcafe0001ull);

	uint32_t cursor = 0;

	memset(map.data(), 0, map.size() * sizeof(map[0]));
	map[qpn & (XPU_TEST_QP_MAP_ROWS - 1)].qpn = qpn;
	map[qpn & (XPU_TEST_QP_MAP_ROWS - 1)].state = EFA_XPU_CQ_QP_LIVE;
	map[qpn & (XPU_TEST_QP_MAP_ROWS - 1)].sq_done = &cursor;
	map[qpn & (XPU_TEST_QP_MAP_ROWS - 1)].sq_ctx = sq_ctx.data();
	map[qpn & (XPU_TEST_QP_MAP_ROWS - 1)].sq_slot_done = sq_done.data();
	map[qpn & (XPU_TEST_QP_MAP_ROWS - 1)].sq_mask = dev_ep.sq.queue_mask;
	map[qpn & (XPU_TEST_QP_MAP_ROWS - 1)].sq_gen =
		(uint16_t) dev_ep.sq.shifted_gen;
	dev_cq.qp_map = map.data();
	dev_cq.qp_map_mask = XPU_TEST_QP_MAP_ROWS - 1;

	write_tx_cqe(0, 1, EFA_IO_SEND, dev_ep.sq.shifted_gen);
	((struct efa_io_cdesc_common *) cqe_at(0))->qp_num = qpn;
	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, &e, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ((uint64_t) (uintptr_t) e.op_context, 0xfeedbeefcafe0001ull);
	EXPECT_EQ(sq_done[0], 2u);
	EXPECT_EQ(sq_done[1], 0u);
	/* The read also advanced the queue's done cursor. */
	EXPECT_EQ(cursor, 1u);

	/*
	 * A completion from an earlier life of the QP number, generation 4, is
	 * dropped: neither reported nor counted, and the read goes on to the
	 * completion behind it.
	 */
	write_tx_cqe(1, 1, EFA_IO_SEND, (4u << XPU_TEST_SQ_SHIFT) | 1u);
	((struct efa_io_cdesc_common *) cqe_at(1))->qp_num = qpn;
	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, &e, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAGAIN);
	EXPECT_EQ(dev_cq.cc, 2u);
	EXPECT_EQ(sq_done[1], 0u);
	EXPECT_EQ(cursor, 1u);

	/* A failed one is dropped too, not reported as an error. */
	write_tx_cqe(2, 1, EFA_IO_SEND, (4u << XPU_TEST_SQ_SHIFT) | 2u, 1);
	((struct efa_io_cdesc_common *) cqe_at(2))->qp_num = qpn;
	EXPECT_EQ(efa_xpu_cq_readerr(&cq_handle, &err, 0, FI_XPU_WORK_ITEM,
				     FI_XPU_SHARE_SAFE),
		  -FI_EAGAIN);
	EXPECT_EQ(dev_cq.cc, 3u);
	EXPECT_EQ(cursor, 1u);
}

/* A receive's context always goes through the receive context table. */
TEST_F(EfaXpuDeviceTest, a_receive_context_goes_through_the_receive_context_table)
{
	std::vector<uint64_t> rq_ctx(XPU_TEST_RQ_ENTRIES, 0);
	std::vector<uint32_t> rq_done(XPU_TEST_RQ_ENTRIES, 0);
	std::vector<struct efa_xpu_cq_qp> map(XPU_TEST_QP_MAP_ROWS);
	struct fi_cq_data_entry e = {};
	const uint16_t qpn = 9;

	dev_ep.rq.ctx = rq_ctx.data();
	dev_ep.rq.slot_done = rq_done.data();
	dev_ep.rq.shifted_gen = 1u << XPU_TEST_RQ_SHIFT;
	ASSERT_EQ(efa_xpu_recv(&ep_handle, data_buf, sizeof(data_buf), &desc,
			       NULL, (void *) (uintptr_t) 0x5150ull, 0,
			       FI_XPU_WORK_ITEM, FI_XPU_SHARE_SAFE),
		  0);
	EXPECT_EQ(rqe_at(0).req_id, (uint16_t) dev_ep.rq.shifted_gen);
	EXPECT_EQ(rq_ctx[0], 0x5150ull);

	uint32_t cursor = 0;
	struct efa_xpu_cq_qp *row = &map[qpn & (XPU_TEST_QP_MAP_ROWS - 1)];

	memset(map.data(), 0, map.size() * sizeof(map[0]));
	row->qpn = qpn;
	row->state = EFA_XPU_CQ_QP_LIVE;
	row->rq_done = &cursor;
	row->rq_ctx = rq_ctx.data();
	row->rq_slot_done = rq_done.data();
	row->rq_mask = dev_ep.rq.queue_mask;
	row->rq_gen = (uint16_t) dev_ep.rq.shifted_gen;
	dev_cq.qp_map = map.data();
	dev_cq.qp_map_mask = XPU_TEST_QP_MAP_ROWS - 1;

	write_rx_cqe(0, 1, EFA_IO_SEND, dev_ep.rq.shifted_gen,
		     sizeof(data_buf));
	((struct efa_io_cdesc_common *) cqe_at(0))->qp_num = qpn;
	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, &e, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ((uint64_t) (uintptr_t) e.op_context, 0x5150ull);
	EXPECT_EQ(rq_done[0], 1u);
	EXPECT_EQ(cursor, 1u);

	/*
	 * A completion for a QP the map has no row for is dropped, as the host
	 * drops one for a QP it has no entry for.
	 */
	write_rx_cqe(1, 1, EFA_IO_SEND, 1, sizeof(data_buf));
	((struct efa_io_cdesc_common *) cqe_at(1))->qp_num = qpn + 1;
	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, &e, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAGAIN);
	EXPECT_EQ(dev_cq.cc, 2u);
	EXPECT_EQ(cursor, 1u);

	/* So is one from an earlier life of the queue, generation 0. */
	write_rx_cqe(2, 1, EFA_IO_SEND, 2, sizeof(data_buf));
	((struct efa_io_cdesc_common *) cqe_at(2))->qp_num = qpn;
	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, &e, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAGAIN);
	EXPECT_EQ(dev_cq.cc, 3u);
	EXPECT_EQ(rq_done[2], 0u);
	EXPECT_EQ(cursor, 1u);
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

	EXPECT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &g, &wqe, NULL, 0), 0);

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
	ASSERT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &g, &wqe, NULL, 0), 0);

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
	ASSERT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &g, &wqe, NULL, 0), 0);
	g = solo_group();
	ASSERT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &g, &wqe, NULL, 0), 0);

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
	ASSERT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &lead, &wqe, NULL, FI_MORE), 0);
	base = g_bcast_log.empty() ? 0 : g_bcast_log[0];

	for (int r = 1; r < 3; r++) {
		struct efa_xpu_group g = batch_rank(r, 3, base);
		struct efa_io_tx_wqe_128 w = {};

		w.meta.length = 1;
		EXPECT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &g, &w,
						 (void *) (uintptr_t) r, FI_MORE),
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
	ASSERT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &lead, &wqe, NULL, FI_MORE), 0);
	g_bcast_hook = nullptr;
	ASSERT_EQ(g_bcast_log.size() > 1 ? g_bcast_log[1] : 0u, 2u);
	base = g_bcast_log[0];

	for (int r = 1; r < 3; r++) {
		struct efa_xpu_group g = batch_rank(r, 3, base);
		struct efa_io_tx_wqe_128 w = {};

		w.meta.length = 1;
		EXPECT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &g, &w,
						 (void *) (uintptr_t) r, FI_MORE),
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
		efa_xpu_wq_handoff(&dev_ep.sq, 2, 2, 1, 0);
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
		efa_xpu_wq_handoff(&dev_ep.sq, 2, 2, 1, 0);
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
	EXPECT_EQ(efa_xpu_post_wqe_batch(&dev_ep, &lead, &wqe, NULL, FI_MORE), 0);
	g_bcast_hook = nullptr;

	EXPECT_EQ(dev_ep.sq.pc, 5u);
	EXPECT_EQ(sq_db, 5u);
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

	EXPECT_EQ(efa_xpu_send(&ep_handle, data_buf, sizeof(data_buf), &desc, 0,
			       &peer, NULL, 0, FI_XPU_WORK_ITEM,
			       FI_XPU_SHARE_SAFE),
		  0);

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
		EXPECT_EQ(efa_xpu_send(&ep_handle, data_buf, sizeof(data_buf),
				       &desc, 0, &peer, NULL, 0, scope,
				       FI_XPU_SHARE_SAFE),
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
	EXPECT_EQ(efa_xpu_send(&ep_handle, data_buf, sizeof(data_buf), &desc,
			       0x12345678, &peer, NULL, FI_REMOTE_CQ_DATA,
			       FI_XPU_WORK_ITEM, FI_XPU_SHARE_SAFE),
		  0);

	/* Byte swapped, as efa_send_wr_set_imm_data() stores it on the host. */
	EXPECT_TRUE(wqe_at(0).meta.ctrl1 & EFA_IO_TX_META_DESC_HAS_IMM_MASK);
	EXPECT_EQ(wqe_at(0).meta.immediate_data, 0x78563412u);
}

TEST_F(EfaXpuDeviceTest, write_describes_both_ends_of_the_transfer)
{
	desc.lkey = 0xabc;

	EXPECT_EQ(efa_xpu_write(&ep_handle, data_buf, sizeof(data_buf), &desc, 0,
				&peer, 0x1000, 0xdef, NULL, 0,
				FI_XPU_WORK_ITEM, FI_XPU_SHARE_SAFE),
		  0);

	EXPECT_EQ(wqe_at(0).meta.ctrl1 & EFA_IO_TX_META_DESC_OP_TYPE_MASK,
		  EFA_IO_RDMA_WRITE);
	EXPECT_EQ(wqe_at(0).data.rdma_req.remote_mem.rkey, 0xdefu);
	EXPECT_EQ(wqe_at(0).data.rdma_req.remote_mem.buf_addr_lo, 0x1000u);
	EXPECT_EQ(wqe_at(0).data.rdma_req.local_mem[0].lkey, 0xabcu);
	EXPECT_EQ(wqe_at(0).data.rdma_req.local_mem[0].length, 64u);
}

TEST_F(EfaXpuDeviceTest, read_posts_an_rdma_read_descriptor)
{
	EXPECT_EQ(efa_xpu_read(&ep_handle, data_buf, sizeof(data_buf), &desc,
			       &peer, 0x1000, 0xdef, NULL, 0,
			       FI_XPU_WORK_ITEM, FI_XPU_SHARE_SAFE),
		  0);

	EXPECT_EQ(wqe_at(0).meta.ctrl1 & EFA_IO_TX_META_DESC_OP_TYPE_MASK,
		  EFA_IO_RDMA_READ);
	EXPECT_EQ(wqe_at(0).data.rdma_req.remote_mem.buf_addr_lo, 0x1000u);
}

TEST_F(EfaXpuDeviceTest, recv_posts_to_the_receive_queue_and_rings_its_doorbell)
{
	desc.lkey = 0xabc;

	EXPECT_EQ(efa_xpu_recv(&ep_handle, data_buf, sizeof(data_buf), &desc,
			       NULL, NULL, 0, FI_XPU_WORK_ITEM,
			       FI_XPU_SHARE_SAFE),
		  0);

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
	EXPECT_EQ(efa_xpu_recv(&ep_handle, data_buf, sizeof(data_buf), &desc,
			       NULL, NULL, FI_MORE, FI_XPU_WORK_ITEM,
			       FI_XPU_SHARE_SAFE),
		  0);
	EXPECT_EQ(rq_db, 0u);
	EXPECT_EQ(dev_ep.rq.released, 1u);

	EXPECT_EQ(efa_xpu_recv(&ep_handle, data_buf, sizeof(data_buf), &desc,
			       NULL, NULL, 0, FI_XPU_WORK_ITEM,
			       FI_XPU_SHARE_SAFE),
		  0);
	EXPECT_EQ(rq_db, 2u);
}

/*
 * Rows are found by QP number masked to the map's size, so a completion of a
 * QP whose number shares a row with a live QP is dropped, not reported for it.
 */
TEST_F(EfaXpuDeviceTest, cq_read_drops_a_completion_of_a_qp_sharing_a_row)
{
	struct fi_cq_data_entry e;

	write_tx_cqe(0, 1, EFA_IO_SEND, 0x1234);
	((struct efa_io_cdesc_common *) cqe_at(0))->qp_num =
		XPU_TEST_QP_MAP_ROWS;
	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, &e, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAGAIN);
	EXPECT_EQ(dev_cq.cc, 1u);
}

/*
 * The host may clear a row between a read's claim and its read-out. The
 * memory the row names outlives the row, so the completion is still read out
 * with its context and released into its queue; a row taken over by a later
 * life of the QP number is not used.
 */
TEST_F(EfaXpuDeviceTest, a_completion_claimed_before_its_row_clears_keeps_its_context)
{
	std::vector<struct efa_xpu_cq_qp> map(XPU_TEST_QP_MAP_ROWS);
	std::vector<uint64_t> sq_ctx(XPU_TEST_SQ_ENTRIES, 0);
	std::vector<uint32_t> sq_slot(XPU_TEST_SQ_ENTRIES, 0);
	const uint16_t qpn = 7, gen = 5u << XPU_TEST_SQ_SHIFT;
	const struct efa_io_cdesc_common *cqe;
	const struct efa_xpu_cq_qp *qp;
	struct efa_io_rx_cdesc_ex copy;
	struct fi_cq_data_entry e;
	uint32_t cursor = 0, base = 0;
	int head_failed = 0;

	map[qpn].qpn = qpn;
	map[qpn].state = EFA_XPU_CQ_QP_LIVE;
	map[qpn].sq_done = &cursor;
	map[qpn].sq_ctx = sq_ctx.data();
	map[qpn].sq_slot_done = sq_slot.data();
	map[qpn].sq_mask = XPU_TEST_SQ_ENTRIES - 1;
	map[qpn].sq_gen = gen;
	dev_cq.qp_map = map.data();
	sq_ctx[3] = 0xfeed;
	write_tx_cqe(0, 1, EFA_IO_SEND, gen | 3u);
	((struct efa_io_cdesc_common *) cqe_at(0))->qp_num = qpn;

	ASSERT_EQ(efa_xpu_cq_claim_run(&dev_cq, 1, &copy, &base, &head_failed),
		  1u);
	map[qpn].state = EFA_XPU_CQ_QP_EMPTY;

	cqe = (const struct efa_io_cdesc_common *) &copy;
	qp = efa_xpu_cq_claimed_qp(&dev_cq, cqe);
	ASSERT_EQ(qp, &map[qpn]);
	efa_xpu_cq_take_run(&dev_cq, &copy, 1, &e);
	EXPECT_EQ((uint64_t) (uintptr_t) e.op_context, 0xfeedu);
	EXPECT_EQ(sq_slot[3], 1u);
	EXPECT_EQ(cursor, 1u);

	map[qpn].sq_gen = gen + (1u << XPU_TEST_SQ_SHIFT);
	EXPECT_EQ(efa_xpu_cq_claimed_qp(&dev_cq, cqe), nullptr);
}

TEST_F(EfaXpuDeviceTest, cq_read_reports_eagain_on_an_untouched_ring)
{
	struct fi_cq_data_entry e;

	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, &e, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAGAIN);
	EXPECT_EQ(dev_cq.cc, 0u);
}

TEST_F(EfaXpuDeviceTest, cq_read_takes_one_completion_and_advances_the_cursor)
{
	struct fi_cq_data_entry e;

	write_cqe(0, 1);

	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, &e, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ(dev_cq.cc, 1u);
	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, &e, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAGAIN);
	EXPECT_EQ(dev_cq.cc, 1u);
}

/*
 * The expected phase follows from the cursor, so a slot left behind by the
 * previous pass must not be reported again.
 */
TEST_F(EfaXpuDeviceTest, cq_read_expects_the_opposite_phase_after_a_wrap)
{
	struct fi_cq_data_entry e;

	dev_cq.cc = XPU_TEST_CQ_ENTRIES;
	write_cqe(0, 1);

	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, &e, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAGAIN);

	write_cqe(0, 0);

	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, &e, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ(dev_cq.cc, XPU_TEST_CQ_ENTRIES + 1);
}

/*
 * A poll fills the caller's buffer in the format the CQ was opened with, so a
 * kernel reads the same entry out of fi_xpu_cq_read() that a host thread reads
 * out of fi_cq_read() on the same CQ.
 */
TEST_F(EfaXpuDeviceTest, cq_read_fills_a_send_completion_from_its_request_id)
{
	struct fi_cq_data_entry entry = {};

	write_tx_cqe(0, 1, EFA_IO_SEND, 0xfeedfacecafebeefULL);

	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, &entry, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ((uint64_t) (uintptr_t) entry.op_context,
		  0xfeedfacecafebeefULL);
	EXPECT_EQ(entry.flags, (uint64_t) (FI_MSG | FI_SEND));
	EXPECT_EQ(entry.len, 0u);
}

TEST_F(EfaXpuDeviceTest, cq_read_reports_the_rma_direction_of_a_completion)
{
	struct fi_cq_data_entry entry[2] = {};

	write_tx_cqe(0, 1, EFA_IO_RDMA_WRITE, 0x1111);
	write_tx_cqe(1, 1, EFA_IO_RDMA_READ, 0x2222);

	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, entry, 2, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 2);
	EXPECT_EQ(entry[0].flags, (uint64_t) (FI_RMA | FI_WRITE));
	EXPECT_EQ(entry[1].flags, (uint64_t) (FI_RMA | FI_READ));
}

/*
 * A receive completion reports what arrived. Its length has 16 more bits in the
 * extended completion, which is the only way a write of more than 64KiB reports
 * its true length.
 */
TEST_F(EfaXpuDeviceTest, cq_read_fills_a_receive_completion_with_its_length)
{
	struct fi_cq_data_entry entry = {};

	write_rx_cqe(0, 1, EFA_IO_SEND, 9, 4096);

	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, &entry, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ((uint64_t) (uintptr_t) entry.op_context, 9u);
	EXPECT_EQ(entry.flags, (uint64_t) (FI_MSG | FI_RECV));
	EXPECT_EQ(entry.len, 4096u);
}

TEST_F(EfaXpuDeviceTest, cq_read_reports_a_remote_write_with_its_immediate)
{
	struct fi_cq_data_entry entry = {};

	/* The NIC reports the immediate byte swapped, as the sender wrote it. */
	write_rx_cqe(0, 1, EFA_IO_RDMA_WRITE, 0, 0x30000, 0xcdab0000u, true);

	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, &entry, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ(entry.flags, (uint64_t) (FI_RMA | FI_REMOTE_WRITE |
					   FI_REMOTE_CQ_DATA));
	EXPECT_EQ(entry.len, 0x30000u);
	EXPECT_EQ(entry.data, 0xabcdu);
	/* Nothing was posted for it, so there is no context to report. */
	EXPECT_EQ(entry.op_context, nullptr);
}

TEST_F(EfaXpuDeviceTest, cq_read_stops_at_the_count_it_was_given)
{
	struct fi_cq_data_entry entry[4] = {};

	for (uint32_t i = 0; i < 4; i++)
		write_tx_cqe(i, 1, EFA_IO_SEND, 0x100 + i);

	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, entry, 3, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 3);
	EXPECT_EQ(dev_cq.cc, 3u);
	EXPECT_EQ((uint64_t) (uintptr_t) entry[0].op_context, 0x100u);
	EXPECT_EQ((uint64_t) (uintptr_t) entry[2].op_context, 0x102u);

	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, entry, 3, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ((uint64_t) (uintptr_t) entry[0].op_context, 0x103u);
	EXPECT_EQ(dev_cq.cc, 4u);
}

TEST_F(EfaXpuDeviceTest, cq_read_reports_what_is_ready_rather_than_the_count)
{
	struct fi_cq_data_entry entry[4] = {};

	write_tx_cqe(0, 1, EFA_IO_SEND, 0x1);
	write_tx_cqe(1, 1, EFA_IO_SEND, 0x2);

	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, entry, 4, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 2);
	EXPECT_EQ(dev_cq.cc, 2u);
}

/*
 * A narrower format is a prefix of a wider one, so a poll of a CONTEXT or MSG
 * format CQ must write only that prefix - anything beyond the entry belongs to
 * the caller.
 */
TEST_F(EfaXpuDeviceTest, cq_read_writes_only_as_much_as_the_format_asks_for)
{
	struct {
		struct fi_cq_entry entry;
		uint64_t guard;
	} context_buf = { {}, 0x5a5a5a5a5a5a5a5aULL };
	struct {
		struct fi_cq_msg_entry entry;
		uint64_t guard;
	} msg_buf = { {}, 0x5a5a5a5a5a5a5a5aULL };

	dev_cq.format = FI_CQ_FORMAT_CONTEXT;
	dev_cq.user_entry_size = sizeof(struct fi_cq_entry);
	write_rx_cqe(0, 1, EFA_IO_SEND, 3, 64);

	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, &context_buf, 1,
				  FI_XPU_WORK_ITEM, FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ((uint64_t) (uintptr_t) context_buf.entry.op_context, 3u);
	EXPECT_EQ(context_buf.guard, 0x5a5a5a5a5a5a5a5aULL);

	dev_cq.format = FI_CQ_FORMAT_MSG;
	dev_cq.user_entry_size = sizeof(struct fi_cq_msg_entry);
	write_rx_cqe(1, 1, EFA_IO_SEND, 4, 128);

	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, &msg_buf, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  1);
	EXPECT_EQ((uint64_t) (uintptr_t) msg_buf.entry.op_context, 4u);
	EXPECT_EQ(msg_buf.entry.len, 128u);
	EXPECT_EQ(msg_buf.guard, 0x5a5a5a5a5a5a5a5aULL);
}

/*
 * A read never consumes a failing completion: it stays at the head of the
 * queue, the read says so with -FI_EAVAIL, as a host fi_cq_read() does, and
 * fi_xpu_cq_readerr() is what takes it.
 */
TEST_F(EfaXpuDeviceTest, cq_read_leaves_a_failing_completion_for_readerr)
{
	struct fi_cq_data_entry entry = {};
	struct fi_cq_err_entry err = {};

	write_tx_cqe(0, 1, EFA_IO_SEND, 0x77, 8 /* some error status */);

	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, &entry, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAVAIL);
	EXPECT_EQ(entry.op_context, nullptr);
	EXPECT_EQ(dev_cq.cc, 0u);
	/* Every read that reaches it sees the same. */
	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, &entry, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAVAIL);

	ASSERT_EQ(efa_xpu_cq_readerr(&cq_handle, &err, 0, FI_XPU_WORK_ITEM,
				     FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ(dev_cq.cc, 1u);
	EXPECT_EQ((uint64_t) (uintptr_t) err.op_context, 0x77u);
	EXPECT_EQ(err.flags, (uint64_t) (FI_MSG | FI_SEND));
	EXPECT_EQ(err.err, FI_EIO);
	EXPECT_EQ(err.prov_errno, 8);

	/* The error is taken, and polling resumes. */
	EXPECT_EQ(efa_xpu_cq_readerr(&cq_handle, &err, 0, FI_XPU_WORK_ITEM,
				     FI_XPU_SHARE_SAFE),
		  -FI_EAGAIN);
	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, &entry, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAGAIN);
}

/*
 * fi_xpu_cq_readerr() returns err_data as fi_cq_readerr() does: copied into a
 * buffer the caller passed with a non-zero err_data_size, truncated to it, or
 * else as the provider's own string. Either way it is the message efa_strerror()
 * gives the host for the same status.
 */
TEST_F(EfaXpuDeviceTest, cq_readerr_reports_err_data_as_the_host_does)
{
	struct fi_cq_err_entry err = {};
	char buf[128], small[8];
	const char *want = efa_strerror((enum efa_errno) 8);

	write_tx_cqe(0, 1, EFA_IO_SEND, 0x77, 8);
	ASSERT_EQ(efa_xpu_cq_readerr(&cq_handle, &err, 0, FI_XPU_WORK_ITEM,
				     FI_XPU_SHARE_SAFE), 1);
	ASSERT_NE(err.err_data, nullptr);
	EXPECT_STREQ((const char *) err.err_data, want);
	EXPECT_EQ(err.err_data_size, strlen(want) + 1);

	write_tx_cqe(1, 1, EFA_IO_SEND, 0x78, 8);
	memset(&err, 0, sizeof(err));
	err.err_data = buf;
	err.err_data_size = sizeof(buf);
	ASSERT_EQ(efa_xpu_cq_readerr(&cq_handle, &err, 0, FI_XPU_WORK_ITEM,
				     FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ(err.err_data, (void *) buf);
	EXPECT_STREQ(buf, want);
	EXPECT_EQ(err.err_data_size, strlen(want) + 1);

	write_tx_cqe(2, 1, EFA_IO_SEND, 0x79, 8);
	memset(&err, 0, sizeof(err));
	err.err_data = small;
	err.err_data_size = sizeof(small);
	ASSERT_EQ(efa_xpu_cq_readerr(&cq_handle, &err, 0, FI_XPU_WORK_ITEM,
				     FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ(err.err_data, (void *) small);
	EXPECT_EQ(err.err_data_size, sizeof(small));
	EXPECT_EQ(memcmp(small, want, sizeof(small)), 0);
}

/* Completions that did succeed are reported before the error behind them. */
TEST_F(EfaXpuDeviceTest, cq_read_reports_successes_ahead_of_an_error)
{
	struct fi_cq_data_entry entry[4] = {};

	write_tx_cqe(0, 1, EFA_IO_SEND, 0x1);
	write_tx_cqe(1, 1, EFA_IO_SEND, 0x2, 8);

	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, entry, 4, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ((uint64_t) (uintptr_t) entry[0].op_context, 0x1u);
	/* The run stopped before the failure, which is left in place. */
	EXPECT_EQ(dev_cq.cc, 1u);
	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, entry, 4, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAVAIL);
}

/*
 * A read claims every completion already written, up to its count, with one
 * move of the consumer cursor, and leaves the rest for the next read.
 */
TEST_F(EfaXpuDeviceTest, cq_read_claims_the_written_run_at_once)
{
	struct fi_cq_data_entry entry[8] = {};

	write_tx_cqe(0, 1, EFA_IO_SEND, 0x1);
	write_tx_cqe(1, 1, EFA_IO_SEND, 0x2);
	write_tx_cqe(2, 1, EFA_IO_SEND, 0x3);

	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, entry, 2, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 2);
	EXPECT_EQ(dev_cq.cc, 2u);
	EXPECT_EQ((uint64_t) (uintptr_t) entry[0].op_context, 0x1u);
	EXPECT_EQ((uint64_t) (uintptr_t) entry[1].op_context, 0x2u);

	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, entry, 8, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ(dev_cq.cc, 3u);
	EXPECT_EQ((uint64_t) (uintptr_t) entry[0].op_context, 0x3u);
	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, entry, 8, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAGAIN);
}

/*
 * A read longer than one run takes it a run at a time, and each queue's done
 * cursor and slot counts advance by what was read from it, however the
 * completions of two QPs interleave.
 */
TEST_F(EfaXpuDeviceTest, a_read_past_one_run_releases_each_queue_its_own)
{
	std::vector<struct efa_xpu_cq_qp> map(XPU_TEST_QP_MAP_ROWS);
	std::vector<uint64_t> ctx[2] = {
		std::vector<uint64_t>(XPU_TEST_SQ_ENTRIES, 0),
		std::vector<uint64_t>(XPU_TEST_SQ_ENTRIES, 0) };
	std::vector<uint32_t> slot[2] = {
		std::vector<uint32_t>(XPU_TEST_SQ_ENTRIES, 0),
		std::vector<uint32_t>(XPU_TEST_SQ_ENTRIES, 0) };
	const uint16_t qpn[2] = { 7, 9 };
	const uint32_t total = EFA_XPU_CQ_RUN + 4;
	struct fi_cq_data_entry entry[EFA_XPU_CQ_RUN * 2] = {};
	uint32_t cursor[2] = {}, from[2] = {};

	for (int q = 0; q < 2; q++) {
		map[qpn[q]].qpn = qpn[q];
		map[qpn[q]].state = EFA_XPU_CQ_QP_LIVE;
		map[qpn[q]].sq_done = &cursor[q];
		map[qpn[q]].sq_ctx = ctx[q].data();
		map[qpn[q]].sq_slot_done = slot[q].data();
		map[qpn[q]].sq_mask = XPU_TEST_SQ_ENTRIES - 1;
	}
	dev_cq.qp_map = map.data();
	for (uint32_t i = 0; i < total; i++) {
		int q = (i / 3) % 2;

		ctx[q][i] = 0x100u * (q + 1) + i;
		write_tx_cqe(i, 1, EFA_IO_SEND, i);
		((struct efa_io_cdesc_common *) cqe_at(i))->qp_num = qpn[q];
		from[q]++;
	}

	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, entry, EFA_XPU_CQ_RUN * 2,
				  FI_XPU_WORK_ITEM, FI_XPU_SHARE_SAFE),
		  (int) total);
	EXPECT_EQ(dev_cq.cc, total);
	for (uint32_t i = 0; i < total; i++) {
		int q = (i / 3) % 2;

		EXPECT_EQ((uint64_t) (uintptr_t) entry[i].op_context,
			  0x100u * (q + 1) + i);
		EXPECT_EQ(slot[q][i], 1u);
	}
	EXPECT_EQ(cursor[0], from[0]);
	EXPECT_EQ(cursor[1], from[1]);
}

/*
 * Failures are taken one at a time, in order, by fi_xpu_cq_readerr(), so two in
 * a row are both reported and neither is lost.
 */
TEST_F(EfaXpuDeviceTest, consecutive_failures_are_each_taken_by_readerr)
{
	struct fi_cq_data_entry entry = {};
	struct fi_cq_err_entry err = {};

	write_tx_cqe(0, 1, EFA_IO_SEND, 0x1, 8);
	write_tx_cqe(1, 1, EFA_IO_SEND, 0x2, 9);
	write_tx_cqe(2, 1, EFA_IO_SEND, 0x3);

	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, &entry, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAVAIL);
	ASSERT_EQ(efa_xpu_cq_readerr(&cq_handle, &err, 0, FI_XPU_WORK_ITEM,
				     FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ(err.prov_errno, 8);

	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, &entry, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAVAIL);
	ASSERT_EQ(efa_xpu_cq_readerr(&cq_handle, &err, 0, FI_XPU_WORK_ITEM,
				     FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ(err.prov_errno, 9);

	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, &entry, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ((uint64_t) (uintptr_t) entry.op_context, 0x3u);
}

/*
 * A read with no buffer is refused without polling: a completion it consumed
 * could not be reported, so its context would be lost. The completions stay
 * for a read that has somewhere to put them, and the same holds for a failed
 * one and fi_xpu_cq_readerr().
 */
TEST_F(EfaXpuDeviceTest, cq_read_without_a_buffer_is_refused_and_consumes_nothing)
{
	struct fi_cq_data_entry e[2];

	write_tx_cqe(0, 1, EFA_IO_SEND, 0x1);
	write_tx_cqe(1, 1, EFA_IO_SEND, 0x2);

	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, NULL, 8, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EINVAL);
	EXPECT_EQ(dev_cq.cc, 0u);
	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, e, 2, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 2);
	EXPECT_EQ(dev_cq.cc, 2u);

	write_tx_cqe(2, 1, EFA_IO_SEND, 0x3, 8);
	EXPECT_EQ(efa_xpu_cq_readerr(&cq_handle, NULL, 0, FI_XPU_WORK_ITEM,
				     FI_XPU_SHARE_SAFE),
		  -FI_EINVAL);
	EXPECT_EQ(dev_cq.cc, 2u);
}

TEST_F(EfaXpuDeviceTest, cq_readerr_reports_eagain_when_nothing_has_failed)
{
	struct fi_cq_err_entry err = {};

	EXPECT_EQ(efa_xpu_cq_readerr(&cq_handle, &err, 0, FI_XPU_WORK_ITEM,
				     FI_XPU_SHARE_SAFE),
		  -FI_EAGAIN);
}

/*
 * A read is one poll for its group at every scope, and at the work item scope
 * that group is the calling thread: it polls with its own buffer and count,
 * with no thread to agree with and nothing to pass on. Two threads reading one
 * queue that way take different completions, as two groups would.
 */
TEST_F(EfaXpuDeviceTest, a_work_item_read_is_a_group_of_one_thread)
{
	struct fi_cq_data_entry first = {}, second = {};

	write_tx_cqe(0, 1, EFA_IO_SEND, 0x1111ull);
	write_tx_cqe(1, 1, EFA_IO_SEND, 0x2222ull);

	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, &first, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 1);
	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, &second, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ((uintptr_t) first.op_context, 0x1111ull);
	EXPECT_EQ((uintptr_t) second.op_context, 0x2222ull);
	EXPECT_EQ(dev_cq.cc, 2u);
}

/*
 * A read returns the successes ahead of a failure and stops there; the failure
 * stays at the head, reported by every read, until readerr takes it, and the
 * completions behind it are read only after that.
 */
TEST_F(EfaXpuDeviceTest, a_failure_is_reported_once_and_in_order)
{
	struct fi_cq_data_entry e[3] = {};
	struct fi_cq_err_entry err = {};

	write_tx_cqe(0, 1, EFA_IO_SEND, 0x1111ull);
	write_tx_cqe(1, 1, EFA_IO_SEND, 0x2222ull, 1);
	write_tx_cqe(2, 1, EFA_IO_SEND, 0x3333ull);

	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, e, 3, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ((uintptr_t) e[0].op_context, 0x1111ull);
	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, e, 3, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAVAIL);
	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, e, 3, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAVAIL);
	ASSERT_EQ(efa_xpu_cq_readerr(&cq_handle, &err, 0, FI_XPU_WORK_ITEM,
				     FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ((uintptr_t) err.op_context, 0x2222ull);
	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, e, 3, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ((uintptr_t) e[0].op_context, 0x3333ull);
	EXPECT_EQ(dev_cq.cc, 3u);
}

/*
 * Reads may overlap: each claims its own run with a compare and swap on the
 * consumer cursor, so readers with buffers and counts of their own take
 * disjoint completions, in queue order, and the cursor only moves forward. A
 * host build has one thread, so the readers here take turns, which is what
 * the claim makes overlapping ones equivalent to.
 */
TEST_F(EfaXpuDeviceTest, readers_with_their_own_buffers_take_disjoint_runs)
{
	struct fi_cq_data_entry a[4] = {}, b[3] = {};

	for (uint32_t i = 0; i < 6; i++)
		write_tx_cqe(i, 1, EFA_IO_SEND, 0x1000ull + i);

	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, a, 4, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 4);
	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, b, 3, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 2);
	for (uint32_t i = 0; i < 4; i++)
		EXPECT_EQ((uintptr_t) a[i].op_context, 0x1000ull + i);
	for (uint32_t i = 0; i < 2; i++)
		EXPECT_EQ((uintptr_t) b[i].op_context, 0x1004ull + i);
	EXPECT_EQ(dev_cq.cc, 6u);
	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, b, 3, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAGAIN);
}

/*
 * A failure is never taken by a read, so every reader stops before it and
 * reports it; exactly one error read takes it, and an error read that finds
 * no failure at the head takes nothing.
 */
TEST_F(EfaXpuDeviceTest, one_error_read_takes_a_failure_every_reader_sees)
{
	struct fi_cq_data_entry e[4] = {};
	struct fi_cq_err_entry err = {};

	write_tx_cqe(0, 1, EFA_IO_SEND, 0x1111ull, 1);
	write_tx_cqe(1, 1, EFA_IO_SEND, 0x2222ull);

	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, e, 4, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAVAIL);
	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, e, 2, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EAVAIL);
	EXPECT_EQ(dev_cq.cc, 0u);

	ASSERT_EQ(efa_xpu_cq_readerr(&cq_handle, &err, 0, FI_XPU_WORK_ITEM,
				     FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ((uintptr_t) err.op_context, 0x1111ull);
	EXPECT_EQ(efa_xpu_cq_readerr(&cq_handle, &err, 0, FI_XPU_WORK_ITEM,
				     FI_XPU_SHARE_SAFE),
		  -FI_EAGAIN);

	ASSERT_EQ(efa_xpu_cq_read(&cq_handle, e, 4, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE), 1);
	EXPECT_EQ((uintptr_t) e[0].op_context, 0x2222ull);
	EXPECT_EQ(dev_cq.cc, 2u);
}

TEST_F(EfaXpuDeviceTest, counter_calls_ignore_the_scope)
{
	volatile uint64_t value = 42, err_value = 3;
	struct efa_xpu_cntr cntr = {};
	struct fid_xpu_cntr handle = {};

	cntr.version = fi_version();
	cntr.value = &value;
	cntr.err_value = &err_value;
	handle.fid.prov_ctx = (uint64_t) (uintptr_t) &cntr;

	for (int scope : { FI_XPU_WORK_ITEM, FI_XPU_SUBGROUP,
			   FI_XPU_WORK_GROUP }) {
		SCOPED_TRACE(scope);
		EXPECT_EQ(efa_xpu_cntr_read(&handle, scope,
					    FI_XPU_SHARE_SAFE), 42u);
		EXPECT_EQ(efa_xpu_cntr_readerr(&handle, scope,
					       FI_XPU_SHARE_SAFE), 3u);
		EXPECT_EQ(efa_xpu_cntr_wait(&handle, 42, -1, scope,
					    FI_XPU_SHARE_SAFE), 0);
	}
}

/* As fi_cntr_wait(), an error counted during the wait ends it. */
TEST_F(EfaXpuDeviceTest, counter_wait_returns_eavail_when_an_error_is_counted)
{
	volatile uint64_t value = 0, err_value = 3;
	struct efa_xpu_cntr cntr = {};
	struct fid_xpu_cntr handle = {};

	cntr.version = fi_version();
	cntr.value = &value;
	cntr.err_value = &err_value;
	handle.fid.prov_ctx = (uint64_t) (uintptr_t) &cntr;

	std::thread nic([&] {
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
		err_value = 4;
	});
	EXPECT_EQ(efa_xpu_cntr_wait(&handle, 1, -1, FI_XPU_WORK_ITEM,
				    FI_XPU_SHARE_SAFE),
		  -FI_EAVAIL);
	nic.join();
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

/* A provider that leaves an XPU op unset, or predates it, gets -FI_ENOSYS. */
TEST(EfaXpuCoreTest, xpu_wrappers_refuse_a_missing_op)
{
	struct fi_ops_domain dom_ops = {};
	struct fi_ops_ep ep_ops = {};
	struct fi_ops_cq cq_ops = {};
	struct fi_ops_cntr cntr_ops = {};
	struct fid_domain domain = {};
	struct fid_ep ep = {};
	struct fid_cq cq = {};
	struct fid_cntr cntr = {};
	struct fid_xpu_ctx *ctx = nullptr;
	struct fid_xpu_ep xpu_ep = {};
	struct fid_xpu_cq xpu_cq = {};
	struct fid_xpu_cntr xpu_cntr = {};
	struct fi_xpu_attr attr = {};

	dom_ops.size = sizeof(dom_ops);
	ep_ops.size = sizeof(ep_ops);
	cq_ops.size = sizeof(cq_ops);
	cntr_ops.size = sizeof(cntr_ops);
	domain.ops = &dom_ops;
	ep.ops = &ep_ops;
	cq.ops = &cq_ops;
	cntr.ops = &cntr_ops;

	for (int old = 0; old < 2; old++) {
		if (old) {
			dom_ops.size = offsetof(struct fi_ops_domain, xpu_ctx);
			ep_ops.size = offsetof(struct fi_ops_ep, export_xpu);
			cq_ops.size = offsetof(struct fi_ops_cq, export_xpu);
			cntr_ops.size = offsetof(struct fi_ops_cntr, export_xpu);
		}
		EXPECT_EQ(fi_xpu_ctx(&domain, &attr, &ctx, NULL), -FI_ENOSYS);
		EXPECT_EQ(fi_ep_export_xpu(&ep, 0, &xpu_ep), -FI_ENOSYS);
		EXPECT_EQ(fi_cq_export_xpu(&cq, FI_XPU, &xpu_cq), -FI_ENOSYS);
		EXPECT_EQ(fi_cntr_export_xpu(&cntr, FI_XPU, &xpu_cntr),
			  -FI_ENOSYS);
	}
}

/*
 * A value that is not a scope has to be refused before anything is claimed, or
 * a kernel would leave a hole in the queue behind.
 */
TEST_F(EfaXpuDeviceTest, a_value_that_is_not_a_scope_is_refused_without_posting)
{
	EXPECT_EQ(efa_xpu_send(&ep_handle, data_buf, sizeof(data_buf), &desc, 0,
			       &peer, NULL, 0, 0x7fff, FI_XPU_SHARE_SAFE),
		  -FI_EOPNOTSUPP);
	EXPECT_EQ(efa_xpu_recv(&ep_handle, data_buf, sizeof(data_buf), &desc,
			       NULL, NULL, 0, 0x7fff, FI_XPU_SHARE_SAFE),
		  -FI_EOPNOTSUPP);
	EXPECT_EQ(efa_xpu_write(&ep_handle, data_buf, sizeof(data_buf), &desc, 0,
				&peer, 0x1000, 0xdef, NULL, 0, 0x7fff,
				FI_XPU_SHARE_SAFE),
		  -FI_EOPNOTSUPP);
	EXPECT_EQ(efa_xpu_read(&ep_handle, data_buf, sizeof(data_buf), &desc,
			       &peer, 0x1000, 0xdef, NULL, 0, 0x7fff,
			       FI_XPU_SHARE_SAFE),
		  -FI_EOPNOTSUPP);
	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, NULL, 1, 0x7fff,
				  FI_XPU_SHARE_SAFE),
		  -FI_EOPNOTSUPP);
	EXPECT_EQ(efa_xpu_cq_readerr(&cq_handle, NULL, 0, 0x7fff,
				     FI_XPU_SHARE_SAFE),
		  -FI_EOPNOTSUPP);

	EXPECT_EQ(dev_ep.sq.pc, 0u);
	EXPECT_EQ(dev_ep.rq.pc, 0u);
	EXPECT_EQ(sq_db, 0u);
	EXPECT_EQ(rq_db, 0u);
	EXPECT_EQ(dev_cq.cc, 0u);
}

/*
 * A handle exported by a library older than the layouts this header describes
 * cannot be interpreted, so it is refused rather than misread.
 */
TEST_F(EfaXpuDeviceTest, a_handle_from_an_older_library_is_refused)
{
	dev_ep.version = FI_VERSION(2, 6);
	dev_cq.version = FI_VERSION(2, 6);

	EXPECT_EQ(efa_xpu_send(&ep_handle, data_buf, sizeof(data_buf), &desc, 0,
			       &peer, NULL, 0, FI_XPU_WORK_ITEM,
			       FI_XPU_SHARE_SAFE),
		  -FI_EOPNOTSUPP);
	EXPECT_EQ(efa_xpu_recv(&ep_handle, data_buf, sizeof(data_buf), &desc,
			       NULL, NULL, 0, FI_XPU_WORK_ITEM,
			       FI_XPU_SHARE_SAFE),
		  -FI_EOPNOTSUPP);
	EXPECT_EQ(efa_xpu_cq_read(&cq_handle, NULL, 1, FI_XPU_WORK_ITEM,
				  FI_XPU_SHARE_SAFE),
		  -FI_EOPNOTSUPP);
	EXPECT_EQ(efa_xpu_cq_readerr(&cq_handle, NULL, 0, FI_XPU_WORK_ITEM,
				     FI_XPU_SHARE_SAFE),
		  -FI_EOPNOTSUPP);
	EXPECT_EQ(dev_ep.sq.pc, 0u);
	EXPECT_EQ(dev_cq.cc, 0u);

	volatile uint64_t value = 0;
	struct efa_xpu_cntr cntr = {};
	struct fid_xpu_cntr cntr_handle = {};

	cntr.version = FI_VERSION(2, 6);
	cntr.value = &value;
	cntr_handle.fid.prov_ctx = (uint64_t) (uintptr_t) &cntr;
	EXPECT_EQ(efa_xpu_cntr_wait(&cntr_handle, 1, -1, FI_XPU_WORK_ITEM,
				    FI_XPU_SHARE_SAFE),
		  -FI_EOPNOTSUPP);
}
