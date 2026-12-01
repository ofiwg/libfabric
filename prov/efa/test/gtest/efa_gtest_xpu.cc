/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include <config.h>
#include "efa_gtest_common_helpers.h"
#include "efa_gtest_common_mocks.h"
#include "efa_gtest_common_resource.h"
#include "efa_gtest_xpu_utils.h"
#include <gtest/gtest.h>
#include <rdma/fi_xpu.h>
#include "fi_xpu_device_efa.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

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
		*fd = -1;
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
 * Whether the device can expose its queues to an XPU. That is only readable
 * once the provider has initialized, which the first fi_getinfo() does.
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
			GTEST_SKIP() << "device cannot export its queues";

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
		resource.hints = hints;

		ret = fi_getinfo(FI_VERSION(2, 7), NULL, NULL, 0ULL, hints,
				 &resource.info);
		ASSERT_EQ(ret, 0) << "fi_getinfo failed: " << fi_strerror(-ret);
		/* efa-direct does not negotiate FI_XPU yet: the endpoint gets it
		 * from the fi_endpoint2() flags alone. */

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
 * The group primitives, compiled here as host code, where every group is the
 * calling thread alone.
 */
class EfaXpuDeviceTest : public Test
{
	protected:
	struct efa_xpu_ep dev_ep = {};
};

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
