/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All
 * rights reserved. */

#ifndef EFA_GTEST_COMMON_MOCKS_H
#define EFA_GTEST_COMMON_MOCKS_H

#include "config.h"

#if HAVE_CUDA && HAVE_CUDA_CTX_SYNC_MEMOPS
#include <cuda.h>
#endif

#include <bitset>
#include <gmock/gmock.h>
#include <vector>
#include <infiniband/efadv.h>
#include <infiniband/verbs.h>
#include <rdma/fabric.h>
#include <rdma/fi_domain.h>

struct efa_av;
struct efa_av_array;
struct efa_prv_reverse_av;
struct efa_av_entry;
struct util_av;
struct ofi_mr_map;
struct fi_mr_attr;
struct efa_ibv_cq;
struct efa_proto_pke;
struct ofi_bufpool;
struct efa_qp;
struct efa_ah;
struct efa_device;
struct efa_proto_ep;
struct efa_proto_ope;
struct dlist_entry;

/*
 * efadv_query_cq only exists in a recent enough rdma-core, so it is mocked -
 * and wrapped, in prov/efa/Makefile.include - under the condition that says it
 * exists. A mock of a function rdma-core lacks would refer to a __real_ symbol
 * nothing defines, and a wrap of one the provider calls with no mock to stand
 * in would leave __wrap_ undefined. efadv_query_qp_wqs is mocked the same way
 * in EFA_MOCK_FUNCTIONS_QUERY_QP_WQS below.
 */

#if HAVE_EFADV_QUERY_CQ
#define EFA_MOCK_QUERY_CQ(X)                                                   \
	X(int, efadv_query_cq,                                                 \
	  (struct ibv_cq * ibvcq, struct efadv_cq_attr * attr,                 \
	   uint32_t inlen),                                                    \
	  (ibvcq, attr, inlen))
#else
#define EFA_MOCK_QUERY_CQ(X)
#endif

#define EFA_MOCK_XPU_FUNCTIONS(X)                                              \
	EFA_MOCK_QUERY_CQ(X)

/*
 * X-macro list of every mocked function. Each row is
 *   X(ret, name, (param decls), (arg names))
 *
 * To add a new mocked function:
 *   1. Add a row to EFA_MOCK_FUNCTIONS
 *   2. Add any needed forward struct declarations above
 *   3. Add -Wl,--wrap=<name> to prov_efa_test_gtest_efa_gtest_LDFLAGS
 *      in prov/efa/Makefile.include
 *
 * A function the installed rdma-core may not have gets its row from a
 * conditional group below instead, so that neither the row nor its wrapper
 * exists where the real symbol does not.
 */

#if HAVE_EFADV_QUERY_QP_WQS
#define EFA_MOCK_FUNCTIONS_QUERY_QP_WQS(X)                                     \
	X(int, efadv_query_qp_wqs,                                             \
	  (struct ibv_qp * ibvqp, struct efadv_wq_attr * sq_attr,              \
	   struct efadv_wq_attr * rq_attr, uint32_t inlen),                    \
	  (ibvqp, sq_attr, rq_attr, inlen))
#else
#define EFA_MOCK_FUNCTIONS_QUERY_QP_WQS(X)
#endif

#if HAVE_CUDA && HAVE_CUDA_CTX_SYNC_MEMOPS
#define EFA_MOCK_FUNCTIONS_CUDA_CTX_SYNC_MEMOPS(X)                            \
	X(CUresult, ofi_cuDevicePrimaryCtxGetState,                           \
	  (CUdevice dev, unsigned int *flags, int *active),                   \
	  (dev, flags, active))                                               \
	X(CUresult, ofi_cuDevicePrimaryCtxSetFlags,                           \
	  (CUdevice dev, unsigned int flags), (dev, flags))
#else
#define EFA_MOCK_FUNCTIONS_CUDA_CTX_SYNC_MEMOPS(X)
#endif

#define EFA_MOCK_FUNCTIONS(X)                                                  \
	X(int, cuda_set_sync_memops, (void *ptr), (ptr))                        \
	X(struct ibv_ah *, ibv_create_ah,                                      \
	  (struct ibv_pd * pd, struct ibv_ah_attr * attr), (pd, attr))         \
	X(int, ibv_destroy_ah, (struct ibv_ah * ibv_ah), (ibv_ah))             \
	X(int, efadv_query_ah,                                                 \
	  (struct ibv_ah * ibv_ah, struct efadv_ah_attr * attr,                \
	   uint32_t inlen),                                                    \
	  (ibv_ah, attr, inlen))                                               \
	X(int, efa_av_reverse_av_add,                                          \
	  (struct efa_av_array * cur_reverse_av,                               \
	   struct efa_av_entry * entry),                                       \
	  (cur_reverse_av, entry))                                             \
	X(bool, efa_ibv_cq_is_empty_unlocked, (struct efa_ibv_cq * ibv_cq),    \
	  (ibv_cq))                                                            \
	X(int, efa_ibv_cq_start_poll,                                          \
	  (struct efa_ibv_cq * ibv_cq, struct ibv_poll_cq_attr * attr),        \
	  (ibv_cq, attr))                                                      \
	X(int, efa_ibv_cq_next_poll, (struct efa_ibv_cq * ibv_cq), (ibv_cq))   \
	X(int, efa_ibv_cq_next_poll_unsafe, (struct efa_ibv_cq * ibv_cq),      \
	  (ibv_cq))                                                            \
	X(void, efa_ibv_cq_end_poll, (struct efa_ibv_cq * ibv_cq), (ibv_cq))   \
	X(void, efa_ibv_cq_end_poll_unsafe, (struct efa_ibv_cq * ibv_cq),      \
	  (ibv_cq))                                                            \
	X(enum ibv_wc_opcode, efa_ibv_cq_wc_read_opcode,                       \
	  (struct efa_ibv_cq * ibv_cq), (ibv_cq))                              \
	X(uint32_t, efa_ibv_cq_wc_read_vendor_err,                             \
	  (struct efa_ibv_cq * ibv_cq), (ibv_cq))                              \
	X(uint32_t, efa_ibv_cq_wc_read_qp_num, (struct efa_ibv_cq * ibv_cq),   \
	  (ibv_cq))                                                            \
	X(unsigned int, efa_ibv_cq_wc_read_wc_flags,                           \
	  (struct efa_ibv_cq * ibv_cq), (ibv_cq))                              \
	X(uint32_t, efa_ibv_cq_wc_read_imm_data,                               \
	  (struct efa_ibv_cq * ibv_cq), (ibv_cq))                              \
	X(uint32_t, efa_ibv_cq_wc_read_byte_len, (struct efa_ibv_cq * ibv_cq), \
	  (ibv_cq))                                                            \
	X(uint32_t, efa_ibv_cq_wc_read_src_qp, (struct efa_ibv_cq * ibv_cq),   \
	  (ibv_cq))                                                            \
	X(uint32_t, efa_ibv_cq_wc_read_slid, (struct efa_ibv_cq * ibv_cq),     \
	  (ibv_cq))                                                            \
	X(int, efa_ibv_cq_wc_read_sgid,                                        \
	  (struct efa_ibv_cq * ibv_cq, union ibv_gid * sgid), (ibv_cq, sgid))   \
	X(fi_addr_t, efa_proto_av_reverse_lookup,                                \
	  (struct efa_av * av, uint16_t ahn, uint16_t qpn,                      \
	   struct efa_proto_pke *pkt_entry),                                     \
	  (av, ahn, qpn, pkt_entry))                                           \
	X(fi_addr_t, efa_proto_av_reverse_lookup_unsafe,                         \
	  (struct efa_av * av, uint16_t ahn, uint16_t qpn,                      \
	   struct efa_proto_pke *pkt_entry),                                     \
	  (av, ahn, qpn, pkt_entry))                                           \
	X(fi_addr_t, ofi_av_lookup_fi_addr,                                    \
	  (struct util_av * av, const void *addr), (av, addr))                 \
	X(bool, efa_ibv_cq_wc_is_unsolicited, (struct efa_ibv_cq * ibv_cq),    \
	  (ibv_cq))                                                            \
	X(int, ofi_mr_map_insert,                                              \
	  (struct ofi_mr_map * map, const struct fi_mr_attr *attr,             \
	   uint64_t *key, void *context, uint64_t flags),                      \
	  (map, attr, key, context, flags))                                    \
	X(int, efa_device_read_random,                                         \
	  (struct efa_device * device, void *buf, size_t len),                 \
	  (device, buf, len))                                                  \
	X(struct efa_proto_pke *, efa_proto_pke_clone,                             \
	  (struct efa_proto_pke * src, struct ofi_bufpool * pkt_pool,            \
	   int alloc_type),                                                    \
	  (src, pkt_pool, alloc_type))                                         \
	X(int, efa_qp_post_recv,                                               \
	  (struct efa_qp * qp, struct ibv_recv_wr * wr,                        \
	   struct ibv_recv_wr * *bad),                                         \
	  (qp, wr, bad))                                                       \
	X(int, efa_qp_post_send,                                               \
	  (struct efa_qp * qp, const struct ibv_sge *sge_list,                 \
	   const struct ibv_data_buf *inline_data_list, size_t iov_count,      \
	   bool use_inline, uintptr_t wr_id, uint64_t data, uint64_t flags,    \
	   struct efa_ah *ah, uint32_t qpn, uint32_t qkey),                    \
	  (qp, sge_list, inline_data_list, iov_count, use_inline, wr_id, data, \
	   flags, ah, qpn, qkey))                                              \
	X(int, efa_qp_post_read,                                               \
	  (struct efa_qp * qp, const struct ibv_sge *sge_list,                 \
	   size_t sge_count, uint32_t remote_key, uint64_t remote_addr,        \
	   uintptr_t wr_id, uint64_t flags, struct efa_ah *ah, uint32_t qpn,   \
	   uint32_t qkey),                                                     \
	  (qp, sge_list, sge_count, remote_key, remote_addr, wr_id, flags, ah, \
	   qpn, qkey))                                                         \
	X(int, efa_qp_post_write,                                              \
	  (struct efa_qp * qp, const struct ibv_sge *sge_list,                 \
	   size_t sge_count, const struct ibv_data_buf *inline_data_list,      \
	   bool use_inline, uint32_t remote_key, uint64_t remote_addr,         \
	   uintptr_t wr_id, uint64_t data, uint64_t flags, struct efa_ah *ah,  \
	   uint32_t qpn, uint32_t qkey,                                        \
	   const struct efa_comp_action_wr *sig),                             \
	  (qp, sge_list, sge_count, inline_data_list, use_inline, remote_key,  \
	   remote_addr, wr_id, data, flags, ah, qpn, qkey, sig))               \
	X(struct ibv_qp *, efadv_create_qp_ex,                                 \
	  (struct ibv_context * ibvctx, struct ibv_qp_init_attr_ex * attr_ex,  \
	   struct efadv_qp_init_attr * efa_attr, uint32_t inlen),              \
	  (ibvctx, attr_ex, efa_attr, inlen))                                  \
	X(ssize_t, efa_proto_ep_post_queued_pkts,                                \
	  (struct efa_proto_ep * ep, struct dlist_entry * pkts), (ep, pkts))     \
	X(int, efa_proto_pke_read,                                               \
	  (struct efa_proto_pke * pkt_entry, void *local_buf, size_t len,        \
	   void *desc, uint64_t remote_buf, size_t remote_key),                \
	  (pkt_entry, local_buf, len, desc, remote_buf, remote_key))           \
	X(int, efa_copy_from_hmem,                                             \
	  (void *desc, void *dest, const void *src, size_t size),              \
	  (desc, dest, src, size))                                             \
	X(int, efa_copy_to_hmem,                                               \
	  (void *desc, void *dest, const void *src, size_t size),              \
	  (desc, dest, src, size))                                             \
	X(int, ibv_modify_qp,                                                  \
	  (struct ibv_qp * qp, struct ibv_qp_attr * attr, int attr_mask),      \
	  (qp, attr, attr_mask))                                               \
	X(ssize_t, ofi_copy_from_hmem_iov,                                     \
	  (void *dest, size_t size, enum fi_hmem_iface hmem_iface,             \
	   uint64_t device, const struct iovec *hmem_iov,                      \
	   size_t hmem_iov_count, uint64_t hmem_iov_offset),                   \
	  (dest, size, hmem_iface, device, hmem_iov, hmem_iov_count,           \
	   hmem_iov_offset))                                                   \
	X(ssize_t, ofi_dev_reg_copy_from_hmem_iov,                             \
	  (void *dest, size_t size, enum fi_hmem_iface hmem_iface,             \
	   uint64_t handle, const struct iovec *hmem_iov,                      \
	   size_t hmem_iov_count, uint64_t hmem_iov_offset),                   \
	  (dest, size, hmem_iface, handle, hmem_iov, hmem_iov_count,           \
	   hmem_iov_offset))                                                   \
	X(ssize_t, ofi_copy_to_hmem_iov,                                       \
	  (enum fi_hmem_iface hmem_iface, uint64_t device,                     \
	   const struct iovec *hmem_iov, size_t hmem_iov_count,                \
	   uint64_t hmem_iov_offset, const void *src, size_t size),            \
	  (hmem_iface, device, hmem_iov, hmem_iov_count, hmem_iov_offset, src, \
	   size))                                                              \
	EFA_MOCK_FUNCTIONS_QUERY_QP_WQS(X)                                    \
	EFA_MOCK_FUNCTIONS_CUDA_CTX_SYNC_MEMOPS(X) \
	EFA_MOCK_XPU_FUNCTIONS(X)

/* --- Generator macros --- */

#define EFA_MOCK_GEN_METHOD(ret, name, params, args) \
	MOCK_METHOD(ret, name, params);

#define EFA_MOCK_GEN_REAL_DECL(ret, name, params, args) \
	ret __real_##name params;

#define EFA_MOCK_GEN_ENUM(ret, name, params, args) FN_##name,

class MockEfa
{
	public:
	EFA_MOCK_FUNCTIONS(EFA_MOCK_GEN_METHOD)

	/* FN_COUNT is the last member of the enum, hence the number of wrapped fns */
	enum Fn { EFA_MOCK_FUNCTIONS(EFA_MOCK_GEN_ENUM) FN_COUNT };

	void arm(Fn fn) { armed_.set(fn); }
	/* test whether a wrapped function should be mocked in the current test */
	bool is_armed(Fn fn) const { return armed_.test(fn); }

	static MockEfa *get();
	static void set(MockEfa *instance);

	private:
	std::bitset<FN_COUNT> armed_;
};

#define EFA_EXPECT_CALL(obj, name, ...)                                    \
	((obj).arm(MockEfa::FN_##name),                                    \
	 EXPECT_CALL(obj, GMOCK_PP_IF(GMOCK_PP_IS_EMPTY(__VA_ARGS__), name, \
				      name(__VA_ARGS__))))

// Generate the declarations of the real function prototypes
extern "C" {
EFA_MOCK_FUNCTIONS(EFA_MOCK_GEN_REAL_DECL)
}

/* Largest number of malloc failures we can inject */
#define EFA_TEST_MALLOC_FAIL_MAX 64

/**
 * @brief Fail selected mallocs by 0-based ordinal after calling this function;
 * all others go to real malloc.
 * @param[in] ordinals	0-based malloc ordinals to fail (each in
 *			[0, EFA_TEST_MALLOC_FAIL_MAX)), e.g. {1, 3} fails the 2nd
 *			and 4th malloc. Order and duplicates don't matter.
 */
void efa_test_fail_mallocs(const std::vector<unsigned> &ordinals);

/**
 * @brief Arm every data path op with a mock that does nothing.
 *
 * The data path ops reach the real device when unmocked, so a fixture that is
 * not about the data path calls this to keep the device out of it: posts report
 * success without submitting, and the CQ reports no completion. Expectations are
 * WillRepeatedly, so they neither require nor forbid any call, and a later
 * EFA_EXPECT_CALL on the same op takes precedence over them.
 */
void efa_test_arm_inert_data_path(MockEfa &mock);

#endif /* EFA_GTEST_COMMON_MOCKS_H */
