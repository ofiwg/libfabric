/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

/*
 * C-linkage helper functions for gtest.
 *
 * EFA internal headers (efa.h, efa_av.h, etc.) cannot be included from C++
 * because they transitively pull in unix/osd.h which uses C _Complex types.
 * Functions in this file are implemented in efa_gtest_common_helpers.c
 * (compiled as C) and provide a C++-callable interface to EFA internals that
 * the test files need but cannot access directly.
 */

#ifndef EFA_GTEST_COMMON_HELPERS_H
#define EFA_GTEST_COMMON_HELPERS_H

#include <stdbool.h>
#include <stdint.h>
#include <rdma/fabric.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct efa_ep_addr;
struct efa_proto_ep;
struct efa_proto_ope;
struct efa_proto_ctsdata_send_progress;
struct efa_proto_runt_send_progress;
struct efa_proto_peer;
struct efa_proto_iface;

/**
 * @brief Construct a txe of any protocol in a pool entry cleared past its base
 *
 * The RMA and local read paths set some of a txe's fields outside its
 * protocol's fill_txe(), so a test that builds a txe without those paths
 * starts from a cleared entry.
 */
void efa_test_txe_construct(struct efa_proto_ope *txe, struct efa_proto_ep *ep,
			    struct efa_proto_peer *peer,
			    const struct fi_msg *msg, uint32_t op,
			    struct efa_proto_iface *proto, uint64_t fi_flags,
			    uint32_t internal_flags);

/**
 * @brief The sender of a long CTS message txe
 */
struct efa_proto_ctsdata_send_progress *
efa_test_longcts_sender(struct efa_proto_ope *txe);

/**
 * @brief The runt sender of a runt read message txe
 */
struct efa_proto_runt_send_progress *
efa_test_runt_sender(struct efa_proto_ope *txe);

/**
 * @brief The acked bytes of a medium message txe
 */
uint64_t *efa_test_medium_bytes_acked(struct efa_proto_ope *txe);

/**
 * @brief Fabricate a unique peer address from the ep's own address, perturbed
 * so it differs from the ep's real GID (and from prior fabricated addrs).
 */
void efa_test_fabricate_addr(struct fid_ep *ep, struct efa_ep_addr *addr);

/**
 * @brief Whether the real selected EFA device advertises both RDMA read and write.
 */
int efa_test_device_supports_rma(void);

/**
 * @brief Whether efa-direct advertises FI_WR on the real selected EFA device,
 * i.e. the device uses the direct data path.
 */
int efa_test_device_supports_fi_wr(void);

/**
 * @brief Whether the real selected EFA device advertises RDMA read.
 */
int efa_test_device_supports_rdma_read(void);

/**
 * @brief Set efa_env.track_mr and return its previous value.
 */
int efa_test_set_track_mr(int value);

/**
 * @brief Set efa_env.enable_comp_action and return its previous value.
 */
int efa_test_set_enable_comp_action(int value);

/**
 * @brief Read the domain's zero-byte bounce buffer address and lkey for the
 * endpoint behind @p ep.
 */
void efa_test_get_zero_byte_bounce_buf(struct fid_ep *ep, uint64_t *addr,
				       uint32_t *lkey);

/**
 * @brief Insert a peer with a fabricated GID via fi_av_insert.
 */
int efa_test_av_insert_fake_gid(struct fid_ep *ep, struct fid_av *av,
				fi_addr_t *addr);

/**
 * @brief Insert the ep's own (self) GID as a peer via fi_av_insert.
 */
int efa_test_av_insert_self(struct fid_ep *ep, struct fid_av *av,
			    fi_addr_t *addr);

/**
 * @brief Insert a fabricated-GID peer via efa_proto_av_insert_one_implicit.
 */
fi_addr_t efa_test_av_insert_new_ah(struct fid_ep *ep, struct fid_av *av);

struct efa_ibv_cq;
struct efa_context;

/**
 * @brief Allocate an efa_context
 */
struct efa_context *efa_test_alloc_context(uint64_t completion_flags,
					   fi_addr_t addr);

/**
 * @brief Get the efa_ibv_cq embedded in a fid_cq (opaque from C++).
 */
struct efa_ibv_cq *efa_test_get_ibv_cq(struct fid_cq *cq_fid);

/**
 * @brief Get a CQ's internal err_buf
 */
char *efa_test_get_cq_err_buf(struct fid_cq *cq_fid);

/**
 * @brief Capacity of the CQ's internal err_buf (EFA_ERROR_MSG_BUFFER_LENGTH),
 * the upper bound on err_data_size the fallback error path can report.
 */
extern const size_t efa_test_cq_err_buf_len;

/**
 * @brief Get the QP number of the endpoint's underlying EFA QP. Works for the
 * bare efa_base_ep endpoint used by the efa-direct fabric.
 */
uint32_t efa_test_get_qp_num(struct fid_ep *ep);

/**
 * @brief Set status and wr_id on the ibv_cq_ex inside efa_ibv_cq, to simulate a
 * polled completion.
 */
void efa_test_set_ibv_cq_ex(struct efa_ibv_cq *ibv_cq, int status,
			    uint64_t wr_id);

int efa_cq_poll_ibv_cq(ssize_t cqe_to_process, struct efa_ibv_cq *ibv_cq);

ssize_t efa_test_cq_read_staged_data_entry(struct fid_cq *cq_fid,
					   struct fi_cq_data_entry *entry);

struct ibv_ah;

/**
 * @brief Resolve an implicit-AV fi_addr to the underlying ibv_ah.
 */
struct ibv_ah *efa_test_implicit_addr_to_ibv_ah(struct fid_av *av,
						fi_addr_t fi_addr);

size_t efa_test_ope_list_count(struct fid_ep *ep);

/**
 * @brief Get/set an RDM domain's shm_domain.
 */
struct fid_domain *efa_test_get_shm_domain(struct fid_domain *domain);
void efa_test_set_shm_domain(struct fid_domain *domain,
			     struct fid_domain *shm_domain);

/**
 * @brief Get util_domain's refcount.
 */
int efa_test_get_util_domain_ref(struct fid_domain *domain);

/**
 * @brief Try to acquire domain->util_domain.lock, releasing it again on
 * success. Should be run on an observer thread to check whether the lock is
 * currently held.
 * @return 0 if the lock was free, else EBUSY.
 */
int efa_test_util_domain_trylock(struct fid_domain *domain);

/**
 * @brief Unlock domain->util_domain.lock from the current thread.
 */
void efa_test_util_domain_unlock(struct fid_domain *domain);

/**
 * @brief Initialize the provider so the device queries below are valid, by
 * running a fi_getinfo. Returns 0 on success, a negative fi errno otherwise.
 */
int efa_test_device_probe(void);

/**
 * @brief The selected EFA device's maximum send/recv queue depths, i.e. the
 * ceiling an endpoint's effective tx/rx size is capped by.
 */
size_t efa_test_device_max_tx_size(void);
size_t efa_test_device_max_rx_size(void);

/**
 * @brief The minimum rx size of an efa-protocol endpoint, see
 * efa_proto_ep_get_min_rx_size().
 */
size_t efa_test_proto_ep_min_rx_size(void);

/**
 * @brief Whether the selected EFA device supports wide WQEs, i.e. an inject
 * size above its inline_buf_size.
 */
int efa_test_device_supports_wide_wqe(void);

/**
 * @brief The selected EFA device's inline_buf_size, above which an inject size
 * makes every send queue entry wide.
 */
size_t efa_test_device_inline_buf_size(void);

/**
 * @brief The selected EFA device's maximum send queue depth for a wide WQE
 * configuration with the given inline size, i.e. the depth fi_getinfo reports
 * for such an endpoint. Returns a negative errno when unavailable.
 */
ssize_t efa_test_device_max_wide_wqe_sq_depth(size_t inject_size);

/**
 * @brief The selected EFA device's maximum send queue depth for a QP created
 * with completion actions and the given inline size, with or without inline
 * RDMA write. Returns a negative errno when unavailable.
 */
ssize_t efa_test_device_max_comp_action_sq_depth(size_t max_inline_data,
						 int inline_write);

/**
 * @brief The selected EFA device's maximum inline data size, queried the way
 * the provider queries it. With @p with_comp_action the limit is the one that
 * leaves room for an action block in the same send queue entry, which is the
 * smaller of the two. Returns a negative errno when unavailable.
 */
ssize_t efa_test_device_max_inline_data(int with_comp_action);

/**
 * @brief The QP capabilities the endpoint's QP is created with, i.e. what
 * efa_base_ep_construct_ibv_qp_init_attr_ex() fills in. Lets a test check that
 * the depths fi_getopt reports are the ones the QP was created with. Any out
 * parameter may be NULL.
 */
void efa_test_ep_qp_cap(struct fid_ep *ep_fid, size_t *max_send_wr,
			size_t *max_recv_wr, size_t *max_inline_data);

/**
 * @brief The inline limits the endpoint's QP was created with: how much a send
 * and an RDMA write can carry inline. The write limit is 0 unless the QP was
 * created for inline writes. Any out parameter may be NULL.
 */
void efa_test_ep_qp_inline_limits(struct fid_ep *ep_fid,
				  size_t *max_inline_send,
				  size_t *max_inline_write);

/**
 * @brief Whether the selected EFA device supports RDMA write.
 */
int efa_test_device_supports_rdma_write(void);

/**
 * @brief Value of OFI_HMEM_DATA_DEV_REG_HANDLE (the gdrcopy handle bit), which
 * lives in ofi_mr.h and is not includable from C++.
 */
uint64_t efa_test_ofi_hmem_data_dev_reg_handle(void);

/**
 * @brief Wrapper around the product efa_proto_mr_shm_flags() so the shm MR flag
 * derivation can be exercised from C++ tests.
 */
uint64_t efa_test_proto_mr_shm_flags(uint64_t mr_flags, enum fi_hmem_iface iface);

uint64_t efa_test_get_info_domain_caps(struct fid_domain *domain);
void efa_test_set_info_domain_caps(struct fid_domain *domain, uint64_t caps);
bool efa_test_set_hmem_initialized(enum fi_hmem_iface iface, bool value);
bool efa_test_set_hmem_p2p_supported(enum fi_hmem_iface iface, bool value);

/**
 * @brief Wrapper around the product efa_proto_rma_verified_copy_iov() for a
 * single peer-supplied rma_iov (struct efa_rma_iov is not includable from C++).
 */
int efa_test_proto_rma_verified_copy_iov(struct fid_ep *ep_fid, uint64_t addr,
				       size_t len, uint64_t key, uint32_t flags,
				       struct iovec *iov, void **desc);

#ifdef __cplusplus
}
#endif

#endif /* EFA_GTEST_COMMON_HELPERS_H */
