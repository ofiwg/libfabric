/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef EFA_GTEST_XPU_UTILS_H
#define EFA_GTEST_XPU_UTILS_H

#include <stdbool.h>
#include <stdint.h>
#include <rdma/fabric.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>
#include <rdma/fi_eq.h>
#include <rdma/fi_xpu.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Whether this build can export queues to an XPU kernel, which is what
 * the provider advertises FI_XPU on: 0 when it was built against an rdma-core
 * without the queue geometry queries. Whether a given device will serve an
 * export is answered by the export itself, not here.
 */
int efa_test_xpu_device_support(void);

/**
 * @brief Whether an FI_XPU counter can open: a build with hardware counters
 * and FI_EFA_USE_HW_CNTR on.
 */
int efa_test_xpu_cntr_support(void);

/**
 * @brief Give the device and @p domain hardware counter limits, so a counter
 * opens on a device without counters when its creation is mocked. Restore the
 * device's own limits with efa_test_xpu_restore_hw_cntr_limits().
 */
void efa_test_xpu_fake_hw_cntr_limits(struct fid_domain *domain);
void efa_test_xpu_restore_hw_cntr_limits(void);

/** @brief Set @p domain's max_cntr_value, as fi_getinfo() would. */
void efa_test_xpu_set_max_cntr_value(struct fid_domain *domain, uint64_t value);

/**
 * @brief Set efa_env.use_data_path_direct and return its previous value. FI_XPU
 * is only offered when the direct data path is on, and efa_env is not reachable
 * from C++.
 */
int efa_test_xpu_set_use_data_path_direct(int value);

/**
 * @brief Set data_path_direct_enabled on the QP behind @p ep and return its
 * previous value, so a test can present an endpoint that is not using the
 * direct data path to fi_ep_export_xpu(). Returns -1 when there is no QP.
 */
int efa_test_xpu_set_ep_data_path_direct(struct fid_ep *ep, int value);

/**
 * @brief The QP generation of @ep's send (@rq 0) or receive queue, shifted
 * above the slot bits of a request ID as the direct data path stamps it.
 */
uint32_t efa_test_xpu_ep_shifted_gen(struct fid_ep *ep, int rq);

/* NIC queue geometry fed to the efadv_query_qp_wqs seam. */
struct efa_test_xpu_wq_geometry {
	uint32_t num_entries;
	uint32_t entry_size;
	uint32_t max_batch;
	void *buffer;
	void *doorbell;
	/* Report EFADV_WQ_CAPS_64_BIT_REQ_ID, which an XPU export requires. */
	int req_id_64_bit;
};

/**
 * @brief Fill a struct efadv_wq_attr pair from the given geometry.
 * Keeps the struct layout, which only newer rdma-core releases declare, out of
 * the C++ test.
 *
 * @return 0, or -FI_EOPNOTSUPP if this build has no efadv_query_qp_wqs.
 */
int efa_test_xpu_fill_wq_attrs(void *sq_attr, void *rq_attr,
			       const struct efa_test_xpu_wq_geometry *sq,
			       const struct efa_test_xpu_wq_geometry *rq);

/**
 * @brief How many XPU endpoint queues a read of this CQ publishes a done
 * cursor for.
 */
int efa_test_xpu_cq_publishers(struct fid_cq *cq);

/**
 * @brief The context table a host poll of the endpoint's QP reads for its send
 * queue (@rq false) or receive queue (@rq true), or NULL.
 */
const void *efa_test_xpu_qp_ctx(struct fid_ep *ep, bool rq);

/**
 * @brief Count one consumed completion of ring slot @slot against an exported
 * endpoint's send queue (@rq false) or receive queue (@rq true), as a host CQ
 * read does.
 */
void efa_test_xpu_ep_update_wq_credit(struct fid_ep *ep, bool rq,
				      uint32_t slot);
void efa_test_xpu_cq_flush_done(struct fid_cq *cq);

/**
 * @brief Give a mocked CQ poll a current CQE carrying @req_id, which the
 * done cursor accounting reads.
 */
void efa_test_xpu_set_cur_cqe(struct fid_cq *cq, uint16_t req_id);

/**
 * @brief Give a counter the XPU state an FI_XPU open would, with value_dev and
 * err_dev as its values. The state takes ownership of both buffers.
 */
int efa_test_xpu_install_cntr_state(struct fid_cntr *cntr,
				    struct fid_xpu_ctx *ctx, void *value_dev,
				    void *err_dev);

#ifdef __cplusplus
}
#endif

#endif /* EFA_GTEST_XPU_UTILS_H */
