/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef EFA_GTEST_PROTO_OPE_HELPERS_H
#define EFA_GTEST_PROTO_OPE_HELPERS_H

#include "config.h"
#include <rdma/fabric.h>
#include <rdma/fi_endpoint.h>

#ifdef __cplusplus
extern "C" {
#endif

int efa_test_drive_rxe_unexp_handle_error(struct fid_ep *ep, void *op_context,
					  int err, int *prov_errno_out);

enum efa_test_queued_op_kind {
	EFA_TEST_QUEUED_OP_SEND = 0,
	EFA_TEST_QUEUED_OP_READ = 1,
	EFA_TEST_QUEUED_OP_WRITE = 2,
};

/**
 * @brief Which EFA_PROTO_OPE_QUEUED_* flag an ope is queued with, for the
 * dispatch-arm tests. BEFORE_HANDSHAKE is covered separately because it is
 * the one flag a queued op reaches through the normal send path.
 */
enum efa_test_queued_flag_kind {
	EFA_TEST_QUEUED_FLAG_RNR = 0,
	EFA_TEST_QUEUED_FLAG_CTRL = 1,
	EFA_TEST_QUEUED_FLAG_READ = 2,
};

struct efa_proto_ope;
struct efa_proto_peer;
struct efa_proto_pke;

struct efa_test_queued_op {
	struct fid_ep *ep;
	struct fid_mr *mr;
	struct efa_proto_ope *txe;
	struct efa_proto_peer *peer;
	int fi_more_was_set;
	int queued_ctrl_type;
	char buf[16];
};

/**
 * @brief Issue a send/read/write with FI_MORE to a peer with no handshake yet,
 * so the op is queued on the endpoint's ope_queued_list instead of posted.
 */
int efa_test_queue_op_with_fi_more(struct fid_ep *ep, struct fid_av *av,
				   struct fid_domain *domain, int op_kind,
				   struct efa_test_queued_op *qop);

/**
 * @brief Simulate handshake completion (device RDMA + p2p advertised), then
 * process the queued ope so it reposts to the QP.
 */
int efa_test_process_queued_ope_after_handshake(struct efa_test_queued_op *qop);

/**
 * @brief Release the posted pkt entry (by wr_id) and the txe, and close the MR.
 */
void efa_test_queued_op_cleanup(struct efa_test_queued_op *qop, uint64_t wr_id);

/**
 * @brief Observable state after a efa_proto_ope_process_queued_ope() call.
 */
struct efa_test_process_queued_result {
	int ret;
	int before_handshake_flag_set;
	int any_queued_flag_set;
	int queued_list_empty;
	int fi_more_still_set;
	size_t before_handshake_cnt;
};

/**
 * @brief Drive efa_proto_ope_process_queued_ope() on a queued ope whose peer has
 * not handshaked, so the derived BEFORE_HANDSHAKE dispatch returns -FI_EAGAIN
 * without a device round trip.
 *
 * @return 0 if the setup preconditions held and @p res was filled, negative
 * otherwise.
 */
int efa_test_process_queued_ope_derives_before_handshake_flag(
	struct efa_test_queued_op *qop,
	struct efa_test_process_queued_result *res);

/**
 * @brief Simulate handshake completion and process the queued ope, reporting
 * the post-call bookkeeping state.
 *
 * @return 0 if @p res was filled, negative otherwise.
 */
int efa_test_process_queued_ope_after_handshake_result(
	struct efa_test_queued_op *qop,
	struct efa_test_process_queued_result *res);

/**
 * @brief Queue a txe on the endpoint's ope_queued_list carrying exactly one of
 * the RNR / CTRL / READ flags, so the dispatch arm the derivation selects can
 * be observed. The RNR case goes through efa_proto_ep_queue_rnr_pkt() so the
 * ope's queued_pkts list is populated as production would leave it.
 *
 * @return 0 on success, negative otherwise.
 */
int efa_test_queue_ope_with_flag(struct fid_ep *ep, struct fid_av *av,
				 int flag_kind, struct efa_test_queued_op *qop);

/**
 * @brief Drive efa_proto_ope_process_queued_ope() on an ope queued by
 * efa_test_queue_ope_with_flag() and report the post-call bookkeeping state.
 *
 * @return 0 if @p res was filled, negative otherwise.
 */
int efa_test_process_queued_flag_op(struct efa_test_queued_op *qop,
				    struct efa_test_process_queued_result *res);

/**
 * @brief Make the ope's source MR look closed since dispatch, so the repost
 * path's gen check fails and the queued op is canceled as a peer/MR abort
 * instead of being reposted.
 */
void efa_test_simulate_source_mr_canceled(struct efa_test_queued_op *qop);

/**
 * @brief The prov_errno an MR-abort cancellation must report, which differs
 * from the packet-post failure code the other error paths use.
 */
int efa_test_peer_abort_prov_errno(void);

/**
 * @brief Base header type of the packet a posted wr_id names. Must be called
 * from inside the efa_qp_post_send action, before the poster releases the
 * packet entry.
 */
int efa_test_wire_pkt_type_from_wr_id(uintptr_t wr_id);

/**
 * @brief State of a matched recv that is peer-aborting, so a test can retire
 * its local-read payload copy after the abort has been decided.
 */
struct efa_test_local_read_abort {
	struct fid_ep *ep;
	struct efa_proto_ope *rxe;
	struct efa_proto_ope *read_txe;
	struct efa_proto_pke *data_pkt_entry;
	char buf[16];
};

/** @brief Count the rxes still on the endpoint's ope list. */
int efa_test_ope_list_rxe_count(struct fid_ep *ep);

#if ENABLE_DEBUG
size_t efa_test_pending_recv_count(struct fid_ep *ep);
#endif

int efa_test_fail_cts_replenishment(struct fid_ep *ep, struct fid_av *av,
				    char *buf, size_t len, void *op_context, int *prov_errno);
void efa_test_complete_cts_replenishment_wr(uintptr_t wr_id);

/**
 * @brief Peer-abort a matched recv whose local-read payload copy is still
 * outstanding, and attempt the drain once. The caller must arm
 * efa_proto_pke_read so no WR reaches the device, and keep its packet argument
 * for the retire call.
 *
 * @return 0 if @p state was filled, negative otherwise.
 */
int efa_test_abort_waits_for_local_read_copy_setup(
	struct fid_ep *ep, struct fid_av *av, void *op_context,
	struct efa_test_local_read_abort *state);

/**
 * @brief Complete the copy read through its read-context packet, which drops
 * the copy's rxe reference and re-drives the abort drain.
 */
void efa_test_abort_waits_for_local_read_copy_retire(
	struct efa_test_local_read_abort *state,
	struct efa_proto_pke *ctx_pkt_entry);

/**
 * @brief Peer-abort a matched recv that has no payload copy outstanding.
 *
 * @return 0 on success, negative otherwise.
 */
int efa_test_abort_without_local_read_copy_completes_now(
	struct fid_ep *ep, struct fid_av *av, void *op_context,
	struct efa_test_local_read_abort *state);

/**
 * @brief Observable state after efa_proto_ope_post_read() on an rxe whose
 * second iov has no descriptor.
 */
struct efa_test_post_read_missing_desc_result {
	int ret;
	int second_desc_filled;
	int outstanding_tx_ops;
	size_t bytes_read_submitted;
};

/**
 * @brief Call efa_proto_ope_post_read() on an rxe with two iovs: the first
 * registered, the second PROT_NONE memory that cannot be registered.
 *
 * @return 0 if @p res was filled, negative otherwise.
 */
int efa_test_post_read_missing_later_desc_posts_nothing(
	struct fid_ep *ep, struct fid_domain *domain,
	struct efa_test_post_read_missing_desc_result *res);

#ifdef __cplusplus
}
#endif

#endif /* EFA_GTEST_PROTO_OPE_HELPERS_H */
