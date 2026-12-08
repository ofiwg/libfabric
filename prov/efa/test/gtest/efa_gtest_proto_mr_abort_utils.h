/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef EFA_GTEST_PROTO_MR_ABORT_UTILS_H
#define EFA_GTEST_PROTO_MR_ABORT_UTILS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <rdma/fabric.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum efa_test_mr_abort_pkt {
	EFA_TEST_MR_ABORT_PKT_MEDIUM_TAGRTM = 0,
	EFA_TEST_MR_ABORT_PKT_LONGCTS_TAGRTM,
	EFA_TEST_MR_ABORT_PKT_PEER_ERROR,
	EFA_TEST_MR_ABORT_PKT_HANDSHAKE,
	EFA_TEST_MR_ABORT_PKT_LONGREAD_TAGRTM,
};

enum efa_test_mr_abort_err {
	EFA_TEST_MR_ABORT_ERR_RNR = 0,
	EFA_TEST_MR_ABORT_ERR_INVALID_LKEY,
};

struct efa_test_mr_abort_state {
	bool alive;
	bool state_err;
	bool peer_abort_pending;
	bool peer_error_emitted;
	bool queued_rnr;
	bool on_ope_queued_list;
	size_t queued_pkts;
	size_t txe_outstanding;
	size_t ep_outstanding;
	size_t ep_rnr_queued_pkt_cnt;
	bool peer_handshake_sent;
	bool peer_handshake_queued;
	size_t handshake_queued_peers;
	bool read_msg_counted;
	int64_t read_msg_in_flight;
	bool peer_error_prov_errno_is_pkt_post;
};

int efa_test_mr_abort_setup(struct fid_ep *ep, struct fid_av *av, int req_pkt,
			    bool handshake_received, void *op_context);

void efa_test_mr_abort_set_peer_flags(bool req_sent, bool handshake_sent,
				      bool handshake_queued);

void efa_test_mr_abort_set_peer_error_emitted(void);

void efa_test_mr_abort_set_aborting_with_wr_in_flight(void);

int efa_test_mr_abort_complete_ctsdata(void);

void efa_test_mr_abort_count_read_msg(void);

void efa_test_mr_abort_set_read_msg_in_flight(int64_t count);

void *efa_test_mr_abort_forge_tx_pke(int pkt);

void efa_test_mr_abort_handle_tx_error(void *pke, int err);

int efa_test_mr_abort_process_queued(void);

void efa_test_mr_abort_txe_handle_error(void);

void efa_test_mr_abort_snapshot(struct efa_test_mr_abort_state *out);

void efa_test_mr_abort_complete_send(uintptr_t wr_id);

int efa_test_mr_abort_wire_type(int pkt);

void efa_test_mr_abort_cleanup(void);

/**
 * @brief Give the txe a second iov whose buffer the provider registers
 * through the MR cache, as a send without a descriptor does. The first iov
 * keeps the stale source MR that starts the abort.
 *
 * @return 0, -FI_ENOSYS if the domain has no MR cache, or -FI_ENOMR if the
 * provider did not register the buffer
 */
int efa_test_mr_abort_add_provider_mr_iov(void *buf, size_t len);

/** @brief MR cache entries that no operation holds */
size_t efa_test_mr_abort_cache_lru_len(void);

#ifdef __cplusplus
}
#endif

#endif /* EFA_GTEST_PROTO_MR_ABORT_UTILS_H */
