/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include "efa_proto_proto_zero_copy.h"
#include "efa.h"
#include "efa_proto_pke_utils.h"

#define EFA_PROTO_ZERO_COPY_TXE struct efa_proto_txe_msg

/*
 * This protocol exists for backwards compatibility with older peers that have
 * zero-copy receive enabled. Such a peer posts application buffers directly on
 * a dedicated user_recv_qp and rejects data packets sent to its control QP, so
 * the user data must be sent with no protocol header at all.
 *
 * The protocol is deliberately not registered in efa_proto_protocols[] so that
 * it is not checked for all other message operations.
 */

/**
 * @brief Fill the txe of a zero copy message
 */
static void efa_proto_proto_zero_copy_fill_txe(struct efa_proto_ope *txe,
					       struct efa_proto_ep *ep,
					       struct efa_proto_peer *peer,
					       const struct fi_msg *msg,
					       uint32_t op, uint64_t fi_flags,
					       uint32_t internal_flags)
{
	efa_proto_txe_construct_common(txe, ep, peer, msg, op, fi_flags,
				     internal_flags);
}

EFA_PROTO_PROTOCOL_DEF(zero_copy,
	.fill_txe = &efa_proto_proto_zero_copy_fill_txe,
	.wants_mr = false,
	.release_txe_on_error = true,
	.construct_tx_pkes = &efa_proto_proto_zero_copy_construct_tx_pkes,
	.handle_tx_pkes_posted = &efa_proto_proto_handle_tx_pkes_posted_no_op,
);

void efa_proto_proto_zero_copy_reselect_queued_before_handshake(
	struct efa_proto_ope *txe)
{
	assert(txe->peer->flags & EFA_PROTO_PEER_HANDSHAKE_RECEIVED);

	if (efa_proto_peer_expects_zero_hdr_data_transfer(txe->peer))
		txe->proto = &efa_proto_protocol_zero_copy;
}

/* TX path callbacks */

/**
 * @brief Handle the send completion of a zero-copy packet.
 */
ssize_t efa_proto_proto_zero_copy_handle_send_completion(
	struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *txe;

	txe = pkt_entry->ope;
	assert(txe);
	assert(txe->total_len == pkt_entry->payload_size);
	assert(!(txe->internal_flags &
		 EFA_PROTO_TXE_DELIVERY_COMPLETE_REQUESTED));

	efa_proto_ope_handle_send_completed(txe);

	efa_proto_pke_release_tx(pkt_entry);
	return 0;
}

/**
 * @brief Construct TX packet entries for the zero-copy protocol.
 *
 * @return 0 on success, negative errno on failure
 */
int efa_proto_proto_zero_copy_construct_tx_pkes(struct efa_proto_ep *ep,
					      struct efa_proto_ope *txe,
					      uint64_t *pke_send_flags)
{
	int ret;
	struct efa_proto_pke *pkt_entry;

	/*
	 * The zero-copy path does not honor FI_MORE; ring the doorbell
	 * immediately.
	 */
	*pke_send_flags = 0;

	// Verify that the send queue is not full
	assert(ep->efa_max_outstanding_tx_ops - ep->efa_outstanding_tx_ops -
		       ep->efa_rnr_queued_pkt_cnt >
	       0);

	assert(txe->peer->flags & EFA_PROTO_PEER_HANDSHAKE_RECEIVED);
	assert(txe->total_len <= ep->mtu_size);
	assert(txe->op == ofi_op_msg);

	txe->req_pkt_type = EFA_PROTO_EAGER_MSGRTM_PKT;

	pkt_entry = efa_proto_pke_alloc(ep, ep->efa_tx_pkt_pool,
				      EFA_PROTO_PKE_FROM_EFA_TX_POOL);
	if (OFI_UNLIKELY(!pkt_entry))
		return -FI_EAGAIN;

	efa_proto_pke_set_ope(pkt_entry, txe);
	pkt_entry->peer = txe->peer;
	pkt_entry->handle_pke = &efa_proto_proto_zero_copy_handle_send_completion;
	pkt_entry->flags |= EFA_PROTO_PKE_SEND_TO_USER_RECV_QP |
			    EFA_PROTO_PKE_HAS_NO_BASE_HDR;

	ret = efa_proto_pke_init_payload_from_ope(pkt_entry, txe, 0, 0,
						txe->total_len);
	if (ret) {
		EFA_WARN(FI_LOG_EP_DATA,
			 "zero-copy: payload init failed, total_len %" PRIu64 ", msg_id %u: %s\n",
			 txe->total_len, txe->msg_id, fi_strerror(-ret));
		efa_proto_pke_release_tx(pkt_entry);
		return ret;
	}

	// Verify that all of the data has been copied to the pke buffer
	assert(txe->total_len == pkt_entry->payload_size);

	ep->send_pkt_entry_vec[0] = pkt_entry;
	ep->send_pkt_entry_vec_size = 1;
	EFA_INFO(FI_LOG_EP_DATA,
		 "zero-copy protocol: posting 1 pke, size %lu, msg_id %" PRIu32
		 "\n",
		 txe->total_len, txe->msg_id);

	return FI_SUCCESS;
}
