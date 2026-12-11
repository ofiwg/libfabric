/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include "efa_proto_proto_eager.h"
#include "efa.h"
#include "efa_proto_pke_req.h"
#include "efa_proto_pke_rtm.h"
#include "efa_proto_pke_utils.h"
#include "efa_proto_pkt_type.h"

#define EFA_PROTO_EAGER_TXE struct efa_proto_txe_msg

/*
 * List of packet types used by this protocol
 *
 * For send/recv operations
 * EFA_PROTO_EAGER_MSGRTM_PKT
 * EFA_PROTO_EAGER_TAGRTM_PKT
 * EFA_PROTO_DC_EAGER_MSGRTM_PKT
 * EFA_PROTO_DC_EAGER_TAGRTM_PKT
 *
 * For FI_DELIVERY_COMPLETE - shared with other protocols
 * EFA_PROTO_RECEIPT_PKT
 */

/*
 * Description of the protocol
 * https://github.com/ofiwg/libfabric/blob/main/prov/efa/docs/efa_proto_protocol_v4.md#eager-message-featuresubprotocol
 */

static ssize_t
efa_proto_proto_eager_handle_matched_rtm(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *rxe = pkt_entry->ope;

	efa_proto_pke_prepare_matched_rtm(pkt_entry);
	if (rxe->internal_flags & EFA_PROTO_TXE_DELIVERY_COMPLETE_REQUESTED)
		rxe->peer_ope_id =
			efa_proto_pke_get_dc_eager_rtm_base_hdr(pkt_entry)->send_id;

	return efa_proto_pke_proc_matched_eager_rtm(pkt_entry);
}

ssize_t efa_proto_pke_proc_matched_eager_rtm(struct efa_proto_pke *pkt_entry)
{
	return efa_proto_pke_copy_payload_to_ope(pkt_entry, pkt_entry->ope);
}

/**
 * @brief Check if the eager protocol can handle this send operation.
 *
 * Returns true if the message fits in a single MTU-sized packet after
 * accounting for the request header size.
 */
static bool efa_proto_proto_eager_can_use_for_send(struct efa_proto_protocol *proto,
						 struct efa_proto_ope *txe,
						 int req_pkt_type,
						 uint16_t header_flags,
						 int iface, bool use_p2p)
{
	size_t max_data_offset, max_rtm_data_capacity;

	/* A valid injected send fits eager, so the bounds must not reject it. */
	if (!(txe->fi_flags & FI_INJECT) && !efa_proto_proto_msg_size_in_bounds(proto, iface, txe->total_len))
		return false;

	/* TODO: For emulated read and atomics, need to consider RMA
	 * IOVs in the header
	 * https://github.com/ofiwg/libfabric/blob/cff899c9ef6dd823a1e3b35d3205622013c6eb6c/prov/efa/src/proto/efa_proto_pkt_type.c#L101-L103
	 */
	max_data_offset = efa_proto_pkt_type_get_req_hdr_size(req_pkt_type,
							    header_flags, 0);
	max_rtm_data_capacity = txe->ep->mtu_size - max_data_offset;

	return txe->total_len <= max_rtm_data_capacity;
}

/**
 * @brief Fill the txe of an eager message
 */
static void efa_proto_proto_eager_fill_txe(struct efa_proto_ope *txe,
					   struct efa_proto_ep *ep,
					   struct efa_proto_peer *peer,
					   const struct fi_msg *msg,
					   uint32_t op, uint64_t fi_flags,
					   uint32_t internal_flags)
{
	efa_proto_txe_construct_common(txe, ep, peer, msg, op, fi_flags,
				     internal_flags);
}

EFA_PROTO_PROTOCOL_DEF(eager,
	.fill_txe = &efa_proto_proto_eager_fill_txe,
	.wants_mr = false,
	.max_param_name = "inter_max_eager_message_size",
	.release_txe_on_error = true,
	.receiver_type = EFA_PROTO_RXE,
	.can_use_protocol = &efa_proto_proto_eager_can_use_for_send,
	.construct_tx_pkes = &efa_proto_proto_eager_construct_tx_pkes,
	.req_pkt_type = EFA_PROTO_EAGER_MSGRTM_PKT,
	.req_pkt_type_dc = EFA_PROTO_DC_EAGER_MSGRTM_PKT,
	.req_pkt_type_tagged = EFA_PROTO_EAGER_TAGRTM_PKT,
	.req_pkt_type_tagged_dc = EFA_PROTO_DC_EAGER_TAGRTM_PKT,
	.handle_tx_pkes_posted = &efa_proto_proto_handle_tx_pkes_posted_no_op,
	.handle_unexp_pke_match = &efa_proto_proto_eager_handle_matched_rtm,
);

/* TX path callbacks - one callback for each packet type that this protocol uses
 */

/**
 * @brief Handle the send completion of an eager RTM packet.
 *
 * A transmit complete send is done once the device reports the send, so it
 * reports the completion and releases the TXE here. A delivery complete send
 * must also wait for the peer's RECEIPT, so it only releases the TXE here if
 * that RECEIPT already arrived; otherwise
 * efa_proto_proto_handle_receipt_recv() reports the completion and releases it.
 */
ssize_t efa_proto_proto_eager_handle_rtm_send_completion(
	struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *txe;

	txe = pkt_entry->ope;
	assert(txe);
	assert(txe->total_len == pkt_entry->payload_size);

	if (txe->internal_flags & EFA_PROTO_TXE_DELIVERY_COMPLETE_REQUESTED) {
		if (efa_proto_txe_with_remote_ack_ready_for_release(txe))
			efa_proto_txe_release(txe);
	} else {
		efa_proto_ope_handle_send_completed(txe);
	}

	efa_proto_pke_release_tx(pkt_entry);
	return 0;
}

/**
 * @brief Construct TX packet entries for the eager protocol.
 *
 * Allocates a single TX packet entry, initializes the RTM header with
 * the message payload, and sets the per-packet send completion callback.
 * Supports both regular and delivery-complete (DC) eager packets.
 *
 * On success, ep->send_pkt_entry_vec[0] contains the packet entry and
 * ep->send_pkt_entry_vec_size is set to 1.
 *
 * @return 0 on success, negative errno on failure
 */
int efa_proto_proto_eager_construct_tx_pkes(struct efa_proto_ep *ep,
					  struct efa_proto_ope *txe,
					  uint64_t *pke_send_flags)
{
	int ret, pkt_entry_cnt;
	bool delivery_complete_requested;
	struct efa_proto_pke *pkt_entry = NULL;
	struct efa_proto_dc_eager_rtm_base_hdr *dc_base_hdr;

	// Eager protocol sends 1 packet by definition
	pkt_entry_cnt = 1;

	/*
	 * Eager is a single packet, so it honors the caller's FI_MORE request:
	 * the doorbell can be deferred to batch with a following post.
	 */
	*pke_send_flags = (txe->fi_flags & FI_MORE) ? FI_MORE : 0;

	// Verify that the send queue is not full
	assert(ep->efa_max_outstanding_tx_ops - ep->efa_outstanding_tx_ops -
		       ep->efa_rnr_queued_pkt_cnt >
	       0);

	/*
	 * A peer that only accepts headerless packets uses the zero-copy
	 * protocol; this protocol always writes a REQ header.
	 */
	assert(!efa_proto_peer_expects_zero_hdr_data_transfer(txe->peer));

	delivery_complete_requested =
		efa_proto_proto_get_dc(txe, &efa_proto_protocol_eager);

	pkt_entry = efa_proto_proto_tx_pke_init_common(txe, txe->peer);
	if (OFI_UNLIKELY(!pkt_entry))
		return -FI_EAGAIN;

	pkt_entry->handle_pke = &efa_proto_proto_eager_handle_rtm_send_completion;

	EFA_DBG(FI_LOG_EP_DATA,
		"eager protocol: dc_requested=%d tagged=%d req_pkt_type=%d\n",
		delivery_complete_requested, efa_proto_proto_get_tagged(txe),
		txe->req_pkt_type);

	if (delivery_complete_requested) {
		txe->internal_flags |= EFA_PROTO_TXE_DELIVERY_COMPLETE_REQUESTED;
		dc_base_hdr = (struct efa_proto_dc_eager_rtm_base_hdr *)
				      pkt_entry->wiredata;
		dc_base_hdr->send_id = txe->ope_id;
	}

	ret = efa_proto_pke_init_payload_from_ope(
		pkt_entry, txe, efa_proto_pke_get_req_hdr_size(pkt_entry), 0,
		txe->total_len);
	if (ret)
		goto err;

	// Verify that all of the data has been copied to the pke buffer
	assert(txe->total_len == pkt_entry->payload_size);

	ep->send_pkt_entry_vec[0] = pkt_entry;
	ep->send_pkt_entry_vec_size = pkt_entry_cnt;
	EFA_INFO(FI_LOG_EP_DATA,
		"eager protocol: posting 1 pke, size %lu, msg_id %" PRIu32 "\n",
		txe->total_len, txe->msg_id);

	return FI_SUCCESS;

err:
	/*
	 * Release only the packet entry this function allocated. The txe was
	 * allocated by the caller, which releases it and rolls back
	 * peer->next_msg_id when this function fails.
	 */
	efa_proto_pke_release_tx(pkt_entry);
	return ret;
}
