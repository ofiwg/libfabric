/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include "efa_proto_proto_medium.h"
#include "efa.h"
#include "efa_proto_ope.h"
#include "efa_proto_pke_req.h"
#include "efa_proto_pke_rtm.h"
#include "efa_proto_pke_utils.h"
#include "efa_proto_pkt_type.h"

#define EFA_PROTO_MEDIUM_TXE struct efa_proto_txe_medium_msg
#define EFA_PROTO_MEDIUM_RXE struct efa_proto_rxe_msg

static inline EFA_PROTO_MEDIUM_TXE *
efa_proto_medium_txe(struct efa_proto_ope *txe)
{
	assert(txe->type == EFA_PROTO_TXE);
	assert(txe->proto == &efa_proto_protocol_medium);
	return (EFA_PROTO_MEDIUM_TXE *) txe;
}

static inline EFA_PROTO_MEDIUM_RXE *
efa_proto_medium_rxe(struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	assert(rxe->proto == &efa_proto_protocol_medium);
	return (EFA_PROTO_MEDIUM_RXE *) rxe;
}

/*
 * List of packet types used by this protocol
 *
 * For send/recv operations
 * EFA_PROTO_MEDIUM_MSGRTM_PKT
 * EFA_PROTO_MEDIUM_TAGRTM_PKT
 * EFA_PROTO_DC_MEDIUM_MSGRTM_PKT
 * EFA_PROTO_DC_MEDIUM_TAGRTM_PKT
 *
 * For FI_DELIVERY_COMPLETE - shared with other protocols
 * EFA_PROTO_RECEIPT_PKT
 */

/*
 * Description of the protocol
 * https://github.com/ofiwg/libfabric/blob/main/prov/efa/docs/efa_proto_protocol_v4.md#medium-message-featuresubprotocol
 */

static ssize_t
efa_proto_proto_medium_handle_matched_rtm(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *rxe = pkt_entry->ope;

	efa_proto_pke_prepare_matched_rtm(pkt_entry);
	if (rxe->internal_flags & EFA_PROTO_TXE_DELIVERY_COMPLETE_REQUESTED)
		rxe->peer_ope_id =
			efa_proto_pke_get_dc_medium_rtm_base_hdr(pkt_entry)->send_id;

	return efa_proto_pke_proc_matched_mulreq_rtm(
		pkt_entry, &efa_proto_medium_rxe(rxe)->receiver);
}

/**
 * @brief Check if the medium protocol can handle this send operation.
 *
 * The medium protocol carries the whole message in REQ packets, so it is only
 * worth using up to the interface's medium threshold (64KB for system memory,
 * and 0 - i.e. never - for every HMEM interface, which use the read based
 * protocols instead).
 */
static bool efa_proto_proto_medium_can_use_for_send(struct efa_proto_protocol *proto,
						  struct efa_proto_ope *txe,
						  int req_pkt_type,
						  uint16_t header_flags,
						  int iface, bool use_p2p)
{
	if (!efa_proto_proto_msg_size_in_bounds(proto, iface, txe->total_len))
		return false;

	/* A zero sized message should use eager protocol */
	return txe->total_len > 0;
}

static bool efa_proto_proto_medium_set_bounds(struct efa_proto_protocol *proto, enum fi_hmem_iface target_iface, enum fi_hmem_iface bounds_profile_iface){
	if (bounds_profile_iface == FI_HMEM_SYSTEM) {
		proto->max_size[target_iface] = EFA_DEFAULT_INTER_MAX_MEDIUM_MESSAGE_SIZE;
		return true;
	} else {
		proto->max_size[target_iface] = 0;
		return false;
	}
}

/**
 * @brief Fill the txe of a medium message
 */
static void efa_proto_proto_medium_fill_txe(struct efa_proto_ope *txe,
					    struct efa_proto_ep *ep,
					    struct efa_proto_peer *peer,
					    const struct fi_msg *msg,
					    uint32_t op, uint64_t fi_flags,
					    uint32_t internal_flags)
{
	efa_proto_txe_construct_common(txe, ep, peer, msg, op, fi_flags,
				     internal_flags);
	efa_proto_medium_txe(txe)->bytes_acked = 0;
}

EFA_PROTO_PROTOCOL_DEF(medium,
	.fill_txe = &efa_proto_proto_medium_fill_txe,
	.wants_mr = true,
	.max_param_name = "inter_max_medium_message_size",
	.set_bounds = &efa_proto_proto_medium_set_bounds,
	.release_txe_on_error = true,
	.receiver_type = EFA_PROTO_RXE,
	.can_use_protocol = &efa_proto_proto_medium_can_use_for_send,
	.construct_tx_pkes = &efa_proto_proto_medium_construct_tx_pkes,
	.req_pkt_type = EFA_PROTO_MEDIUM_MSGRTM_PKT,
	.req_pkt_type_dc = EFA_PROTO_DC_MEDIUM_MSGRTM_PKT,
	.req_pkt_type_tagged = EFA_PROTO_MEDIUM_TAGRTM_PKT,
	.req_pkt_type_tagged_dc = EFA_PROTO_DC_MEDIUM_TAGRTM_PKT,
	.handle_tx_pkes_posted = &efa_proto_proto_handle_tx_pkes_posted_no_op,
	.handle_unexp_pke_match = &efa_proto_proto_medium_handle_matched_rtm,
);

/* TX path callbacks - one callback per protocol, which reads the txe to tell
 * the transmit complete and delivery complete variants apart
 */
/**
 * @brief Handle send completion for a medium RTM packet.
 *
 * Generate an application completion only when we receive send completions
 * for all of the medium pkes. Also handle the MR abort and delivery complete
 * cases.
 *
 */
ssize_t efa_proto_proto_medium_handle_rtm_send_completion(
	struct efa_proto_pke *pkt_entry)
{
	EFA_PROTO_MEDIUM_TXE *medium_txe;
	struct efa_proto_ope *txe;
	bool delivery_complete_requested;

	txe = pkt_entry->ope;
	assert(txe);
	medium_txe = efa_proto_medium_txe(txe);

	delivery_complete_requested =
		txe->internal_flags & EFA_PROTO_TXE_DELIVERY_COMPLETE_REQUESTED;

	medium_txe->bytes_acked += pkt_entry->payload_size;

	if (txe->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING)
		efa_proto_txe_progress_peer_abort_if_drained(txe);
	else if (delivery_complete_requested) {
		if (efa_proto_txe_with_remote_ack_ready_for_release(txe))
			efa_proto_txe_release(txe);
	} else if (txe->total_len == medium_txe->bytes_acked) {
		efa_proto_ope_handle_send_completed(txe);
	}

	efa_proto_pke_release_tx(pkt_entry);
	return 0;
}

/**
 * @brief Decide how many REQ packets carry the message and how much each
 *        carries.
 *
 * @param[out] pkt_entry_cnt		number of packets to send
 * @param[out] pkt_entry_data_size_vec	data size of each of those packets
 * @return 0 on success, -FI_EAGAIN when that many packets cannot be supplied
 *	   right now
 */
ssize_t efa_proto_proto_medium_plan_tx_pkes(struct efa_proto_ep *ep,
					 struct efa_proto_ope *txe,
					 int req_pkt_type,
					 size_t *pkt_entry_cnt,
					 size_t *pkt_entry_data_size_vec)
{
	size_t max_data_size;

	assert(efa_proto_pkt_type_is_medium(req_pkt_type));
	assert(txe->total_len);
	assert(ep->efa_max_outstanding_tx_ops >=
	       ep->efa_outstanding_tx_ops + ep->efa_rnr_queued_pkt_cnt);

	max_data_size = efa_proto_proto_max_req_data_capacity(
		ep, efa_proto_pkt_type_get_req_hdr_size(
			    req_pkt_type,
			    efa_proto_proto_req_header_flags(txe->peer, txe->fi_flags),
			    0 /* rma_iov_count */));

	return efa_proto_proto_split_req_data(ep, txe, txe->total_len,
					    max_data_size, pkt_entry_cnt,
					    pkt_entry_data_size_vec);
}

/**
 * @brief Construct TX packet entries for the medium protocol.
 *
 * On success, ep->send_pkt_entry_vec holds the packet entries and
 * ep->send_pkt_entry_vec_size is the number of packets.
 *
 * @return 0 on success, negative errno on failure
 */
int efa_proto_proto_medium_construct_tx_pkes(struct efa_proto_ep *ep,
					   struct efa_proto_ope *txe,
					   uint64_t *pke_send_flags)
{
	int ret, req_pkt_type;
	size_t i, pkt_entry_cnt = 0, pkt_entry_cnt_allocated = 0;
	size_t segment_offset;
	size_t *pkt_entry_data_size_vec = ep->send_pkt_entry_vec_data_sizes;
	bool delivery_complete_requested;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_medium_rtm_base_hdr *medium_rtm_hdr;
	struct efa_proto_dc_medium_rtm_base_hdr *dc_medium_rtm_hdr;

	/*
	 * The medium protocol posts multiple packets, so it does not honor
	 * FI_MORE; ring the doorbell immediately.
	 */
	*pke_send_flags = 0;

	/*
	 * Inject should always use eager protocol
	 */
	assert(!(txe->fi_flags & FI_INJECT));

	delivery_complete_requested =
		efa_proto_proto_get_dc(txe, &efa_proto_protocol_medium);

	req_pkt_type = txe->req_pkt_type;

	if (delivery_complete_requested)
		txe->internal_flags |= EFA_PROTO_TXE_DELIVERY_COMPLETE_REQUESTED;

	ret = efa_proto_proto_medium_plan_tx_pkes(ep, txe, req_pkt_type,
						&pkt_entry_cnt,
						pkt_entry_data_size_vec);
	if (ret)
		return ret;

	segment_offset = 0;
	for (i = 0; i < pkt_entry_cnt; ++i) {
		assert(pkt_entry_data_size_vec[i] > 0);

		pkt_entry = efa_proto_proto_tx_pke_init_common(txe, txe->peer);
		if (OFI_UNLIKELY(!pkt_entry)) {
			ret = -FI_EAGAIN;
			goto err_release_pkes;
		}

		EFA_DBG(FI_LOG_EP_DATA,
			"medium protocol: dc_requested=%d tagged=%d "
			"req_pkt_type=%d pkt_count %ld\n",
			delivery_complete_requested,
			efa_proto_proto_get_tagged(txe), req_pkt_type, i);

		pkt_entry->handle_pke =
			&efa_proto_proto_medium_handle_rtm_send_completion;

		ep->send_pkt_entry_vec[i] = pkt_entry;
		pkt_entry_cnt_allocated++;

		if (delivery_complete_requested) {
			dc_medium_rtm_hdr =
				efa_proto_pke_get_dc_medium_rtm_base_hdr(pkt_entry);
			dc_medium_rtm_hdr->send_id = txe->ope_id;
			dc_medium_rtm_hdr->msg_length = txe->total_len;
			dc_medium_rtm_hdr->seg_offset = segment_offset;
		} else {
			medium_rtm_hdr =
				efa_proto_pke_get_medium_rtm_base_hdr(pkt_entry);
			medium_rtm_hdr->msg_length = txe->total_len;
			medium_rtm_hdr->seg_offset = segment_offset;
		}

		ret = efa_proto_pke_init_payload_from_ope(
			pkt_entry, txe, efa_proto_pke_get_req_hdr_size(pkt_entry),
			segment_offset, pkt_entry_data_size_vec[i]);
		if (ret)
			goto err_release_pkes;

		assert(pkt_entry->payload_size == pkt_entry_data_size_vec[i]);
		segment_offset += pkt_entry_data_size_vec[i];
	}

	/* Make sure all of the data is copied */
	assert(segment_offset == txe->total_len);

	ep->send_pkt_entry_vec_size = pkt_entry_cnt;
	EFA_INFO(FI_LOG_EP_DATA,
		"medium protocol: posting %zu pkes, total_len %lu, msg_id %" PRIu32
		"\n",
		pkt_entry_cnt, txe->total_len, txe->msg_id);

	return FI_SUCCESS;

err_release_pkes:
	for (i = 0; i < pkt_entry_cnt_allocated; ++i)
		efa_proto_pke_release_tx(ep->send_pkt_entry_vec[i]);
	return ret;
}
