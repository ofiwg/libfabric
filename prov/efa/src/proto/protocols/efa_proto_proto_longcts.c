/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include "efa_proto_proto_longcts.h"
#include "efa.h"
#include "efa_proto_domain.h"
#include "efa_proto_ep.h"
#include "efa_proto_ope.h"
#include "efa_proto_pke_nonreq.h"
#include "efa_proto_pke_req.h"
#include "efa_proto_pke_rtm.h"
#include "efa_proto_pke_utils.h"
#include "efa_proto_pkt_type.h"
#include "efa_proto_proto_eager.h"

#define EFA_PROTO_LONGCTS_TXE struct efa_proto_txe_longcts_msg
#define EFA_PROTO_LONGCTS_RXE struct efa_proto_rxe_msg

static inline EFA_PROTO_LONGCTS_TXE *
efa_proto_longcts_txe(struct efa_proto_ope *txe)
{
	assert(txe->type == EFA_PROTO_TXE);
	assert(txe->proto == &efa_proto_protocol_longcts);
	return (EFA_PROTO_LONGCTS_TXE *) txe;
}

static inline EFA_PROTO_LONGCTS_RXE *
efa_proto_longcts_rxe(struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	assert(rxe->proto == &efa_proto_protocol_longcts);
	return (EFA_PROTO_LONGCTS_RXE *) rxe;
}

/*
 * List of packet types used by this protocol
 *
 * For send/recv operations
 * EFA_PROTO_LONGCTS_MSGRTM_PKT
 * EFA_PROTO_LONGCTS_TAGRTM_PKT
 * EFA_PROTO_DC_LONGCTS_MSGRTM_PKT
 * EFA_PROTO_DC_LONGCTS_TAGRTM_PKT
 *
 * Sent by the receiver to open a send window
 * EFA_PROTO_CTS_PKT
 *
 * Carries the rest of the message, one window at a time
 * EFA_PROTO_CTSDATA_PKT
 *
 * For FI_DELIVERY_COMPLETE - shared with other protocols
 * EFA_PROTO_RECEIPT_PKT
 */

/*
 * Description of the protocol
 * https://github.com/ofiwg/libfabric/blob/main/prov/efa/docs/efa_proto_protocol_v4.md#long-cts-message-featuresubprotocol
 */

static ssize_t
efa_proto_proto_longcts_handle_matched_rtm(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *rxe = pkt_entry->ope;
	struct efa_proto_ope_receiver *receiver =
		&efa_proto_longcts_rxe(rxe)->receiver;
	ssize_t ret;
#if ENABLE_DEBUG
	struct efa_proto_ep *ep = pkt_entry->ep;
#endif

	efa_proto_pke_prepare_matched_rtm(pkt_entry);
	rxe->peer_ope_id =
		efa_proto_pke_get_longcts_rtm_base_hdr(pkt_entry)->send_id;
	receiver->bytes_received += pkt_entry->payload_size;
	ret = efa_proto_pke_copy_payload_to_ope(pkt_entry, rxe);
	if (ret)
		return ret;

#if ENABLE_DEBUG
	dlist_insert_tail(&rxe->pending_recv_entry, &ep->ope_recv_list);
	ep->pending_recv_counter++;
#endif
	rxe->state = EFA_PROTO_RXE_RECV;
	return efa_proto_ope_post_send_or_queue(rxe, EFA_PROTO_CTS_PKT);
}

void efa_proto_proto_longcts_handle_cts_recv(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ep *ep = pkt_entry->ep;
	struct efa_proto_cts_hdr *cts_pkt =
		(struct efa_proto_cts_hdr *) pkt_entry->wiredata;
	struct efa_proto_ope *ope =
		efa_proto_ep_live_ope_from_id(ep, cts_pkt->send_id);

	/*
	 * Drop a CTS whose id no longer names the operation that created it.
	 */
	if (OFI_UNLIKELY(!ope)) {
		EFA_PROTO_GET_PKE_PEER_ADDR_STR(pkt_entry, peer_addr_str);
		EFA_INFO(FI_LOG_CQ,
			 "CTS names ope id %" PRIu32 ", which no longer holds "
			 "the operation that requested it. recv_id %" PRIu32
			 ", peer %s. Dropping the CTS.\n",
			 cts_pkt->send_id, cts_pkt->recv_id, peer_addr_str);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	if (ope->state == EFA_PROTO_OPE_ERR) {
		efa_proto_pke_release_rx(pkt_entry);
		if (ope->type == EFA_PROTO_TXE)
			efa_proto_txe_release_error_if_drained(ope);
		return;
	}

	efa_proto_proto_handle_continuation(pkt_entry, ope);
}

/**
 * @brief Take the window a CTS grants to the ope that sends CTSDATA, and
 * put the ope on the endpoint's long CTS send list
 *
 * @param[in]	pkt_entry	the CTS packet
 * @param[in]	ope		the ope that sends the data
 * @param[in]	sender		the sender of the ope
 */
void efa_proto_proto_ctsdata_sender_handle_cts(
	struct efa_proto_pke *pkt_entry, struct efa_proto_ope *ope,
	struct efa_proto_ope_ctsdata_sender *sender)
{
	struct efa_proto_ep *ep = pkt_entry->ep;
	struct efa_proto_cts_hdr *cts_pkt =
		(struct efa_proto_cts_hdr *) pkt_entry->wiredata;

	ope->peer_ope_id = cts_pkt->recv_id;
	sender->window = cts_pkt->recv_length;
	assert(sender->window > 0);

	efa_proto_pke_release_rx(pkt_entry);

	if (ope->state != EFA_PROTO_OPE_SEND) {
		ope->state = EFA_PROTO_OPE_SEND;
		dlist_insert_tail(&ope->entry, &ep->ope_longcts_send_list);
		efa_proto_ep_enqueue_progress_list(ep);
	}
}

void efa_proto_proto_longcts_handle_ctsdata_recv(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ctsdata_hdr *data_hdr =
		efa_proto_pke_get_ctsdata_hdr(pkt_entry);
	struct efa_proto_ope *ope =
		efa_proto_ep_live_ope_from_id(pkt_entry->ep, data_hdr->recv_id);

	if (!ope || ope->state == EFA_PROTO_OPE_ERR) {
		efa_proto_pke_release_rx(pkt_entry);
		if (ope && ope->type == EFA_PROTO_TXE)
			efa_proto_txe_release_error_if_drained(ope);
		return;
	}

	efa_proto_proto_handle_continuation(pkt_entry, ope);
}

/**
 * @brief Take a CTSDATA packet's data into the ope that receives it
 *
 * @param[in]	pkt_entry	the CTSDATA packet
 * @param[in]	ope		the ope that receives the data
 * @param[in]	receiver	the receiver of the ope
 */
void efa_proto_proto_ctsdata_receiver_handle_ctsdata(
	struct efa_proto_pke *pkt_entry, struct efa_proto_ope *ope,
	struct efa_proto_ope_receiver *receiver)
{
	struct efa_proto_ctsdata_hdr *data_hdr =
		efa_proto_pke_get_ctsdata_hdr(pkt_entry);
	size_t hdr_size = sizeof (struct efa_proto_ctsdata_hdr);

	if (data_hdr->flags & EFA_PROTO_PKT_CONNID_HDR)
		hdr_size += sizeof (struct efa_proto_ctsdata_opt_connid_hdr);

	efa_proto_pke_proc_ctsdata(pkt_entry, ope, receiver,
				 pkt_entry->wiredata + hdr_size,
				 data_hdr->seg_offset,
				 data_hdr->seg_length);
}

/**
 * @brief Handle a packet that names a long CTS message's txe: a CTS
 */
static void efa_proto_proto_longcts_handle_txe_pke(
	struct efa_proto_pke *pkt_entry, struct efa_proto_ope *txe)
{
	struct efa_proto_ope_ctsdata_sender *sender =
		&efa_proto_longcts_txe(txe)->sender;

	switch (efa_proto_pke_get_base_hdr(pkt_entry)->type) {
	case EFA_PROTO_CTS_PKT:
		efa_proto_proto_ctsdata_sender_handle_cts(pkt_entry, txe,
							  sender);
		return;
	default:
		efa_proto_proto_report_unexpected_pke(pkt_entry, txe);
	}
}

/**
 * @brief Handle a packet that names a long CTS message's rxe: CTSDATA
 */
static void efa_proto_proto_longcts_handle_rxe_pke(
	struct efa_proto_pke *pkt_entry, struct efa_proto_ope *rxe)
{
	struct efa_proto_ope_receiver *receiver =
		&efa_proto_longcts_rxe(rxe)->receiver;

	switch (efa_proto_pke_get_base_hdr(pkt_entry)->type) {
	case EFA_PROTO_CTSDATA_PKT:
		efa_proto_proto_ctsdata_receiver_handle_ctsdata(pkt_entry, rxe,
								receiver);
		return;
	default:
		efa_proto_proto_report_unexpected_pke(pkt_entry, rxe);
	}
}

/** @brief Check whether the message is within the Long CTS size bounds. */
static bool efa_proto_proto_longcts_can_use_for_send(struct efa_proto_protocol *proto,
						   struct efa_proto_ope *txe,
						   int req_pkt_type,
						   uint16_t header_flags,
						   int iface, bool use_p2p)
{
	return efa_proto_proto_msg_size_in_bounds(proto, iface, txe->total_len);
}

static bool efa_proto_proto_longcts_set_bounds(struct efa_proto_protocol *proto,
					     enum fi_hmem_iface target_iface,
					     enum fi_hmem_iface bounds_profile_iface){
	size_t max_one_packet_size;

	assert(g_efa_selected_device_list);
	assert(g_efa_selected_device_list[0].ibv_port_attr.max_msg_sz >
	       sizeof(struct efa_proto_longcts_msgrtm_hdr));

	max_one_packet_size =
		g_efa_selected_device_list[0].ibv_port_attr.max_msg_sz -
		sizeof(struct efa_proto_longcts_msgrtm_hdr);

	/*
	 * The untagged base header gives the largest possible long CTS REQ
	 * payload. When the eager maximum is lowered below that capacity,
	 * require a larger message so every selected long CTS transfer leaves
	 * data for the CTS phase.
	 */
	if (efa_proto_protocol_eager.max_size[target_iface] <
	    max_one_packet_size)
		proto->min_size[target_iface] = max_one_packet_size + 1;

	return true;
}

/**
 * @brief Handle the send completion of a long CTS message's CTSDATA packet
 */
ssize_t efa_proto_proto_longcts_handle_ctsdata_send_completion(
	struct efa_proto_pke *pkt_entry)
{
	return efa_proto_proto_ctsdata_handle_send_completion(
		pkt_entry, &efa_proto_longcts_txe(pkt_entry->ope)->sender);
}

/**
 * @brief Send the next window of a long CTS message, if the receiver granted
 * one
 */
static ssize_t efa_proto_proto_longcts_post_continuation(
	struct efa_proto_ope *txe)
{
	struct efa_proto_ope_ctsdata_sender *sender =
		&efa_proto_longcts_txe(txe)->sender;

	if (sender->window <= 0)
		return 0;

	return efa_proto_proto_post_ctsdata(
		txe, sender,
		&efa_proto_proto_longcts_handle_ctsdata_send_completion);
}

/**
 * @brief Fill the txe of a long CTS message
 */
static void efa_proto_proto_longcts_fill_txe(struct efa_proto_ope *txe,
					     struct efa_proto_ep *ep,
					     struct efa_proto_peer *peer,
					     const struct fi_msg *msg,
					     uint32_t op, uint64_t fi_flags,
					     uint32_t internal_flags)
{
	efa_proto_txe_construct_common(txe, ep, peer, msg, op, fi_flags,
				     internal_flags);
	memset(&efa_proto_longcts_txe(txe)->sender, 0,
	       sizeof(struct efa_proto_ope_ctsdata_sender));
}

EFA_PROTO_PROTOCOL_DEF(longcts,
	.fill_txe = &efa_proto_proto_longcts_fill_txe,
	.wants_mr = true,
	.set_bounds = &efa_proto_proto_longcts_set_bounds,
	.release_txe_on_error = true,
	.receiver_type = EFA_PROTO_RXE,
	.can_use_protocol = &efa_proto_proto_longcts_can_use_for_send,
	.construct_tx_pkes = &efa_proto_proto_longcts_construct_req_pke,
	.post_continuation = &efa_proto_proto_longcts_post_continuation,
	.handle_txe_pke = &efa_proto_proto_longcts_handle_txe_pke,
	.handle_rxe_pke = &efa_proto_proto_longcts_handle_rxe_pke,
	.req_pkt_type = EFA_PROTO_LONGCTS_MSGRTM_PKT,
	.req_pkt_type_dc = EFA_PROTO_DC_LONGCTS_MSGRTM_PKT,
	.req_pkt_type_tagged = EFA_PROTO_LONGCTS_TAGRTM_PKT,
	.req_pkt_type_tagged_dc = EFA_PROTO_DC_LONGCTS_TAGRTM_PKT,
	.handle_tx_pkes_posted = &efa_proto_proto_longcts_handle_req_posted,
	.handle_unexp_pke_match = &efa_proto_proto_longcts_handle_matched_rtm,
);

/* TX path callbacks */

/**
 * @brief Set the bytes a long CTS message's txe takes over from the runt
 * read txe it continues after a READ_NACK
 *
 * @param[in,out]	txe		the long CTS message's txe
 * @param[in]		bytes_sent	bytes the runt read sent
 * @param[in]		bytes_acked	bytes of those that were acked
 */
void efa_proto_proto_longcts_set_sent(struct efa_proto_ope *txe,
				      uint64_t bytes_sent,
				      uint64_t bytes_acked)
{
	struct efa_proto_ope_ctsdata_sender *sender =
		&efa_proto_longcts_txe(txe)->sender;

	sender->bytes_sent = bytes_sent;
	sender->bytes_acked = bytes_acked;
}

/**
 * @brief Record the user data carried by the REQ in bytes_sent.
 *
 * Only the REQ goes through this hook.
 */
void efa_proto_proto_longcts_handle_req_posted(
	struct efa_proto_ep *ep, struct efa_proto_ope *txe)
{
	struct efa_proto_ope_ctsdata_sender *sender =
		&efa_proto_longcts_txe(txe)->sender;

	assert(ep->send_pkt_entry_vec_size == 1);

	/* A read NACK REQ carries no data, so bytes_sent stays as it is. */
	if (txe->internal_flags & EFA_PROTO_OPE_READ_NACK)
		assert(ep->send_pkt_entry_vec[0]->payload_size == 0);
	else
		sender->bytes_sent = ep->send_pkt_entry_vec[0]->payload_size;

	assert(sender->bytes_sent < txe->total_len);

	/* Retry registering the source buffer so CTSDATA can send from it. */
	if (efa_is_cache_available(efa_proto_ep_proto_domain(ep)))
		efa_proto_ope_try_fill_desc(txe, 0, FI_SEND);
}

/**
 * @brief Account for a completed send and complete the txe once the whole
 * message is done.
 */
static void efa_proto_proto_longcts_account_send_completion(
	struct efa_proto_pke *pkt_entry, struct efa_proto_ope *txe)
{
	struct efa_proto_ope_ctsdata_sender *sender =
		&efa_proto_longcts_txe(txe)->sender;
	bool delivery_complete_requested =
		txe->internal_flags & EFA_PROTO_TXE_DELIVERY_COMPLETE_REQUESTED;

	/* Delivery complete tracks outstanding TX ops instead of bytes. */
	if (!delivery_complete_requested)
		sender->bytes_acked += pkt_entry->payload_size;

	if (txe->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING)
		efa_proto_txe_progress_peer_abort_if_drained(txe);
	else if (delivery_complete_requested) {
		if (efa_proto_txe_with_remote_ack_ready_for_release(txe))
			efa_proto_txe_release(txe);
	} else if (efa_proto_ope_send_done(txe, sender->bytes_acked)) {
		efa_proto_ope_handle_send_completed(txe);
	}
}

/**
 * @brief Handle send completion for a long CTS RTM packet.
 */
ssize_t efa_proto_proto_longcts_handle_req_send_completion(
	struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *txe;

	txe = pkt_entry->ope;
	assert(txe);

	efa_proto_proto_longcts_account_send_completion(pkt_entry, txe);

	efa_proto_pke_release_tx(pkt_entry);
	return 0;
}

/**
 * @brief Build the long CTS REQ, filled with the start of the message.
 *
 * The rest of the message goes out as CTSDATA packets after the receiver's CTS.
 * A read NACK REQ carries no data.
 */
int efa_proto_proto_longcts_construct_req_pke(struct efa_proto_ep *ep,
					    struct efa_proto_ope *txe,
					    uint64_t *pke_send_flags)
{
	int ret, iface;
	size_t hdr_size, rtm_payload_size, memory_alignment;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_longcts_rtm_base_hdr *rtm_hdr;

	/* The receiver answers the REQ with a CTS, so ring the doorbell now. */
	*pke_send_flags = 0;

	/* This protocol does not support injected sends. */
	assert(!(txe->fi_flags & FI_INJECT));

	if (efa_proto_proto_get_dc(txe, &efa_proto_protocol_longcts))
		txe->internal_flags |= EFA_PROTO_TXE_DELIVERY_COMPLETE_REQUESTED;

	pkt_entry = efa_proto_proto_tx_pke_init_common(txe, txe->peer);
	if (OFI_UNLIKELY(!pkt_entry))
		return -FI_EAGAIN;

	ep->send_pkt_entry_vec[0] = pkt_entry;
	ep->send_pkt_entry_vec_size = 1;

	pkt_entry->handle_pke = &efa_proto_proto_longcts_handle_req_send_completion;

	/* The DC and non-DC long CTS headers have the same layout. */
	rtm_hdr = efa_proto_pke_get_longcts_rtm_base_hdr(pkt_entry);
	rtm_hdr->msg_length = txe->total_len;
	rtm_hdr->send_id = txe->ope_id;
	rtm_hdr->credit_request = efa_env.tx_min_credits;

	hdr_size = efa_proto_pke_get_req_hdr_size(pkt_entry);
	if (txe->internal_flags & EFA_PROTO_OPE_READ_NACK) {
		/* A read NACK REQ continues a transfer and carries no data. */
		rtm_hdr->hdr.flags |= EFA_PROTO_REQ_READ_NACK;
		rtm_payload_size = 0;
	} else {
		/* Fill the packet with as much aligned payload as fits. */
		iface = txe->desc[0] ? ((struct efa_mr *) txe->desc[0])->iface :
				       FI_HMEM_SYSTEM;
		memory_alignment = efa_proto_ep_get_memory_alignment(ep, iface);
		rtm_payload_size = (ep->mtu_size - hdr_size) &
				   ~(memory_alignment - 1);
		assert(rtm_payload_size > 0);
		/* The REQ holds only part of the message. */
		assert(rtm_payload_size < txe->total_len);
	}

	ret = efa_proto_pke_init_payload_from_ope(pkt_entry, txe, hdr_size, 0,
						rtm_payload_size);
	if (ret) {
		efa_proto_pke_release_tx(pkt_entry);
		return ret;
	}

	EFA_DBG(FI_LOG_EP_DATA,
		"longcts protocol: posting 1 REQ pke, payload_size %zu, total_len %zu, msg_id %" PRIu32
		"\n",
		pkt_entry->payload_size, txe->total_len, txe->msg_id);

	return FI_SUCCESS;
}

/* CTSDATA, shared by the long CTS protocols */

/**
 * @brief Handle the send completion of a CTSDATA packet.
 *
 * A delivery complete txe is released once its sends have all completed and
 * the peer's RECEIPT has arrived; otherwise the ope completes once all its data
 * has been acked and none of its packets are in flight or queued.
 *
 * @param[in]	pkt_entry	the CTSDATA packet
 * @param[in]	sender		the sender of the packet's ope
 */
ssize_t efa_proto_proto_ctsdata_handle_send_completion(
	struct efa_proto_pke *pkt_entry,
	struct efa_proto_ope_ctsdata_sender *sender)
{
	struct efa_proto_ope *ope = pkt_entry->ope;

	assert(ope);

	if (ope->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING) {
		efa_proto_txe_progress_peer_abort_if_drained(ope);
	} else if (pkt_entry->flags & EFA_PROTO_PKE_DC_LONGCTS_DATA) {
		if (efa_proto_txe_with_remote_ack_ready_for_release(ope))
			efa_proto_txe_release(ope);
	} else {
		sender->bytes_acked +=
			efa_proto_pke_get_ctsdata_hdr(pkt_entry)->seg_length;
		if (efa_proto_ope_send_done(ope, sender->bytes_acked))
			efa_proto_ope_handle_send_completed(ope);
	}

	efa_proto_pke_release_tx(pkt_entry);
	return 0;
}

/**
 * @brief Send the next window of an ope's data as CTSDATA packets.
 *
 * The window is split into full packets starting at bytes_sent, limited by the
 * TX packets available, and posted in one batch. Returns -FI_ECANCELED if a
 * source MR was closed.
 *
 * @param[in]	ope			the ope that sends the data
 * @param[in]	sender			the sender of the ope
 * @param[in]	handle_send_completion	the ope's CTSDATA send completion
 */
ssize_t efa_proto_proto_post_ctsdata(
	struct efa_proto_ope *ope, struct efa_proto_ope_ctsdata_sender *sender,
	efa_proto_pke_callback handle_send_completion)
{
	struct efa_proto_ep *ep = ope->ep;
	struct efa_proto_pke *pkt_entry;
	size_t i, pkt_entry_cnt, pkt_entry_cnt_allocated = 0;
	size_t data_size, remaining;
	uint64_t segment_offset;
	ssize_t err;

	assert(sender->window > 0);

	if (!efa_proto_mr_gen_check_ope(ope))
		return -FI_ECANCELED;

	pkt_entry_cnt = efa_proto_ep_get_available_tx_pkts(ep);
	if (pkt_entry_cnt == 0)
		return -FI_EAGAIN;

	pkt_entry_cnt = MIN(pkt_entry_cnt, (sender->window - 1) /
					   ep->max_data_payload_size + 1);
	assert(pkt_entry_cnt <= efa_base_ep_get_tx_pool_size(&ep->base_ep));

	segment_offset = sender->bytes_sent;
	remaining = sender->window;
	for (i = 0; i < pkt_entry_cnt; ++i) {
		pkt_entry = efa_proto_pke_alloc(ep, ep->efa_tx_pkt_pool,
					      EFA_PROTO_PKE_FROM_EFA_TX_POOL);
		if (OFI_UNLIKELY(!pkt_entry)) {
			err = -FI_EAGAIN;
			goto release;
		}
		ep->send_pkt_entry_vec[i] = pkt_entry;
		pkt_entry_cnt_allocated++;

		data_size = MIN(remaining, ep->max_data_payload_size);
		err = efa_proto_pke_init_ctsdata(pkt_entry, ope, segment_offset,
					       data_size);
		if (OFI_UNLIKELY(err))
			goto release;

		pkt_entry->handle_pke = handle_send_completion;
		segment_offset += data_size;
		remaining -= data_size;
	}
	ep->send_pkt_entry_vec_size = pkt_entry_cnt;

	/* The window only shrinks once the packets are posted, so never batch. */
	err = efa_proto_pke_sendv(ep->send_pkt_entry_vec, pkt_entry_cnt, 0);
	if (OFI_UNLIKELY(err))
		goto release;

	for (i = 0; i < pkt_entry_cnt; ++i) {
		data_size = efa_proto_pke_get_ctsdata_hdr(
				    ep->send_pkt_entry_vec[i])->seg_length;
		sender->bytes_sent += data_size;
		sender->window -= data_size;
	}
	assert(sender->window >= 0);

	return 0;

release:
	for (i = 0; i < pkt_entry_cnt_allocated; ++i)
		efa_proto_pke_release_tx(ep->send_pkt_entry_vec[i]);
	return err;
}
