/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include "efa_proto_proto_longcts_write.h"
#include "efa_proto_proto_longcts.h"
#include "ofi_iov.h"
#include "ofi_proto.h"
#include "efa_errno.h"
#include "efa.h"
#include "efa_env.h"
#include "efa_hmem.h"
#include "efa_base_ep.h"
#include "efa_proto_ep.h"
#include "efa_proto_rma.h"
#include "efa_proto_ope.h"
#include "efa_proto_pke.h"
#include "efa_proto_pke_rtw.h"
#include "efa_proto_proto_write.h"
#include "efa_proto_pke_utils.h"
#include "efa_proto_pkt_type.h"
#include "efa_proto_protocol.h"
#include "efa_proto_pke_req.h"

#define EFA_PROTO_LONGCTS_WRITE_TXE struct efa_proto_txe_longcts_write
#define EFA_PROTO_LONGCTS_WRITE_RXE struct efa_proto_rxe_write

static inline EFA_PROTO_LONGCTS_WRITE_TXE *
efa_proto_longcts_write_txe(struct efa_proto_ope *txe)
{
	assert(txe->type == EFA_PROTO_TXE);
	assert(txe->proto == &efa_proto_protocol_longcts_write);
	return (EFA_PROTO_LONGCTS_WRITE_TXE *) txe;
}

static inline EFA_PROTO_LONGCTS_WRITE_RXE *
efa_proto_longcts_write_rxe(struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	assert(rxe->proto == &efa_proto_protocol_longcts_write);
	return (EFA_PROTO_LONGCTS_WRITE_RXE *) rxe;
}

/*
 * List of packet types used by this protocol
 *
 * EFA_PROTO_LONGCTS_RTW_PKT
 * EFA_PROTO_DC_LONGCTS_RTW_PKT
 *
 * The remaining payload is pulled by the peer's CTS on the shared CTSDATA path,
 * which is not owned by this protocol.
 */

/*
 * Description of the protocol
 * https://github.com/ofiwg/libfabric/blob/main/prov/efa/docs/efa_proto_protocol_v4.md#emulated-longcts-write-featuresubprotocol
 */

/* TX path functions */

/**
 * @brief initialize the header of a LONGCTS RTW packet
 *
 * This function applies to both EFA_PROTO_LONGCTS_RTW_PKT and
 * EFA_PROTO_DC_LONGCTS_RTW_PKT
 */
static inline void
efa_proto_proto_longcts_write_init_rtw_hdr(struct efa_proto_pke *pkt_entry,
					   int pkt_type,
					   struct efa_proto_ope *txe,
					   const struct efa_proto_ope_rma *rma)
{
	struct efa_proto_longcts_rtw_hdr *rtw_hdr;

	rtw_hdr = (struct efa_proto_longcts_rtw_hdr *)pkt_entry->wiredata;
	rtw_hdr->rma_iov_count = rma->rma_iov_count;
	rtw_hdr->msg_length = txe->total_len;
	rtw_hdr->send_id = txe->ope_id;
	rtw_hdr->credit_request = efa_env.tx_min_credits;
	efa_proto_pke_init_req_hdr_common(pkt_entry, pkt_type, txe);
}

/**
 * @brief initialize a EFA_PROTO_LONGCTS_RTW packet
 *
 *
 * @param[in,out]	pkt_entry	packet entry to be initialized
 * @param[in]		txe		TX entry that has RMA write information
 * @returns
 * 0 on success.
 * negative libfabric error code on failure
 */
static ssize_t efa_proto_proto_longcts_write_init_rtw(struct efa_proto_pke *pkt_entry,
						    struct efa_proto_ope *txe)
{
	struct efa_proto_ope_rma *rma = &efa_proto_longcts_write_txe(txe)->rma;
	struct efa_proto_longcts_rtw_hdr *rtw_hdr;

	assert(txe->op == ofi_op_write);

	rtw_hdr = (struct efa_proto_longcts_rtw_hdr *)pkt_entry->wiredata;
	efa_proto_proto_longcts_write_init_rtw_hdr(pkt_entry,
						   EFA_PROTO_LONGCTS_RTW_PKT,
						   txe, rma);
	return efa_proto_proto_write_rtw_pke_init_common(pkt_entry, txe, rma,
						      rtw_hdr->rma_iov);
}

/**
 * @brief initialize a EFA_PROTO_DC_LONGCTS_RTW packet
 *
 * DC means delivery complete
 * @param[in,out]	pkt_entry	packet entry to be initialized
 * @param[in]		txe		TX entry that has RMA write information
 * @returns
 * 0 on success.
 * negative libfabric error code on failure
 */
static ssize_t efa_proto_proto_longcts_write_init_dc_rtw(struct efa_proto_pke *pkt_entry,
						       struct efa_proto_ope *txe)
{
	struct efa_proto_ope_rma *rma = &efa_proto_longcts_write_txe(txe)->rma;
	struct efa_proto_longcts_rtw_hdr *rtw_hdr;

	assert(txe->op == ofi_op_write);

	txe->internal_flags |= EFA_PROTO_TXE_DELIVERY_COMPLETE_REQUESTED;
	rtw_hdr = (struct efa_proto_longcts_rtw_hdr *)pkt_entry->wiredata;
	efa_proto_proto_longcts_write_init_rtw_hdr(pkt_entry,
						   EFA_PROTO_DC_LONGCTS_RTW_PKT,
						   txe, rma);
	return efa_proto_proto_write_rtw_pke_init_common(pkt_entry, txe, rma,
						      rtw_hdr->rma_iov);
}

/**
 * @brief handle the "send completion" event of a non-DC LONGCTS RTW packet
 *
 * @param[in]	pkt_entry	LONGCTS RTW packet entry
 */
static void efa_proto_proto_longcts_write_handle_rtw_send_completion(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope_ctsdata_sender *sender;
	struct efa_proto_ope *txe;

	txe = pkt_entry->ope;
	sender = &efa_proto_longcts_write_txe(txe)->sender;
	sender->bytes_acked += pkt_entry->payload_size;
	if (efa_proto_ope_send_done(txe, sender->bytes_acked))
		efa_proto_ope_handle_send_completed(txe);
}

/**
 * @brief Handle the send completion of a LONGCTS RTW packet.
 *
 * Dispatches to the delivery complete or transmit complete completion path. A
 * delivery complete write must also wait for the peer's RECEIPT, so it only
 * releases the TXE here if that RECEIPT already arrived.
 */
ssize_t efa_proto_proto_longcts_write_handle_send_completion(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *txe;

	txe = pkt_entry->ope;
	assert(txe);

	if (txe->internal_flags & EFA_PROTO_TXE_DELIVERY_COMPLETE_REQUESTED) {
		if (txe->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING)
			efa_proto_txe_progress_peer_abort_if_drained(txe);
		else if (efa_proto_txe_with_remote_ack_ready_for_release(txe))
			efa_proto_txe_release(txe);
	} else {
		efa_proto_proto_longcts_write_handle_rtw_send_completion(pkt_entry);
	}

	efa_proto_pke_release_tx(pkt_entry);
	return 0;
}

/**
 * @brief Bookkeeping after the initial LONGCTS RTW packet has been posted.
 *
 * The peer pulls the remaining payload with CTS, so account for the bytes in
 * the initial packet and pre-fill the source descriptor for the CTSDATA pkts.
 */
static void efa_proto_proto_longcts_write_handle_tx_pkes_posted(struct efa_proto_ep *ep,
							      struct efa_proto_ope *txe)
{
	struct efa_proto_ope_ctsdata_sender *sender =
		&efa_proto_longcts_write_txe(txe)->sender;
	struct efa_proto_pke *pkt_entry = ep->send_pkt_entry_vec[0];

	sender->bytes_sent += pkt_entry->payload_size;
	assert(sender->bytes_sent < txe->total_len);
	if (efa_is_cache_available(efa_proto_ep_proto_domain(ep)))
		efa_proto_ope_try_fill_desc(txe, 0, FI_SEND);
}

/**
 * @brief Construct the TX packet entry for the long CTS write protocol.
 *
 * Allocates the initial RTW packet entry, writes the remote memory region and
 * the first segment of payload into it, and sets the per-packet send completion
 * callback. The remaining payload is sent later on the CTSDATA path. On success
 * ep->send_pkt_entry_vec[0] holds the packet entry.
 *
 * @return 0 on success, negative errno on failure
 */
int efa_proto_proto_longcts_write_construct_tx_pkes(struct efa_proto_ep *ep,
						  struct efa_proto_ope *txe,
						  uint64_t *pke_send_flags)
{
	int ret;
	struct efa_proto_pke *pkt_entry;

	/* Long CTS write posts multiple packets, so it does not honor FI_MORE. */
	*pke_send_flags = 0;

	assert(efa_proto_ep_get_available_tx_pkts(ep) > 0);

	pkt_entry = efa_proto_pke_alloc(ep, ep->efa_tx_pkt_pool,
				      EFA_PROTO_PKE_FROM_EFA_TX_POOL);
	if (OFI_UNLIKELY(!pkt_entry))
		return -FI_EAGAIN;

	efa_proto_pke_set_ope(pkt_entry, txe);
	pkt_entry->peer = txe->peer;
	pkt_entry->handle_pke =
		&efa_proto_proto_longcts_write_handle_send_completion;

	if (txe->req_pkt_type ==
	    efa_proto_protocol_longcts_write.req_pkt_type_dc)
		ret = efa_proto_proto_longcts_write_init_dc_rtw(pkt_entry, txe);
	else
		ret = efa_proto_proto_longcts_write_init_rtw(pkt_entry, txe);
	if (ret)
		goto err;

	ep->send_pkt_entry_vec[0] = pkt_entry;
	ep->send_pkt_entry_vec_size = 1;
	return FI_SUCCESS;

err:
	efa_proto_pke_release_tx(pkt_entry);
	return ret;
}

/**
 * @brief Check if the long CTS write protocol can handle this operation.
 *
 * Long CTS write is the fallback for writes that neither fit in a single packet
 * nor can use the read based protocol. SynapseAI is served by the read based
 * protocol, so it is rejected here.
 */
static bool efa_proto_proto_longcts_write_can_use(
	struct efa_proto_protocol *proto, struct efa_proto_ope *txe,
	int req_pkt_type, uint16_t header_flags, int iface, bool use_p2p)
{
	size_t max_data_offset;

	if (!efa_proto_proto_msg_size_in_bounds(proto, iface, txe->total_len))
		return false;

	/* TODO: remove interface-specific run-time checks for protocol usage */
	if (iface == FI_HMEM_SYNAPSEAI)
		return false;

	/* the txe still waits for its protocol: take its rma by its op */
	max_data_offset = efa_proto_pkt_type_get_req_hdr_size(
		req_pkt_type, header_flags,
		efa_proto_txe_rma(txe)->rma_iov_count);
	return txe->total_len > txe->ep->mtu_size - max_data_offset;
}

/**
 * @brief Handle the send completion of an emulated long CTS write's CTSDATA
 * packet
 */
static ssize_t efa_proto_proto_longcts_write_handle_ctsdata_send_completion(
	struct efa_proto_pke *pkt_entry)
{
	EFA_PROTO_LONGCTS_WRITE_TXE *write_txe =
		efa_proto_longcts_write_txe(pkt_entry->ope);

	return efa_proto_proto_ctsdata_handle_send_completion(
		pkt_entry, &write_txe->sender);
}

/**
 * @brief Send the next window of an emulated long CTS write, if the receiver
 * granted one
 */
static ssize_t efa_proto_proto_longcts_write_post_continuation(
	struct efa_proto_ope *txe)
{
	struct efa_proto_ope_ctsdata_sender *sender =
		&efa_proto_longcts_write_txe(txe)->sender;

	if (sender->window <= 0)
		return 0;

	return efa_proto_proto_post_ctsdata(
		txe, sender,
		&efa_proto_proto_longcts_write_handle_ctsdata_send_completion);
}

/**
 * @brief Handle a packet that names an emulated long CTS write's txe: a CTS
 */
static void efa_proto_proto_longcts_write_handle_txe_pke(
	struct efa_proto_pke *pkt_entry, struct efa_proto_ope *txe)
{
	struct efa_proto_ope_ctsdata_sender *sender =
		&efa_proto_longcts_write_txe(txe)->sender;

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
 * @brief Handle a packet that names an emulated long CTS write's rxe: CTSDATA
 */
static void efa_proto_proto_longcts_write_handle_rxe_pke(
	struct efa_proto_pke *pkt_entry, struct efa_proto_ope *rxe)
{
	struct efa_proto_ope_receiver *receiver =
		&efa_proto_longcts_write_rxe(rxe)->receiver;

	switch (efa_proto_pke_get_base_hdr(pkt_entry)->type) {
	case EFA_PROTO_CTSDATA_PKT:
		efa_proto_proto_ctsdata_receiver_handle_ctsdata(pkt_entry, rxe,
								receiver);
		return;
	default:
		efa_proto_proto_report_unexpected_pke(pkt_entry, rxe);
	}
}

/**
 * @brief Fill the txe of an emulated long CTS write
 */
static void efa_proto_proto_longcts_write_fill_txe(struct efa_proto_ope *txe,
						   struct efa_proto_ep *ep,
						   struct efa_proto_peer *peer,
						   const struct fi_msg *msg,
						   uint32_t op,
						   uint64_t fi_flags,
						   uint32_t internal_flags)
{
	efa_proto_txe_construct_common(txe, ep, peer, msg, op, fi_flags,
				     internal_flags);
	memset(&efa_proto_longcts_write_txe(txe)->sender, 0,
	       sizeof(struct efa_proto_ope_ctsdata_sender));
}

EFA_PROTO_PROTOCOL_DEF(longcts_write,
	.fill_txe = &efa_proto_proto_longcts_write_fill_txe,
	.wants_mr = false,
	.release_txe_on_error = true,
	.receiver_type = EFA_PROTO_RXE,
	.can_use_protocol = &efa_proto_proto_longcts_write_can_use,
	.construct_tx_pkes = &efa_proto_proto_longcts_write_construct_tx_pkes,
	.post_continuation = &efa_proto_proto_longcts_write_post_continuation,
	.handle_txe_pke = &efa_proto_proto_longcts_write_handle_txe_pke,
	.handle_rxe_pke = &efa_proto_proto_longcts_write_handle_rxe_pke,
	.req_pkt_type = EFA_PROTO_LONGCTS_RTW_PKT,
	.req_pkt_type_dc = EFA_PROTO_DC_LONGCTS_RTW_PKT,
	.handle_tx_pkes_posted = &efa_proto_proto_longcts_write_handle_tx_pkes_posted,
);

/* RX path functions */

/**
 * @brief handle the event that a LONGCTS RTW packet has been received
 *
 * applies to both EFA_PROTO_LONGCTS_RTW_PKT and EFA_PROTO_DC_LONGCTS_RTW_PKT
 *
 * @param[in]	pkt_entry	received LONGCTS RTW paket entry
 */
void efa_proto_proto_longcts_write_handle_rtw_recv(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ep *ep;
	struct efa_proto_ope *rxe;
	struct efa_proto_longcts_rtw_hdr *rtw_hdr;
	ssize_t err;
	uint32_t tx_id;

	ep = pkt_entry->ep;
	rxe = efa_proto_pke_alloc_rtw_rxe(pkt_entry,
					  &efa_proto_protocol_longcts_write);
	if (!rxe) {
		EFA_PROTO_GET_PKE_PEER_ADDR_STR(pkt_entry, peer_addr_str);
		EFA_WARN(FI_LOG_CQ,
			 "RX entries exhausted while handling pkt type %d from peer %s.\n",
			 efa_proto_pkt_type_of(pkt_entry), peer_addr_str);
		efa_base_ep_write_eq_error(&pkt_entry->ep->base_ep,
					   FI_ENOBUFS,
					   FI_EFA_ERR_RXE_POOL_EXHAUSTED);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	rtw_hdr = (struct efa_proto_longcts_rtw_hdr *)pkt_entry->wiredata;
	tx_id = rtw_hdr->send_id;
	if (rtw_hdr->type == EFA_PROTO_DC_LONGCTS_RTW_PKT)
		rxe->internal_flags |= EFA_PROTO_TXE_DELIVERY_COMPLETE_REQUESTED;

	rxe->iov_count = rtw_hdr->rma_iov_count;
	err = efa_proto_rma_verified_copy_iov(ep, rtw_hdr->rma_iov, rtw_hdr->rma_iov_count,
					FI_REMOTE_WRITE, rxe->iov, rxe->desc);
	if (OFI_UNLIKELY(err)) {
		EFA_PROTO_GET_PKE_PEER_ADDR_STR(pkt_entry, peer_addr_str);
		EFA_WARN(FI_LOG_CQ,
			 "RMA address verify failed for pkt type %d from peer %s: %s\n",
			 efa_proto_pkt_type_of(pkt_entry), peer_addr_str,
			 fi_strerror(-err));
		efa_base_ep_write_eq_error(&ep->base_ep, err, FI_EFA_ERR_RMA_ADDR);
		efa_proto_rxe_release(rxe);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	rxe->cq_entry.len = ofi_total_iov_len(rxe->iov, rxe->iov_count);
	rxe->cq_entry.buf = rxe->iov[0].iov_base;
	rxe->total_len = rxe->cq_entry.len;

	efa_proto_longcts_write_rxe(rxe)->receiver.bytes_received +=
		pkt_entry->payload_size;
	if (pkt_entry->payload_size >= rxe->total_len) {
		EFA_WARN(FI_LOG_CQ, "Long RTW size mismatch! payload_size: %ld total_len: %ld, pkt type %d, send_id %u\n",
			 pkt_entry->payload_size, rxe->total_len,
			 efa_proto_pkt_type_of(pkt_entry), tx_id);
		EFA_WARN(FI_LOG_CQ, "target buffer: %p length: %ld\n", rxe->iov[0].iov_base,
			rxe->iov[0].iov_len);
		efa_base_ep_write_eq_error(&ep->base_ep, FI_EINVAL, FI_EFA_ERR_RTM_MISMATCH);
		efa_proto_rxe_release(rxe);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	} else {
		err = efa_proto_pke_copy_payload_to_ope(pkt_entry, rxe);
		if (OFI_UNLIKELY(err)) {
			/* copy_payload_to_ope() releases pkt_entry on error; do not release it here. */
			efa_base_ep_write_eq_error(&ep->base_ep, err, FI_EFA_ERR_RXE_COPY);
			efa_proto_rxe_release(rxe);
			return;
		}
	}

#if ENABLE_DEBUG
	dlist_insert_tail(&rxe->pending_recv_entry, &ep->ope_recv_list);
	ep->pending_recv_counter++;
#endif
	rxe->state = EFA_PROTO_RXE_RECV;
	rxe->peer_ope_id = tx_id;
	err = efa_proto_ope_post_send_or_queue(rxe, EFA_PROTO_CTS_PKT);
	if (OFI_UNLIKELY(err)) {
		EFA_WARN(FI_LOG_CQ, "Cannot post CTS packet, tx_id %u: %s\n",
			 tx_id, fi_strerror(-err));
		efa_proto_rxe_handle_error(rxe, -err, FI_EFA_ERR_PKT_POST);
		efa_proto_rxe_release(rxe);
	}
}
