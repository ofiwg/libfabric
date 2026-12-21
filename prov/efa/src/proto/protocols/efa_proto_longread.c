/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include "efa_proto_longread.h"
#include "efa.h"
#include "efa_proto_domain.h"
#include "efa_proto_ope.h"
#include "efa_proto_pke_req.h"
#include "efa_proto_pke_rtm.h"
#include "efa_proto_pke_utils.h"
#include "efa_proto_pkt_type.h"
#include "efa_proto_tracepoint.h"

#define EFA_PROTO_LONGREAD_TXE struct efa_proto_txe_msg
#define EFA_PROTO_LONGREAD_RXE struct efa_proto_rxe_read_msg

static inline EFA_PROTO_LONGREAD_RXE *
efa_proto_longread_rxe(struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	assert(rxe->proto == &efa_proto_longread);
	return (EFA_PROTO_LONGREAD_RXE *) rxe;
}

/**
 * @brief The reader of a long read or runt read message rxe
 */
struct efa_proto_rxe_reader *
efa_proto_read_msg_rxe_reader(struct efa_proto_ope *rxe)
{
	assert(efa_proto_rxe_is_msg(rxe));
	return &((struct efa_proto_rxe_read_msg *) rxe)->reader;
}

/*
 * List of packet types used by this protocol
 *
 * For send/recv operations
 * EFA_PROTO_LONGREAD_MSGRTM_PKT
 * EFA_PROTO_LONGREAD_TAGRTM_PKT
 *
 * Sent by the receiver once it has read the whole message
 * EFA_PROTO_EOR_PKT
 *
 * Sent by the receiver when it cannot register the receive buffer
 * EFA_PROTO_READ_NACK_PKT
 */

/*
 * Description of the protocol
 * https://github.com/ofiwg/libfabric/blob/main/prov/efa/docs/efa_proto_v4.md#long-read-message-subprotocol
 */

static ssize_t
efa_proto_longread_handle_matched_rtm(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *rxe = pkt_entry->ope;
	EFA_PROTO_LONGREAD_RXE *read_rxe = efa_proto_longread_rxe(rxe);
	struct efa_proto_longread_rtm_base_hdr *rtm_hdr =
		efa_proto_pke_get_longread_rtm_base_hdr(pkt_entry);
	struct fi_rma_iov *read_iov = (struct fi_rma_iov *)
		(pkt_entry->wiredata + efa_proto_pke_get_req_hdr_size(pkt_entry));
	ssize_t ret;

	efa_proto_pke_prepare_matched_rtm(pkt_entry);

	rxe->remote_ope_id = rtm_hdr->send_id;
	read_rxe->reader.rma.rma_iov_count = rtm_hdr->read_iov_count;
	memcpy(read_rxe->reader.rma.rma_iov, read_iov,
	       read_rxe->reader.rma.rma_iov_count * sizeof (struct fi_rma_iov));

	efa_proto_tracepoint(longread_read_posted, rxe->msg_id,
			   (size_t) rxe->cq_entry.op_context, rxe->total_len);

	ret = efa_proto_pke_post_remote_read_or_nack(rxe->ep, pkt_entry, rxe,
						     &read_rxe->reader.rma,
						     &read_rxe->reader.read, 0);
	efa_proto_pke_release_rx(pkt_entry);
	return ret;
}

/**
 * @brief Check if the long read protocol can be used for this send.
 *
 * The receiver RDMA reads the message straight from the source buffers, so they
 * must be reachable over p2p and registered, and the peer must support RDMA read.
 * A send that only long read can carry (efa_proto_txe_needs_longread())
 * takes it whatever its size. Such a send is never FI_INJECT: it includes device
 * memory, which fi_msg(3) does not allow with FI_INJECT under FI_MR_HMEM.
 */
static bool efa_proto_longread_can_use_for_send(struct efa_proto_iface *proto,
						    struct efa_proto_ope *txe,
						    int req_pkt_type,
						    uint16_t header_flags,
						    int hmem_iface,
						    bool use_p2p)
{
	bool needs_longread = efa_proto_txe_needs_longread(txe);

	assert(!needs_longread || !(txe->fi_flags & FI_INJECT));

	if (!needs_longread &&
	    !efa_proto_msg_size_in_bounds(proto, hmem_iface, txe->total_len))
		return false;

	return use_p2p && efa_proto_txe_iovs_registered(txe) &&
	       efa_proto_interop_rdma_read(txe->ep, txe->peer);
}

static bool efa_proto_longread_set_bounds(struct efa_proto_iface *proto, enum fi_hmem_iface target_hmem_iface, enum fi_hmem_iface bounds_profile_hmem_iface){
	switch (bounds_profile_hmem_iface) {
	case FI_HMEM_SYSTEM:
		proto->min_size[target_hmem_iface] = EFA_DEFAULT_INTER_MIN_READ_MESSAGE_SIZE;
		return true;
	case FI_HMEM_SYNAPSEAI:
		proto->min_size[target_hmem_iface] = 1;
		return false;
	default:
		proto->min_size[target_hmem_iface] = efa_proto_max_eager_msg_size_with_largest_header() + 1;
		return true;
	}
}

/**
 * @brief Fill the txe of a long read message
 */
static void efa_proto_longread_fill_txe(struct efa_proto_ope *txe,
					struct efa_proto_ep *ep,
					struct efa_proto_peer *peer,
					const struct fi_msg *msg,
					uint32_t op, uint64_t fi_flags,
					uint32_t internal_flags)
{
	efa_proto_txe_construct_common(txe, ep, peer, msg, op, fi_flags,
				     internal_flags);
}

EFA_PROTO_IFACE_DEF(longread,
	.fill_txe = &efa_proto_longread_fill_txe,
	.rxe_reader = &efa_proto_read_msg_rxe_reader,
	.wants_mr = true,
	.min_param_name = "inter_min_read_message_size",
	.set_bounds = &efa_proto_longread_set_bounds,
	.release_txe_on_error = true,
	.can_use_protocol = &efa_proto_longread_can_use_for_send,
	.construct_tx_pkes = &efa_proto_longread_construct_tx_pkes,
	/* Long read has no DC variant, so the DC entries reuse the non-DC types. */
	.req_pkt_type = EFA_PROTO_LONGREAD_MSGRTM_PKT,
	.req_pkt_type_dc = EFA_PROTO_LONGREAD_MSGRTM_PKT,
	.req_pkt_type_tagged = EFA_PROTO_LONGREAD_TAGRTM_PKT,
	.req_pkt_type_tagged_dc = EFA_PROTO_LONGREAD_TAGRTM_PKT,
	.handle_tx_pkes_posted = &efa_proto_longread_handle_tx_pkes_posted,
	.handle_unexp_pke_match = &efa_proto_longread_handle_matched_rtm,
	.handle_txe_pke = &efa_proto_longread_handle_txe_pke,
);

/* TX path callbacks */

/**
 * @brief Count this message in the domain's read messages in flight.
 *
 * EFA_PROTO_TXE_READ_MSG_COUNTED ensures it is counted only once per message.
 */
void efa_proto_longread_handle_tx_pkes_posted(struct efa_proto_ep *ep,
						 struct efa_proto_ope *txe)
{
	if (txe->internal_flags & EFA_PROTO_TXE_READ_MSG_COUNTED)
		return;

	ofi_atomic_inc64(&efa_proto_ep_proto_domain(ep)->num_read_msg_in_flight);
	txe->internal_flags |= EFA_PROTO_TXE_READ_MSG_COUNTED;
}

/**
 * @brief Handle send completion of the long read RTM.
 *
 * The user completion is written when the receiver's EOR arrives, and the txe
 * is released by whichever of this completion and the EOR comes last. After a
 * read NACK, the operation continues on the long CTS protocol once this
 * completion has arrived.
 */
ssize_t efa_proto_longread_handle_rtm_send_completion(
	struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *txe;

	txe = pkt_entry->ope;
	assert(txe);

	if (efa_proto_txe_with_remote_ack_ready_for_release(txe))
		efa_proto_txe_release(txe);
	else if (txe->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING)
		efa_proto_txe_progress_peer_abort_if_drained(txe);
	else if ((txe->internal_flags & EFA_PROTO_OPE_READ_NACK) &&
		 efa_proto_ope_drained(txe))
		efa_proto_txe_continue_after_read_nack(txe, 0, 0);

	efa_proto_pke_release_tx(pkt_entry);
	return 0;
}

/**
 * @brief Build the single long read RTM packet.
 *
 * The packet holds the REQ header followed by the read iov array the receiver
 * uses to RDMA read the message.
 */
int efa_proto_longread_construct_tx_pkes(struct efa_proto_ep *ep,
					    struct efa_proto_ope *txe,
					    uint64_t *pke_send_flags)
{
	int ret;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_longread_rtm_base_hdr *rtm_hdr;
	struct fi_rma_iov *read_iov;
	size_t hdr_size;

	/* This one packet starts the transfer, so ring the doorbell right away. */
	*pke_send_flags = 0;

	/* This protocol does not support injected sends. */
	assert(!(txe->fi_flags & FI_INJECT));

	assert(txe->req_pkt_type == (efa_proto_get_tagged(txe) ?
					EFA_PROTO_LONGREAD_TAGRTM_PKT :
					EFA_PROTO_LONGREAD_MSGRTM_PKT));

	pkt_entry = efa_proto_tx_pke_init_common(txe, txe->peer);
	if (OFI_UNLIKELY(!pkt_entry))
		return -FI_EAGAIN;

	ep->send_pkt_entry_vec[0] = pkt_entry;
	ep->send_pkt_entry_vec_size = 1;

	pkt_entry->handle_pke =
		&efa_proto_longread_handle_rtm_send_completion;

	rtm_hdr = efa_proto_pke_get_longread_rtm_base_hdr(pkt_entry);
	rtm_hdr->msg_length = txe->total_len;
	rtm_hdr->send_id = txe->local_ope_id;
	rtm_hdr->read_iov_count = txe->iov_count;

	/* The read iov array follows the REQ header and ends the packet. */
	hdr_size = efa_proto_pke_get_req_hdr_size(pkt_entry);
	read_iov = (struct fi_rma_iov *) (pkt_entry->wiredata + hdr_size);
	ret = efa_proto_txe_prepare_to_be_read(txe, read_iov);
	if (OFI_UNLIKELY(ret))
		goto err_release_pke;

	pkt_entry->pkt_size =
		hdr_size + txe->iov_count * sizeof(struct fi_rma_iov);

	EFA_DBG(FI_LOG_EP_DATA,
		"longread protocol: posting 1 pke, pkt_size %zu, total_len %zu, msg_id %" PRIu32
		"\n",
		pkt_entry->pkt_size, txe->total_len, txe->msg_id);

	return FI_SUCCESS;

err_release_pke:
	efa_proto_pke_release_tx(pkt_entry);
	return ret;
}

/**
 * @brief Complete a long read message or long read write txe on its EOR
 *
 * The receiver has read all of the txe's data, and the txe sends nothing
 * else, so the EOR completes it.
 */
static ssize_t efa_proto_longread_handle_eor(
	struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *txe = pkt_entry->ope;

	efa_proto_txe_release_read_msg_slot(txe);
	efa_proto_txe_report_completion(txe);
	txe->internal_flags |= EFA_PROTO_TXE_REMOTE_ACK_RECEIVED;
	if (efa_proto_txe_with_remote_ack_ready_for_release(txe))
		efa_proto_txe_release(txe);

	efa_proto_pke_release_rx(pkt_entry);
	return 0;
}

/**
 * @brief Mark a long read, long read write or runt read txe as NACKed by its
 * receiver, and continue it on the long CTS protocol once it has drained
 *
 * Reports any other packet type that names the txe as an EQ error.
 *
 * @param[in]	pkt_entry	the received packet
 * @param[in]	bytes_sent	bytes of the message the txe sent
 * @param[in]	bytes_acked	bytes of the message the txe had acked
 */
ssize_t efa_proto_longread_handle_read_nack(struct efa_proto_pke *pkt_entry,
					    uint64_t bytes_sent,
					    uint64_t bytes_acked)
{
	struct efa_proto_ope *txe = pkt_entry->ope;

	if (OFI_UNLIKELY(efa_proto_pke_get_base_hdr(pkt_entry)->type !=
			 EFA_PROTO_READ_NACK_PKT)) {
		efa_proto_report_unexpected_pke(pkt_entry, txe);
		return 0;
	}

	efa_proto_txe_release_read_msg_slot(txe);

	efa_proto_pke_release_rx(pkt_entry);
	txe->internal_flags |= EFA_PROTO_OPE_READ_NACK;

	/* Otherwise the read protocol's last send completion continues it. */
	if (efa_proto_ope_drained(txe))
		efa_proto_txe_continue_after_read_nack(txe, bytes_sent,
						       bytes_acked);
	return 0;
}

/**
 * @brief Handle a packet that names a long read message or long read write
 * txe: an EOR or a READ_NACK
 */
ssize_t efa_proto_longread_handle_txe_pke(
	struct efa_proto_pke *pkt_entry)
{
	if (efa_proto_pke_get_base_hdr(pkt_entry)->type == EFA_PROTO_EOR_PKT)
		return efa_proto_longread_handle_eor(pkt_entry);

	return efa_proto_longread_handle_read_nack(pkt_entry, 0, 0);
}
