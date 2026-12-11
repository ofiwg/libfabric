/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include "efa_proto_proto_longcts_rtr.h"
#include "efa_proto_proto_longcts.h"
#include "efa.h"
#include "efa_env.h"
#include "efa_proto_ep.h"
#include "efa_proto_ope.h"
#include "efa_proto_pke.h"
#include "efa_proto_pke_rtr.h"
#include "efa_proto_pke_nonreq.h"
#include "efa_proto_pke_utils.h"
#include "efa_proto_pkt_type.h"
#include "efa_proto_protocol.h"

#define EFA_PROTO_LONGCTS_RTR_TXE struct efa_proto_txe_rtr
#define EFA_PROTO_LONGCTS_RTR_RXE struct efa_proto_rxe_read_rsp

static inline EFA_PROTO_LONGCTS_RTR_TXE *
efa_proto_longcts_rtr_txe(struct efa_proto_ope *txe)
{
	assert(txe->type == EFA_PROTO_TXE);
	assert(txe->proto == &efa_proto_protocol_longcts_rtr);
	return (EFA_PROTO_LONGCTS_RTR_TXE *) txe;
}

static inline EFA_PROTO_LONGCTS_RTR_RXE *
efa_proto_longcts_rtr_rxe(struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	assert(rxe->proto == &efa_proto_protocol_longcts_rtr);
	return (EFA_PROTO_LONGCTS_RTR_RXE *) rxe;
}

/*
 * List of packet types used by this protocol
 *
 * EFA_PROTO_LONGCTS_RTR_PKT
 *
 * The response data arrives on the shared CTS/CTSDATA path, which is not owned
 * by this protocol.
 */

/*
 * Description of the protocol
 * https://github.com/ofiwg/libfabric/blob/main/prov/efa/docs/efa_proto_protocol_v4.md#emulated-longcts-read-featuresubprotocol
 */

/**
 * @brief Check if the long CTS read protocol can handle this operation.
 *
 * Long CTS read is the fallback for reads that do not fit in a single response
 * packet, so it always applies once short read has been ruled out.
 */
static bool efa_proto_proto_longcts_rtr_can_use(
	struct efa_proto_protocol *proto, struct efa_proto_ope *txe,
	int req_pkt_type, uint16_t header_flags, int iface, bool use_p2p)
{
	if (!efa_proto_proto_msg_size_in_bounds(proto, iface, txe->total_len))
		return false;

	assert(txe->total_len >=
	       txe->ep->mtu_size - sizeof(struct efa_proto_readrsp_hdr));
	return true;
}

/**
 * @brief Handle the send completion of a long CTS RTR packet.
 *
 * An emulated read is driven by the response data, not by the RTR send, so the
 * RTR send completion does not finish the read. Release the txe here only if
 * the response was already fully received; otherwise
 * efa_proto_ope_handle_recv_completed() reports the completion and releases it,
 * whichever happens last.
 */
ssize_t efa_proto_proto_longcts_rtr_handle_send_completion(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *txe;

	txe = pkt_entry->ope;
	assert(txe);

	if (efa_proto_txe_emulated_read_ready_for_release(txe))
		efa_proto_txe_release(txe);

	efa_proto_pke_release_tx(pkt_entry);
	return 0;
}

/**
 * @brief initialize a EFA_PROTO_LONGCTS_RTR_PKT
 *
 * @param[in]		pkt_entry	packet entry to be initialized
 * @param[in]		txe		TX entry that has RMA read information
 */
static ssize_t efa_proto_pke_init_longcts_rtr(struct efa_proto_pke *pkt_entry,
					    struct efa_proto_ope *txe)
{
	EFA_PROTO_LONGCTS_RTR_TXE *rtr_txe = efa_proto_longcts_rtr_txe(txe);

	efa_proto_pke_init_rtr_common(pkt_entry,
				    EFA_PROTO_LONGCTS_RTR_PKT,
				    txe,
				    &rtr_txe->rma,
				    rtr_txe->receiver.window);
	return 0;
}

/**
 * @brief Construct the TX packet entry for the long CTS read protocol.
 *
 * Sets the flow-control window, allocates a single RTR packet entry describing
 * the remote memory to read, and sets the per-packet send completion callback.
 * The RTR has no payload, so FI_MORE is not honored. On success
 * ep->send_pkt_entry_vec[0] holds the packet entry.
 *
 * @return 0 on success, negative errno on failure
 */
int efa_proto_proto_longcts_rtr_construct_tx_pkes(struct efa_proto_ep *ep,
						struct efa_proto_ope *txe,
						uint64_t *pke_send_flags)
{
	int ret;
	struct efa_proto_pke *pkt_entry;

	*pke_send_flags = 0;

	assert(ep->efa_max_outstanding_tx_ops - ep->efa_outstanding_tx_ops -
		       ep->efa_rnr_queued_pkt_cnt >
	       0);

	assert(efa_env.tx_min_credits > 0);
	efa_proto_longcts_rtr_txe(txe)->receiver.window =
		MIN(txe->total_len,
		    efa_env.tx_min_credits * ep->max_data_payload_size);

	pkt_entry = efa_proto_pke_alloc(ep, ep->efa_tx_pkt_pool,
				      EFA_PROTO_PKE_FROM_EFA_TX_POOL);
	if (OFI_UNLIKELY(!pkt_entry))
		return -FI_EAGAIN;

	efa_proto_pke_set_ope(pkt_entry, txe);
	pkt_entry->peer = txe->peer;
	pkt_entry->handle_pke =
		&efa_proto_proto_longcts_rtr_handle_send_completion;

	ret = efa_proto_pke_init_longcts_rtr(pkt_entry, txe);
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
 * @brief Handle the send completion of a read responder's CTSDATA packet
 */
static ssize_t efa_proto_proto_longcts_rtr_handle_ctsdata_send_completion(
	struct efa_proto_pke *pkt_entry)
{
	return efa_proto_proto_ctsdata_handle_send_completion(
		pkt_entry, &efa_proto_longcts_rtr_rxe(pkt_entry->ope)->sender);
}

/**
 * @brief Send the next window of an emulated long CTS read's response, if the
 * requester granted one
 */
static ssize_t efa_proto_proto_longcts_rtr_post_continuation(
	struct efa_proto_ope *rxe)
{
	struct efa_proto_ope_ctsdata_sender *sender =
		&efa_proto_longcts_rtr_rxe(rxe)->sender;

	if (sender->window <= 0)
		return 0;

	return efa_proto_proto_post_ctsdata(
		rxe, sender,
		&efa_proto_proto_longcts_rtr_handle_ctsdata_send_completion);
}

/**
 * @brief Handle a packet that names an emulated long CTS read's txe: CTSDATA
 * or a READRSP
 */
static void efa_proto_proto_longcts_rtr_handle_txe_pke(
	struct efa_proto_pke *pkt_entry, struct efa_proto_ope *txe)
{
	struct efa_proto_ope_receiver *receiver =
		&efa_proto_longcts_rtr_txe(txe)->receiver;

	switch (efa_proto_pke_get_base_hdr(pkt_entry)->type) {
	case EFA_PROTO_CTSDATA_PKT:
		efa_proto_proto_ctsdata_receiver_handle_ctsdata(pkt_entry, txe,
								receiver);
		return;
	case EFA_PROTO_READRSP_PKT:
		efa_proto_pke_proc_readrsp(pkt_entry, txe, receiver);
		return;
	default:
		efa_proto_proto_report_unexpected_pke(pkt_entry, txe);
	}
}

/**
 * @brief Handle a packet that names the read responder's rxe of an emulated
 * long CTS read: a CTS
 */
static void efa_proto_proto_longcts_rtr_handle_rxe_pke(
	struct efa_proto_pke *pkt_entry, struct efa_proto_ope *rxe)
{
	struct efa_proto_ope_ctsdata_sender *sender =
		&efa_proto_longcts_rtr_rxe(rxe)->sender;

	switch (efa_proto_pke_get_base_hdr(pkt_entry)->type) {
	case EFA_PROTO_CTS_PKT:
		efa_proto_proto_ctsdata_sender_handle_cts(pkt_entry, rxe,
							  sender);
		return;
	default:
		efa_proto_proto_report_unexpected_pke(pkt_entry, rxe);
	}
}

/**
 * @brief Fill the txe of an emulated long CTS read
 */
static void efa_proto_proto_longcts_rtr_fill_txe(struct efa_proto_ope *txe,
						 struct efa_proto_ep *ep,
						 struct efa_proto_peer *peer,
						 const struct fi_msg *msg,
						 uint32_t op, uint64_t fi_flags,
						 uint32_t internal_flags)
{
	efa_proto_txe_construct_common(txe, ep, peer, msg, op, fi_flags,
				     internal_flags);
	memset(&efa_proto_longcts_rtr_txe(txe)->receiver, 0,
	       sizeof(struct efa_proto_ope_receiver));
}

struct efa_proto_protocol efa_proto_protocol_longcts_rtr = {
	.name = "longcts_rtr",
	.fill_txe = &efa_proto_proto_longcts_rtr_fill_txe,
	.release_txe_on_error = true,
	.receiver_type = EFA_PROTO_TXE,
	.can_use_protocol = &efa_proto_proto_longcts_rtr_can_use,
	.construct_tx_pkes = &efa_proto_proto_longcts_rtr_construct_tx_pkes,
	.post_continuation = &efa_proto_proto_longcts_rtr_post_continuation,
	.handle_txe_pke = &efa_proto_proto_longcts_rtr_handle_txe_pke,
	.handle_rxe_pke = &efa_proto_proto_longcts_rtr_handle_rxe_pke,
	.req_pkt_type = EFA_PROTO_LONGCTS_RTR_PKT,
	.req_pkt_type_dc = EFA_PROTO_LONGCTS_RTR_PKT,
	.handle_tx_pkes_posted = &efa_proto_proto_handle_tx_pkes_posted_no_op,
};
