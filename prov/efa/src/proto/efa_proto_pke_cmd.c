/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "efa.h"
#include "efa_av.h"
#include "efa_cntr.h"
#include "efa_proto_mr.h"
#include "efa_proto_msg_fiops.h"
#include "efa_proto_pke_cmd.h"
#include "efa_proto_pke_rtm.h"
#include "efa_proto_pke_rtw.h"
#include "efa_proto_iface.h"
#include "protocols/efa_proto_eager.h"
#include "protocols/efa_proto_eager_write.h"
#include "protocols/efa_proto_medium.h"
#include "protocols/efa_proto_runtread.h"
#include "protocols/efa_proto_longread_write.h"
#include "protocols/efa_proto_longcts_write.h"
#include "protocols/efa_proto_short_rtr.h"
#include "protocols/efa_proto_longcts_rtr.h"
#include "efa_proto_pke_rtr.h"
#include "efa_proto_pke_rta.h"
#include "efa_proto_pke_utils.h"
#include "efa_proto_pke_nonreq.h"
#include "efa_proto_pke_req.h"
#include "efa_proto_tracepoint.h"
#include "protocols/efa_proto_longcts.h"
#include "protocols/efa_proto_longread.h"
#include "protocols/efa_proto_atomic.h"

/* Handshake wait timeout in microseconds */
#define EFA_PROTO_HANDSHAKE_WAIT_TIMEOUT 1000000

/**
 * @brief handle the event that data has been copied to the user buffer
 *
 * This function will increase the "bytes_copied" counter by "payload_size".
 * It will release the RX packet entry.
 * If all data has been copied, it will call ope's handle to handle
 * recv complete event.
 *
 * @param[in,out]	pkt_entry	packet entry
 */
void efa_proto_pke_handle_data_copied(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_recv_progress *receiver;
	struct efa_proto_ope *ope;
	struct efa_proto_ep *ep;

	ope = pkt_entry->ope;
	assert(ope);
	ep = pkt_entry->ep;
	assert(ep);

	receiver = efa_proto_ope_recv_progress(ope);
	receiver->bytes_copied += pkt_entry->payload_size;
	efa_proto_tracepoint(rx_pke_proc_matched_msg_end, (size_t) pkt_entry, pkt_entry->payload_size, ope->msg_id, (size_t) ope->cq_entry.op_context, ope->total_len);
	efa_proto_pke_release_rx(pkt_entry);

	if (ope->type == EFA_PROTO_TXE && ope->state == EFA_PROTO_OPE_ERR) {
		efa_proto_txe_release_error_if_drained(ope);
		return;
	}

	if (ope->total_len == receiver->bytes_copied) {
		if (receiver->cuda_copy_method ==
		    EFA_PROTO_CUDA_COPY_BLOCKING) {
			assert(ep->blocking_copy_rxe_num > 0);
			receiver->cuda_copy_method =
				EFA_PROTO_CUDA_COPY_UNSPEC;
			ep->blocking_copy_rxe_num -= 1;
		}

		efa_proto_ope_handle_recv_completed(ope);
	}
}

static bool efa_proto_pke_finish_cts_post_error(struct efa_proto_pke *pkt_entry) {
	struct efa_proto_ope *ope = pkt_entry->ope;

	if (!ope || ope->type != EFA_PROTO_RXE ||
	    !efa_proto_rxe_cts_post_err(ope))
		return false;

	efa_proto_pke_release_tx(pkt_entry);
	efa_proto_rxe_finish_cts_post_error(ope);
	return true;
}

/**
 * @brief handle the a packet that encountered error completion while sending
 *
 * Depend on the packet type and error type, the error are handled differently.
 *
 * If the packet is associated with an user initialized TX operation:
 * (TX means send,read or write; such packets include all REQ packets and DATA):
 *
 *    If the error is Receiver Not Ready (RNR). there are two cases:
 *
 *         If user wants to manager RNR by itself (FI_RM_DISABLED),
 *         an error CQ entry will be written.
 *
 *         Otherwise, the packet will be queued and resent by progress engine.
 *
 *    For other type of error, an error CQ entry is written.
 *
 * If the packet is associated with an user initialized recv operiaton,
 * (such packets include EOR, CTS):
 *
 *      If the error is RNR, the packet is queued and resent by progress
 *      engine. No CQ entry is written.
 *
 *      For other types of error, an error CQ entry is written.
 *
 * If the packet is not associated with a user operation (such packet include
 * HANDSHAKE):
 *
 *      If the error is RNR, the packet is queued and resent by progress engine.
 *
 *      For other types of error, an error EQ entry is written.
 *
 * @param[in]	pkt_entry	pkt entry
 * @param[in]	prov_errno	provider specific error code
 */
void efa_proto_pke_handle_tx_error(struct efa_proto_pke *pkt_entry, int prov_errno)
{
	struct efa_proto_ope *txe;
	struct efa_proto_ep *ep;

	int err = to_fi_errno(prov_errno);

	assert(pkt_entry->alloc_type == EFA_PROTO_PKE_FROM_EFA_TX_POOL);

	ep = pkt_entry->ep;
	efa_proto_ep_record_tx_op_completed(ep, pkt_entry);

	if (efa_proto_pke_finish_cts_post_error(pkt_entry))
		return;

	if ((pkt_entry->flags & EFA_PROTO_PKE_LOCAL_READ) &&
	    efa_proto_pke_drain_failed_cts_read(pkt_entry->ope)) {
		efa_proto_pke_release_tx(pkt_entry);
		return;
	}

	if (!pkt_entry->peer) {
		/*
		 * If peer is NULL, it means the peer has been removed from AV.
		 * In this case, ignore this error completion.
		 */
		EFA_WARN(FI_LOG_CQ,
			 "ignoring send error completion of a packet to a removed peer: pkt type %d, %s (%d)\n",
			 efa_proto_pkt_type_of(pkt_entry),
			 efa_strerror(prov_errno), prov_errno);
		efa_proto_pke_release_tx(pkt_entry);
		return;
	}

	efa_proto_pke_assert_ope_valid(pkt_entry);

	EFA_DBG(FI_LOG_CQ,
		"Packet send error: pkt type %d, ope type %d, ope id %u: %s (%d)\n",
		efa_proto_pkt_type_of(pkt_entry), pkt_entry->ope->type,
		efa_proto_ope_get_ope_id(pkt_entry->ope),
		efa_strerror(prov_errno), prov_errno);

	switch ((enum efa_proto_ope_type) pkt_entry->ope->type) {
	case EFA_PROTO_TXE:
		txe = pkt_entry->ope;
		if (efa_proto_pkt_type_of(pkt_entry) == EFA_PROTO_HANDSHAKE_PKT) {
			switch (prov_errno) {
				case EFA_IO_COMP_STATUS_REMOTE_ERROR_RNR:
					/**
					 * handshake should always be queued for RNR
					 */
					assert(!(pkt_entry->peer->flags & EFA_PROTO_PEER_HANDSHAKE_QUEUED));
					pkt_entry->peer->flags |= EFA_PROTO_PEER_HANDSHAKE_QUEUED;
					dlist_insert_tail(&pkt_entry->peer->handshake_queued_entry,
						  &ep->handshake_queued_peer_list);
					efa_proto_ep_enqueue_progress_list(ep);
					break;
				case EFA_IO_COMP_STATUS_REMOTE_ERROR_BAD_DEST_QPN: /* fall through */
				case FI_EFA_ERR_ESTABLISHED_RECV_UNRESP: /* fall through */
				case FI_EFA_ERR_UNESTABLISHED_RECV_UNRESP: /* fall through */
				case EFA_IO_COMP_STATUS_REMOTE_ERROR_ABORT: /* fall through */
				case EFA_IO_COMP_STATUS_LOCAL_ERROR_UNRESP_REMOTE: /* fall through */
				case EFA_IO_COMP_STATUS_LOCAL_ERROR_UNREACH_REMOTE:
					/**
					 * This means the peer has been destroyed. Which is normal, as peer does not
					 * always need a handshake packet to perform its duty. (For example,
					 * if a peer just want to sent 1 message to the ep, it does not need
					 * handshake.) In this case, it is safe to ignore this error
					 * completion. In all other cases, we write an eq entry because
					 * there is no application operation associated with handshake.
					 */
					break;
				default:
				{
					EFA_PROTO_GET_EP_ADDR_STR(ep, ep_addr_str);
					EFA_PROTO_GET_PEER_ADDR_STR(ep, pkt_entry->peer, peer_addr_str);
					EFA_WARN(FI_LOG_CQ,
						"While sending a handshake packet, an error occurred."
						"  Our address: %s, peer address: %s\n",
					ep_addr_str, peer_addr_str);
					efa_base_ep_write_eq_error(&ep->base_ep, err, prov_errno);
					break;
				}
			}
			efa_proto_pke_release_tx(pkt_entry);
			efa_proto_txe_release(txe);

			break;
		}

		if (prov_errno == EFA_IO_COMP_STATUS_REMOTE_ERROR_RNR) {
			if (efa_proto_pkt_type_of(pkt_entry) == EFA_PROTO_PEER_ERROR_PKT) {
				/*
				 * Always notify the receiver so it can mark the msg_id as complete,
				 * regardless of the resource-management mode.
				 */
				efa_proto_ep_queue_rnr_pkt(ep, pkt_entry);
			} else if (ep->handle_resource_management == FI_RM_DISABLED) {
				bool peer_abort_owns_txe = efa_proto_txe_handle_error(txe, err, prov_errno);;

				/*
				 * Write an error to the application for RNR when resource
				 * management is disabled.
				 *
				 * Note that a txe might send multiple packets, therefore
				 * might encounter RNR from device multiple times, but it
				 * should only write cq err entry once
				 */
				efa_proto_pke_release_tx(pkt_entry);
				if (!peer_abort_owns_txe && !txe->efa_outstanding_tx_ops)
					efa_proto_txe_release(txe);
			} else if (txe->state == EFA_PROTO_OPE_ERR ||
				   !efa_proto_mr_gen_check_ope(txe)) {
				/*
				 * The txe already errored or its source MR was
				 * closed, so a repost can never succeed. Take the
				 * MR abort path instead of requeueing.
				 */
				efa_proto_pke_release_tx(pkt_entry);
				if (!efa_proto_txe_handle_error(txe, FI_ECANCELED,
							      FI_EFA_ERR_PEER_ABORTED))
					efa_proto_txe_release_error_if_drained(txe);
			} else {
				/*
				 * This packet is associated with a send operation, (such
				 * packets include all REQ, DATA) thus shoud be queued for RNR
				 * only if application wants EFA to manager resource.
				 */
				efa_proto_ep_queue_rnr_pkt(ep, pkt_entry);
			}
		} else {
			/*
			 * The handler reports whether peer-abort cleanup owns
			 * the TXE lifetime after this call.
			 */
			bool release_atomic_txe =
				(txe->proto == &efa_proto_atomic);
			bool peer_abort_owns_txe = efa_proto_txe_handle_error(txe, err, prov_errno);

			efa_proto_pke_release_tx(pkt_entry);
			/*
			 * The success-completion callback is not invoked for
			 * error CQEs. Release an atomic request's only WR, or
			 * let an opted-in protocol release its drained TXE.
			 */
			if (!peer_abort_owns_txe && release_atomic_txe) {
				assert(txe->efa_outstanding_tx_ops == 0);
				efa_proto_txe_release(txe);
			} else if (!peer_abort_owns_txe)
				efa_proto_txe_release_error_if_drained(txe);
		}
		break;
	case EFA_PROTO_RXE:
		if (prov_errno == EFA_IO_COMP_STATUS_REMOTE_ERROR_RNR) {
			/*
			 * This packet is associated with a recv operation, (such packets
			 * include CTS and EOR, and PEER_ERROR_PKT) thus should always be
			 * queued for RNR. This is regardless of the value of
			 * ep->handle_resource_management, because resource management is
			 * only applied to send operation.
			 */
			efa_proto_ep_queue_rnr_pkt(ep, pkt_entry);
		} else if (pkt_entry->ope->internal_flags &
			   EFA_PROTO_OPE_PEER_ABORT_PENDING) {
			struct efa_proto_ope *rxe = pkt_entry->ope;
			/*
			 * The rxe is already peer-aborted. This failing
			 * packet is a sibling READ WR or the PEER_ERROR_PKT
			 * itself failing async; mark/emit already ran (and
			 * are idempotent), so just release the packet and let
			 * the drain helper free the rxe once all its WRs
			 * drain. The pkt-type check only selects whether to
			 * warn about the PEER_ERROR_PKT's own async failure.
			 */
			if (efa_proto_pkt_type_of(pkt_entry) ==
			    EFA_PROTO_PEER_ERROR_PKT) {
				EFA_WARN(FI_LOG_CQ,
					 "PEER_ERROR_PKT TX failed asynchronously "
					 "prov_errno=%d (%s); deferring rxe release "
					 "to drain. Sender's txe will leak.\n",
					 prov_errno, efa_strerror(prov_errno));
			}
			efa_proto_pke_release_tx(pkt_entry);
			efa_proto_rxe_release_peer_abort_if_drained(rxe);
		} else if (efa_proto_pkt_is_rxe_remote_read(pkt_entry) &&
			   efa_proto_prov_errno_is_peer_abort(prov_errno) &&
			   efa_proto_rxe_mark_peer_aborted_if_needed(pkt_entry->ope,
							 prov_errno)) {
			struct efa_proto_ope *rxe = pkt_entry->ope;
			/*
			 * First peer-abort failure on this rxe: receiver-side
			 * RDMA READ (LONGREAD/RUNTREAD) failed because the peer
			 * withdrew mid-protocol. The mark accepted the rxe, so
			 * notify the sender so it can reap its txe. A declined
			 * mark falls through to the ordinary error path below.
			 */
			efa_proto_rxe_emit_peer_error(rxe, prov_errno);
			efa_proto_pke_release_tx(pkt_entry);
			efa_proto_rxe_release_peer_abort_if_drained(rxe);
		} else {
			struct efa_proto_ope *rxe = pkt_entry->ope;
			int pkt_type = efa_proto_pkt_type_of(pkt_entry);
			bool release_atomic_response =
				efa_proto_ope_is_internal_atomic_response(rxe, pkt_type);

			efa_proto_rxe_handle_error(rxe, err, prov_errno);
			efa_proto_pke_release_tx(pkt_entry);
			if (release_atomic_response) {
				assert(rxe->efa_outstanding_tx_ops == 0);
				efa_proto_rxe_release(rxe);
			} else
				efa_proto_rxe_release_control_error_if_drained(rxe, pkt_type);
		}
		break;
	default:
		EFA_WARN(FI_LOG_CQ, "Unknown x_entry type: %d\n", pkt_entry->ope->type);
		assert(0 && "unknown x_entry state");
		efa_base_ep_write_eq_error(&ep->base_ep, err, prov_errno);
		efa_proto_pke_release_tx(pkt_entry);
		break;
	}
}

/**
 * @brief handle the event that a send request has been completed
 *
 * send completion means that EFA device has acknowledge that data has been
 * sent, therefore buffer can be safely reused.
 *
 * This function calls the packet's send completion handler, which releases
 * the packet entry.
 *
 * @param[in,out]	pkt_entry	packet entry
 */
void efa_proto_pke_handle_send_completion(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ep *ep;

	ep = pkt_entry->ep;

	efa_proto_ep_record_tx_op_completed(ep, pkt_entry);
	/*
	 * For a send completion, pkt_entry->peer can be NULL in 3 situations:
	 * 1. the pkt_entry is used for a local read operation
	 * 2. a new peer with same gid+qpn was inserted to av, thus the peer was removed from AV.
	 * 3. application removed the peer's address from av.
	 * In 1, we should proceed. For 2 and 3, the send completion should be ignored.
	 */
	if (!pkt_entry->peer &&
	    !(pkt_entry->flags & EFA_PROTO_PKE_LOCAL_READ)) {
		EFA_WARN(FI_LOG_CQ, "ignoring send completion of a packet to a removed peer.\n");
		efa_proto_pke_release_tx(pkt_entry);
		return;
	}

	if (OFI_UNLIKELY(pkt_entry->flags & EFA_PROTO_PKE_RNR_RETRANSMIT) &&
	    pkt_entry->peer)
		efa_proto_pke_reset_rnr_backoff(pkt_entry);

	/* Unless a pkt entry is from a removed peer (ope is already released), its ope must be valid */
	efa_proto_pke_assert_ope_valid(pkt_entry);

	if (efa_proto_pke_finish_cts_post_error(pkt_entry))
		return;

	if (pkt_entry->ope->type == EFA_PROTO_TXE &&
	    efa_proto_txe_releases_on_error(pkt_entry->ope)) {
		struct efa_proto_ope *txe = pkt_entry->ope;

		efa_proto_pke_release_tx(pkt_entry);
		efa_proto_txe_release_error_if_drained(txe);
		return;
	}

	assert(pkt_entry->handle_pke);
	pkt_entry->handle_pke(pkt_entry);
}

/**
 * @brief handle the a packet that encountered error completion while receiving
 *
 * This function will write error cq or eq entry, then release the packet entry.
 *
 * @param[in]	pkt_entry	pkt entry
 * @param[in]	prov_errno	provider specific error code
 */
void efa_proto_pke_handle_rx_error(struct efa_proto_pke *pkt_entry, int prov_errno)
{
	struct efa_proto_ep *ep;
	int err = to_fi_errno(prov_errno);

	ep = pkt_entry->ep;
	/*
	 * we should still decrement the efa_rx_pkts_posted
	 * when getting a failed rx completion.
	 */
	assert(ep->efa_rx_pkts_posted > 0);
	ep->efa_rx_pkts_posted--;

	EFA_DBG(FI_LOG_CQ, "Packet receive error: %s (%d)\n",
	        efa_strerror(prov_errno), prov_errno);

	/*
	 * pkes posted by efa_proto_ep_bulk_post_internal_rx_pkts
	 * are not associated with ope before being progressed
	 */
	if (!pkt_entry->ope) {
		char ep_addr_str[OFI_ADDRSTRLEN];
		size_t buflen=0;

		memset(&ep_addr_str, 0, sizeof(ep_addr_str));
		buflen = sizeof(ep_addr_str);
		efa_base_ep_raw_addr_str(&ep->base_ep, ep_addr_str, &buflen);
		EFA_WARN(FI_LOG_CQ,
			"Packet receive error from non TX/RX packet.  Our address: %s\n",
			ep_addr_str);

		efa_base_ep_write_eq_error(&ep->base_ep, err, prov_errno);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	efa_proto_pke_assert_ope_valid(pkt_entry);
	if (pkt_entry->ope->type == EFA_PROTO_TXE) {
		efa_proto_txe_handle_error(pkt_entry->ope, err, prov_errno);
	} else if (pkt_entry->ope->type == EFA_PROTO_RXE) {
		efa_proto_rxe_handle_error(pkt_entry->ope, err, prov_errno);
	} else {
		EFA_WARN(FI_LOG_CQ, "unknown RDM operation entry type encountered: %d\n",
			pkt_entry->ope->type);
		assert(0 && "unknown x_entry state");
		efa_base_ep_write_eq_error(&ep->base_ep, err, prov_errno);
	}

	efa_proto_pke_release_rx(pkt_entry);
}

/**
 * @brief process a received packet
 *
 * @param[in]	pkt_entry	received packet entry
 */
void efa_proto_pke_proc_received(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ep *ep;
	struct efa_proto_base_hdr *base_hdr;
	size_t payload_offset;

	ep = pkt_entry->ep;
	assert(ep);
	base_hdr = efa_proto_pke_get_base_hdr(pkt_entry);
	if (efa_proto_pkt_type_contains_data(base_hdr->type)) {
		payload_offset = efa_proto_pke_get_payload_offset(pkt_entry);
		pkt_entry->payload = pkt_entry->wiredata + payload_offset;
		pkt_entry->payload_size = pkt_entry->pkt_size - payload_offset;
	}

	switch (base_hdr->type) {
	case EFA_PROTO_RETIRED_RTS_PKT:
		EFA_WARN(FI_LOG_CQ,
			"Received a RTS packet, which has been retired since protocol version 4\n");
		assert(0 && "deprecated RTS pakcet received");
		efa_base_ep_write_eq_error(&ep->base_ep, FI_EIO, FI_EFA_ERR_DEPRECATED_PKT_TYPE);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	case EFA_PROTO_RETIRED_CONNACK_PKT:
		EFA_WARN(FI_LOG_CQ,
			"Received a CONNACK packet, which has been retired since protocol version 4\n");
		assert(0 && "deprecated CONNACK pakcet received");
		efa_base_ep_write_eq_error(&ep->base_ep, FI_EIO, FI_EFA_ERR_DEPRECATED_PKT_TYPE);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	case EFA_PROTO_EOR_PKT:
		efa_proto_handle_eor_recv(pkt_entry);
		return;
	case EFA_PROTO_HANDSHAKE_PKT:
		efa_proto_pke_handle_handshake_recv(pkt_entry);
		return;
	case EFA_PROTO_CTS_PKT:
		efa_proto_longcts_handle_cts_recv(pkt_entry);
		return;
	case EFA_PROTO_CTSDATA_PKT:
		efa_proto_longcts_handle_ctsdata_recv(pkt_entry);
		return;
	case EFA_PROTO_READRSP_PKT:
		efa_proto_pke_handle_readrsp_recv(pkt_entry);
		return;
	case EFA_PROTO_ATOMRSP_PKT:
		efa_proto_pke_handle_atomrsp_recv(pkt_entry);
		return;
	case EFA_PROTO_RECEIPT_PKT:
		efa_proto_handle_receipt_recv(pkt_entry);
		return;
	case EFA_PROTO_EAGER_MSGRTM_PKT:
	case EFA_PROTO_EAGER_TAGRTM_PKT:
	case EFA_PROTO_DC_EAGER_MSGRTM_PKT:
	case EFA_PROTO_DC_EAGER_TAGRTM_PKT:
		efa_proto_pke_handle_rtm_recv(pkt_entry, &efa_proto_eager);
		return;
	case EFA_PROTO_MEDIUM_MSGRTM_PKT:
	case EFA_PROTO_MEDIUM_TAGRTM_PKT:
	case EFA_PROTO_DC_MEDIUM_MSGRTM_PKT:
	case EFA_PROTO_DC_MEDIUM_TAGRTM_PKT:
		efa_proto_pke_handle_mulreq_rtm_recv(pkt_entry,
						  &efa_proto_medium);
		return;
	case EFA_PROTO_LONGCTS_MSGRTM_PKT:
	case EFA_PROTO_LONGCTS_TAGRTM_PKT:
	case EFA_PROTO_DC_LONGCTS_MSGRTM_PKT:
	case EFA_PROTO_DC_LONGCTS_TAGRTM_PKT:
		efa_proto_pke_handle_rtm_recv(pkt_entry,
					    &efa_proto_longcts);
		return;
	case EFA_PROTO_LONGREAD_MSGRTM_PKT:
	case EFA_PROTO_LONGREAD_TAGRTM_PKT:
		efa_proto_pke_handle_rtm_recv(pkt_entry,
					    &efa_proto_longread);
		return;
	case EFA_PROTO_RUNTREAD_MSGRTM_PKT:
	case EFA_PROTO_RUNTREAD_TAGRTM_PKT:
		efa_proto_pke_handle_mulreq_rtm_recv(pkt_entry,
						  &efa_proto_runtread);
		return;
	case EFA_PROTO_WRITE_RTA_PKT:
		efa_proto_pke_handle_rta_recv(pkt_entry, &efa_proto_pke_proc_write_rta);
		return;
	case EFA_PROTO_DC_WRITE_RTA_PKT:
		efa_proto_pke_handle_rta_recv(pkt_entry, &efa_proto_pke_proc_dc_write_rta);
		return;
	case EFA_PROTO_FETCH_RTA_PKT:
		efa_proto_pke_handle_rta_recv(pkt_entry, &efa_proto_pke_proc_fetch_rta);
		return;
	case EFA_PROTO_COMPARE_RTA_PKT:
		efa_proto_pke_handle_rta_recv(pkt_entry, &efa_proto_pke_proc_compare_rta);
		return;
	case EFA_PROTO_EAGER_RTW_PKT:
		efa_proto_eager_write_handle_rtw_recv(pkt_entry);
		return;
	case EFA_PROTO_LONGCTS_RTW_PKT:
	case EFA_PROTO_DC_LONGCTS_RTW_PKT:
		efa_proto_longcts_write_handle_rtw_recv(pkt_entry);
		return;
	case EFA_PROTO_LONGREAD_RTW_PKT:
		efa_proto_longread_write_handle_rtw_recv(pkt_entry);
		return;
	case EFA_PROTO_SHORT_RTR_PKT:
		efa_proto_pke_handle_rtr_recv(pkt_entry, &efa_proto_short_rtr);
		return;
	case EFA_PROTO_LONGCTS_RTR_PKT:
		efa_proto_pke_handle_rtr_recv(pkt_entry,
					      &efa_proto_longcts_rtr);
		return;
	case EFA_PROTO_DC_EAGER_RTW_PKT:
		efa_proto_eager_write_handle_dc_rtw_recv(pkt_entry);
		return;
	case EFA_PROTO_READ_NACK_PKT:
		efa_proto_pke_handle_read_nack_recv(pkt_entry);
		return;
	case EFA_PROTO_PEER_ERROR_PKT:
		efa_proto_pke_handle_peer_error_recv(pkt_entry);
		return;
	default:
		EFA_WARN(FI_LOG_CQ,
			"invalid control pkt type %d\n",
			efa_proto_pke_get_base_hdr(pkt_entry)->type);
		assert(0 && "invalid control pkt type");
		efa_base_ep_write_eq_error(&ep->base_ep, FI_EIO, FI_EFA_ERR_INVALID_PKT_TYPE);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}
}
