/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "efa.h"
#include "efa_av.h"
#include "efa_proto_av.h"
#include "efa_proto_pkt_type.h"
#include "efa_proto_pke_rtm.h"
#include "efa_proto_pke_utils.h"
#include "efa_proto_pke_req.h"
#include "efa_proto_pke_rtm.h"

/**
 * @brief initialize a rdm peer
 *
 * @param[in,out]	peer	rdm peer
 * @param[in]		ep	rdm endpoint
 * @param[in]		av_entry	efa_proto_av_entry backing the peer
 * @relates efa_proto_peer
 */
int efa_proto_peer_construct(struct efa_proto_peer *peer, struct efa_proto_ep *ep, struct efa_proto_av_entry *av_entry)
{
	int ret;
	memset(peer, 0, sizeof(struct efa_proto_peer));

	peer->ep = ep;
	peer->ah = av_entry->efa_av_entry.ah;
	peer->qpn = efa_av_entry_ep_addr(&av_entry->efa_av_entry)->qpn;
	peer->qkey = efa_av_entry_ep_addr(&av_entry->efa_av_entry)->qkey;
	/* The peer is not reachable by other threads yet */
	assert((av_entry->efa_av_entry.fi_addr == FI_ADDR_NOTAVAIL) !=
	       (av_entry->implicit_fi_addr == FI_ADDR_NOTAVAIL));
	peer->fi_addr = av_entry->efa_av_entry.fi_addr;
	peer->implicit_fi_addr = av_entry->implicit_fi_addr;
	peer->is_self = efa_is_same_addr(&ep->base_ep.src_addr, efa_av_entry_ep_addr(&av_entry->efa_av_entry));
	peer->host_id = peer->is_self ? ep->base_ep.domain->host_id : 0;	/* Peer host id is exchanged via handshake */
	peer->num_runt_bytes_in_flight = 0;
	/*
	 * Default to true to stay consistent with legacy peers that do not
	 * send EFA_PROTO_HANDSHAKE_HMEM_P2P_HDR, and to always assume the
	 * performant RDMA path by default. This avoids accidentally
	 * disabling the performant code path for future peers. Only
	 * overridden to false when the peer explicitly advertises
	 * p2p_supported=0.
	 */
	peer->p2p_supported = true;
	/* allocate the robuf circular queue from the pre-allocated buffer pool */
	ret = efa_recvwin_buf_alloc(&peer->robuf, efa_env.recvwin_size, true, ep->peer_robuf_pool);
	if (OFI_UNLIKELY(ret == -FI_ENOMEM)) {
		/* ran out of memory while creating the peer reorder buffer */
		EFA_WARN(FI_LOG_EP_CTRL, "Unable to allocate peer->robuf\n");
		return -FI_ENOMEM;
	}
	dlist_init(&peer->outstanding_tx_pkts);
	dlist_init(&peer->txe_list);
	dlist_init(&peer->rxe_list);
	dlist_init(&peer->overflow_pke_list);

	if (av_entry->shm_fi_addr != FI_ADDR_NOTAVAIL) {
		peer->is_local = 1;
	}

	efa_proto_rxe_map_construct(&peer->rxe_map);
	return 0;
}

/**
 * @brief release out-of-order packet entries still queued in a peer's reorder window
 *
 * The in-order drain stops at the first gap, so packets buffered past a gap
 * that never fills are left in the window. Release them so their pool has no
 * outstanding entries when it is destroyed at endpoint teardown.
 *
 * Only packets the window owns are released. When FI_EFA_RX_COPY_OOO is set an
 * out-of-order packet is cloned from the OOO pool and owned by the window. When
 * it is unset the slot holds a borrowed rx packet that the rx path releases, so
 * freeing it here would double free. Each released slot is cleared, so repeated
 * calls are safe.
 *
 * @param[in,out]	peer	rdm peer whose reorder window to drain
 * @relates efa_proto_peer
 */
void efa_proto_peer_release_pending_items_in_robuf(struct efa_proto_peer *peer)
{
	struct recvwin_cirq *pending = peer->robuf.pending;
	struct efa_proto_pke **slot;
	size_t i;

	if (!pending)
		return;

	for (i = 0; i < pending->size; i++) {
		slot = &pending->buf[i];
		if (*slot && !efa_proto_peer_slot_is_processed(*slot) &&
		    (*slot)->alloc_type == EFA_PROTO_PKE_FROM_OOO_POOL) {
			efa_proto_pke_release_rx_list(*slot);
			*slot = NULL;
		}
	}
}

/**
 * @brief clear resources accociated with a peer
 *
 * release reorder buffer, txe list and rxe list of a peer
 *
 * @param[in,out]	peer 	rdm peer
 * @relates efa_proto_peer
 */
void efa_proto_peer_destruct(struct efa_proto_peer *peer, struct efa_proto_ep *ep)
{
	struct dlist_entry *tmp;
	struct efa_proto_ope *txe;
	struct efa_proto_ope *rxe;
	struct efa_proto_rxe_msg *msg_rxe;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_peer_overflow_pke_list_entry *overflow_pke_list_entry;

	if (peer->robuf.pending) {
		efa_proto_peer_release_pending_items_in_robuf(peer);
		efa_recvwin_free(&peer->robuf, true);
	}

	if (!ep) {
		/* ep is NULL means the endpoint has been closed.
		 * In this case there is no need to proceed because
		 * all the txe, rxe, pkt_entry has been released.
		 */
		return;
	}

	/* we cannot release outstanding TX packets because device
	 * will report completion of these packets later. Setting
	 * pkt_entry->peer to NULL so the completion will be ignored.
	 * pkt_entry->ope is also set to NULL because the txe will be
	 * released below via peer->txe_list, and the completion handler
	 * must not dereference a freed ope.
	 * For packets pending RNR retransmit, clear the flag before nulling
	 * the peer so a later (ignored) completion does not try to reset
	 * backoff on a freed peer. Do NOT touch the RNR queued-packet
	 * counters here: a packet sitting in outstanding_tx_pkts has already
	 * been reposted out of the RNR queue by efa_proto_ep_post_queued_pkts(),
	 * which decremented the counters, so decrementing again would double
	 * count. Packets still in an ope's queued_pkts list are accounted for
	 * when those opes are released below (efa_proto_pke_release_tx()).
	 */
	dlist_foreach_container(&peer->outstanding_tx_pkts,
				struct efa_proto_pke,
				pkt_entry, entry) {
		pkt_entry->flags &= ~EFA_PROTO_PKE_RNR_RETRANSMIT;
		pkt_entry->peer = NULL;
		pkt_entry->ope = NULL;
	}

	dlist_foreach_container_safe(&peer->overflow_pke_list,
				     struct efa_proto_peer_overflow_pke_list_entry,
				     overflow_pke_list_entry, entry, tmp) {
		dlist_remove(&overflow_pke_list_entry->entry);
		efa_proto_pke_release_rx_list(overflow_pke_list_entry->pkt_entry);
		ofi_buf_free(overflow_pke_list_entry);
	}

	dlist_foreach_container_safe(&peer->txe_list,
				     struct efa_proto_ope,
				     txe, peer_entry, tmp) {
		efa_proto_txe_release(txe);
	}

	dlist_foreach_container_safe(&peer->rxe_list,
				     struct efa_proto_ope,
				     rxe, peer_entry, tmp) {
		/* An unexpected rxe still owns the packets it was queued with,
		 * and nothing else releases them once the peer is gone.
		 * efa_proto_rxe_release() then unlinks its util_srx entry.
		 *
		 * This only does work for fi_av_remove. At endpoint close
		 * every rxe is gone from peer->rxe_list before any peer is
		 * destroyed, so the debug rx_pkt_list sweep and this loop
		 * never release the same packet:
		 * 1. efa_proto_ep_close releases the non-UNEXP rxes, and
		 *    util_srx_close discards the UNEXP ones through
		 *    efa_proto_srx_discard, which releases unexp_pkt.
		 * 2. efa_proto_ep_destroy_buffer_pools sweeps rx_pkt_list
		 *    (debug only), then releases every rxe left on ope_list.
		 * 3. Only then does it destroy the peers.
		 * Only a message rxe is unexpected. */
		if (rxe->state == EFA_PROTO_RXE_UNEXP) {
			msg_rxe = efa_proto_rxe_msg(rxe);
			if (msg_rxe->unexp_pkt) {
				efa_proto_pke_release_rx_list(
					msg_rxe->unexp_pkt);
				msg_rxe->unexp_pkt = NULL;
			}
		}
		efa_proto_rxe_release(rxe);
	}

	if (peer->flags & EFA_PROTO_PEER_HANDSHAKE_QUEUED)
		dlist_remove(&peer->handshake_queued_entry);

	if (peer->flags & EFA_PROTO_PEER_IN_BACKOFF)
		dlist_remove(&peer->rnr_backoff_entry);

#ifdef ENABLE_EFA_POISONING
	efa_proto_poison_mem_region(peer, sizeof(struct efa_proto_peer));
#endif
}

/**
 * @brief run incoming packet_entry through reorder buffer
 * queue the packet entry if msg_id is larger than expected.
 * On error, write an EQ error entry; the caller releases the packet entry.
 *
 * @param[in]		peer		peer
 * @param[in]		ep		endpoint
 * @param[in,out]	pkt_entry	packet entry; consumed when queued, otherwise left for the caller to release
 * @returns
 * 0 if `msg_id` of `pkt_entry` matches expected msg_id.
 * 1 if `msg_id` of `pkt_entry` is larger than expected, and the packet entry is queued successfully
 * -FI_EALREADY if `msg_id` of `pkt_entry` is smaller than expected.
 * -FI_ENOMEM if queuing the out-of-order packet entry failed due to allocation failure.
 */
int efa_proto_peer_reorder_msg(struct efa_proto_peer *peer, struct efa_proto_ep *ep,
			     struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_robuf *robuf;
	struct efa_proto_rtm_base_hdr *rtm_hdr;
	struct efa_proto_pke *ooo_entry;
	uint32_t msg_id;
	int ret;

	assert(efa_proto_pke_get_base_hdr(pkt_entry)->type >= EFA_PROTO_REQ_PKT_BEGIN);

	rtm_hdr = (struct efa_proto_rtm_base_hdr *)pkt_entry->wiredata;
	if (rtm_hdr->flags & EFA_PROTO_REQ_READ_NACK) {
		/* This is the long CTS RTM packet sent after the long read
		 * protocol failed. The message ID was reordered and processed
		 * when the long read RTM packet was processed. So we don't need
		 * to reorder here again
		 */
		return 0;
	}

	msg_id = efa_proto_pke_get_rtm_msg_id(pkt_entry);
	robuf = &peer->robuf;
#if ENABLE_DEBUG
	if (msg_id != ofi_recvwin_next_exp_id(robuf))
		EFA_DBG(FI_LOG_EP_CTRL,
		       "msg OOO msg_id: %" PRIu32 " expected: %"
		       PRIu32 "\n", msg_id,
		       ofi_recvwin_next_exp_id(robuf));
#endif
	if (ofi_recvwin_is_exp(robuf, msg_id))
		return 0;
	else if (!ofi_recvwin_id_valid(robuf, msg_id)) {
		if (ofi_recvwin_id_processed(robuf, msg_id)) {
			EFA_WARN(FI_LOG_EP_CTRL,
			       "Error: message id has already been processed. received: %" PRIu32 " expected: %"
			       PRIu32 "\n", msg_id, ofi_recvwin_next_exp_id(robuf));

#if ENABLE_DEBUG
			/* Print debug info on duplicate message */
			EFA_WARN(FI_LOG_EP_CTRL,
			         "  pkt_entry=%p gen=%u\n"
			         "  Debug info history:\n",
			         pkt_entry, pkt_entry->gen);
			efa_proto_pke_print_debug_info(pkt_entry);
#endif
			efa_base_ep_write_eq_error(&ep->base_ep, -FI_EALREADY, FI_EFA_ERR_PKT_ALREADY_PROCESSED);
			ret = -FI_EALREADY;
			goto out;
		} else {
			/* Current receive window size is too small to hold incoming messages.
			 * Store the overflow messages in a double linked list, and move it
			 * back to receive window later.
			 */
			struct efa_proto_peer_overflow_pke_list_entry *overflow_pke_list_entry;

			overflow_pke_list_entry = ofi_buf_alloc(ep->overflow_pke_pool);
			if (OFI_UNLIKELY(!overflow_pke_list_entry)) {
				EFA_WARN(FI_LOG_EP_CTRL, "Unable to allocate an overflow_pke_list_entry.\n");
				efa_base_ep_write_eq_error(&ep->base_ep, FI_ENOBUFS, FI_EFA_ERR_OOM);
				ret = -FI_ENOMEM;
				goto out;
			}

			ooo_entry = efa_proto_pke_get_ooo_pke(pkt_entry);
			if (!ooo_entry) {
				ofi_buf_free(overflow_pke_list_entry);
				ret = -FI_ENOMEM;
				goto out;
			}

			overflow_pke_list_entry->pkt_entry = ooo_entry;

			dlist_insert_head(&overflow_pke_list_entry->entry, &peer->overflow_pke_list);

			EFA_DBG(FI_LOG_EP_CTRL,
				"Current receive window size is too small to hold incoming messages."
				"Storing overflow msg_id %d in overflow_pke_list.\n",
				msg_id);

			ret = 1;
			goto out;
		}
	}

	ooo_entry = efa_proto_pke_get_ooo_pke(pkt_entry);
	if (!ooo_entry) {
		ret = -FI_ENOMEM;
		goto out;
	}

	ret = efa_proto_peer_recvwin_queue_or_append_pke(ooo_entry, msg_id, robuf);
	assert(ret == 1);
out:
	assert(ret >= 0 || ret == -FI_EALREADY || ret == -FI_ENOMEM);
	return ret;
}

struct efa_proto_pke efa_proto_peer_processed_marker;

/**
 * @brief Mark an unordered request packet's msg_id processed so it can be
 * processed ahead of the receive window.
 *
 * RTM and RTA share one msg_id sequence, so the window must still slide past
 * the unordered type's msg_ids. The packet's slot gets
 * efa_proto_peer_processed_marker, which the drain loop pops. Only a msg_id
 * inside the window, with an empty slot and an empty overflow list, is marked;
 * any other packet goes through efa_proto_peer_reorder_msg().
 *
 * @param[in,out]	peer		peer the packet came from
 * @param[in]		ep		endpoint
 * @param[in]		pkt_entry	request packet of a type that is not ordered
 * @returns
 * 1 if the msg_id is marked processed and the caller must process the packet now.
 * 0 if the caller must pass the packet to efa_proto_peer_reorder_msg().
 * -FI_EALREADY if the msg_id was already processed early.
 */
int efa_proto_peer_mark_msg_processed(struct efa_proto_peer *peer,
				      struct efa_proto_ep *ep,
				      struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_robuf *robuf = &peer->robuf;
	struct efa_proto_rtm_base_hdr *rtm_hdr;
	struct efa_proto_pke *marker = &efa_proto_peer_processed_marker;
	struct efa_proto_pke **slot;
	uint32_t msg_id;

	rtm_hdr = (struct efa_proto_rtm_base_hdr *)pkt_entry->wiredata;
	if (rtm_hdr->flags & EFA_PROTO_REQ_READ_NACK)
		return 0;

	msg_id = efa_proto_pke_get_rtm_msg_id(pkt_entry);
	if (ofi_recvwin_is_exp(robuf, msg_id) ||
	    !ofi_recvwin_id_valid(robuf, msg_id))
		return 0;

	slot = ofi_recvwin_get_msg(robuf, msg_id);
	if (efa_proto_peer_slot_is_processed(*slot)) {
		EFA_WARN(FI_LOG_EP_CTRL,
			 "Error: message id has already been processed. received: %" PRIu32 " expected: %"
			 PRIu32 "\n", msg_id, ofi_recvwin_next_exp_id(robuf));
		efa_base_ep_write_eq_error(&ep->base_ep, -FI_EALREADY,
					   FI_EFA_ERR_PKT_ALREADY_PROCESSED);
		return -FI_EALREADY;
	}

	if (*slot)
		return 0;

	/*
	 * A segment of this message may be waiting in the overflow list for
	 * the window to promote it into this slot. Marking the slot processed
	 * now would make promotion append that segment to the shared marker.
	 */
	if (!dlist_empty(&peer->overflow_pke_list))
		return 0;

	ofi_recvwin_queue_msg(robuf, &marker, msg_id);
	return 1;
}

/**
 * @brief Queue the packet entry in the receive window when its msg_id is larger
 * than expected. If using the multi-req protocol and a packet entry with the
 * same msg_id already exists in the receive window, append this pkt_entry to
 * the existing packet entry.
 *
 * @param[in]		ooo_entry	ooo packet entry
 * @param[in]		msg_id		msg id of the pkt_entry
 * @param[in, out]	robuf		receive window of the peer
 *
 * @returns
 * 1 when the packet entry is queued successfully.
 */
int efa_proto_peer_recvwin_queue_or_append_pke(struct efa_proto_pke *ooo_entry,
					     uint32_t msg_id,
					     struct efa_proto_robuf *robuf)
{
	struct efa_proto_pke *cur_ooo_entry;

	cur_ooo_entry = *ofi_recvwin_get_msg(robuf, msg_id);
	assert(!efa_proto_peer_slot_is_processed(cur_ooo_entry));
	if (cur_ooo_entry) {
		assert(efa_proto_pkt_type_is_mulreq(efa_proto_pke_get_base_hdr(cur_ooo_entry)->type));
		assert(efa_proto_pke_get_rtm_msg_id(cur_ooo_entry) == msg_id);
		assert(efa_proto_pke_get_rtm_msg_length(cur_ooo_entry) == efa_proto_pke_get_rtm_msg_length(ooo_entry));
		efa_proto_pke_append(cur_ooo_entry, ooo_entry);
	} else {
		ofi_recvwin_queue_msg(robuf, &ooo_entry, msg_id);
	}

	return 1;
}

/**
 * @brief After processing recvwin_size of pkt entries, iterate over the
 * overflow_pke_list and move the pkt entry to receive window if it fits.
 *
 * @param[in,out]	peer 		peer
 *
 */
void efa_proto_peer_move_overflow_pke_to_recvwin(struct efa_proto_peer *peer)
{
	struct efa_proto_peer_overflow_pke_list_entry *overflow_pke_list_entry;
	struct efa_proto_pke *overflow_pkt_entry;
	struct dlist_entry *tmp;
	uint32_t msg_id;

	if (dlist_empty(&peer->overflow_pke_list)) {
		return;
	}

	dlist_foreach_container_safe (
		&peer->overflow_pke_list,
		struct efa_proto_peer_overflow_pke_list_entry,
		overflow_pke_list_entry, entry, tmp) {
		overflow_pkt_entry = overflow_pke_list_entry->pkt_entry;
		msg_id = efa_proto_pke_get_rtm_msg_id(overflow_pkt_entry);

		if (ofi_recvwin_id_valid((&peer->robuf), msg_id)) {
			efa_proto_peer_recvwin_queue_or_append_pke(
				overflow_pkt_entry, msg_id, (&peer->robuf));

			dlist_remove(&overflow_pke_list_entry->entry);
			ofi_buf_free(overflow_pke_list_entry);
			EFA_DBG(FI_LOG_EP_CTRL,
				"Moving pkt entry with msg_id %d from "
				"overflow_pke_list to receive window.\n",
				msg_id);
		}
	}
	return;
}

/**
 * @brief Abort a buffered out-of-order message for a given msg_id.
 *
 * Called from the inbound PEER_ERROR_PKT handler (MSG_ID miss) when the
 * receiver has no rxe yet but may have buffered the first segment. In BOTH
 * buffering locations the segment is marked EFA_PROTO_PKE_ABORTED in place,
 * never removed: emptying a recvwin slot wedges the drain loop, and
 * removing an overflow entry leaves the msg_id represented by nothing at
 * all, so the window would park on it forever. The marked entry doubles as
 * the abort marker: promotion moves it into the recvwin and the drain loop
 * frees the chain and slides the window past the aborted msg_id.
 *
 * @param[in,out] peer    peer whose reorder state to check
 * @param[in]     msg_id  the aborted message's per-peer msg_id
 * @return true if an OOO entry was found and aborted
 */
bool efa_proto_peer_abort_ooo_msg(struct efa_proto_peer *peer, uint32_t msg_id)
{
	struct efa_proto_peer_overflow_pke_list_entry *overflow_entry;
	struct efa_proto_pke *pke;
	uint32_t entry_msg_id;
	bool aborted = false;

	/* Check recvwin (abort marker, do not NULL the slot). */
	if (ofi_recvwin_id_valid(&peer->robuf, msg_id)) {
		pke = *ofi_recvwin_get_msg(&peer->robuf, msg_id);
		if (pke && !efa_proto_peer_slot_is_processed(pke) &&
		    efa_proto_pke_get_rtm_msg_id(pke) == msg_id) {
			pke->flags |= EFA_PROTO_PKE_ABORTED;
			return true;
		}
	}

	/*
	 * Check overflow list (abort marker, do not remove the entry).
	 *
	 * The overflow list stores ONE entry per segment (it does not chain
	 * same-msg_id segments the way the recvwin does), so a multi-segment
	 * medium message has multiple overflow entries for the same msg_id.
	 * Mark ALL of them -- when promoted they chain onto the same recvwin
	 * slot, and the drain releases the whole chain
	 * (efa_proto_pke_release_rx_list walks pke->next).
	 */
	dlist_foreach_container(&peer->overflow_pke_list,
				struct efa_proto_peer_overflow_pke_list_entry,
				overflow_entry, entry) {
		entry_msg_id = efa_proto_pke_get_rtm_msg_id(overflow_entry->pkt_entry);
		if (entry_msg_id == msg_id) {
			overflow_entry->pkt_entry->flags |= EFA_PROTO_PKE_ABORTED;
			aborted = true;
		}
	}

	return aborted;
}

/**
 * @brief Queue an inbound PEER_ERROR (skip) packet into the reorder window
 *        as an abort marker, so the window can advance past a source-aborted
 *        msg_id that will never arrive.
 *
 * Called from the inbound PEER_ERROR_PKT handler when no matched rxe exists
 * for msg_id. The named message was aborted at the source and (per the
 * receiver's own state) owes no completion, but the reorder window is (or
 * will be) parked on msg_id. Three cases:
 *  1. Already processed: nothing to do.
 *  2. A segment was already buffered: mark it aborted in place
 *     (efa_proto_peer_abort_ooo_msg); this packet is not needed.
 *  3. Never arrived: hold this packet, stamp it as the abort marker, and
 *     queue it in the recvwin (or the overflow list).
 *
 * Consumes @p pkt_entry in all cases; the caller must not touch it after.
 *
 * @param[in,out] peer       peer whose reorder window to unblock
 * @param[in]     ep         endpoint
 * @param[in,out] pkt_entry  inbound PEER_ERROR (skip) packet (consumed)
 * @param[in]     msg_id     source-aborted msg_id (the wire op_id)
 * @return 1 if queued as an abort marker, 0 if not needed (released), or a
 *         negative errno on allocation failure.
 */
int efa_proto_peer_queue_aborted_msg_marker(struct efa_proto_peer *peer,
					     struct efa_proto_ep *ep,
					     struct efa_proto_pke *pkt_entry,
					     uint32_t msg_id)
{
	struct efa_proto_robuf *robuf = &peer->robuf;
	struct efa_proto_pke *ooo_entry;
	struct efa_proto_rtm_base_hdr *rtm_hdr;

	/*
	 * Case 1: already processed, either because the window advanced past
	 * this id or because it was processed early -- clean drop.
	 */
	if (ofi_recvwin_id_processed(robuf, msg_id) ||
	    (ofi_recvwin_id_valid(robuf, msg_id) &&
	     efa_proto_peer_slot_is_processed(*ofi_recvwin_get_msg(robuf, msg_id)))) {
		efa_proto_pke_release_rx(pkt_entry);
		return 0;
	}

	/*
	 * Case 2: a segment was already buffered; mark it aborted in place and
	 * drop this control packet.
	 */
	if (efa_proto_peer_abort_ooo_msg(peer, msg_id)) {
		efa_proto_pke_release_rx(pkt_entry);
	} else {
		/*
		 * Case 3: never arrived. Hold this packet for the reorder window
		 * (efa_proto_pke_get_ooo_pke does the rx-pool accounting / clone, and
		 * consumes pkt_entry), then stamp it as the abort marker.
		 */
		ooo_entry = efa_proto_pke_get_ooo_pke(pkt_entry);
		if (OFI_UNLIKELY(!ooo_entry)) {
			/*
			 * Clone failed (rx_copy_ooo path): get_ooo_pke wrote an EQ
			 * error but did NOT consume pkt_entry, and our caller ignores
			 * the return value, so release the inbound packet here to
			 * avoid leaking an rx pkt on the abort path.
			 */
			efa_proto_pke_release_rx(pkt_entry);
			return -FI_ENOMEM;
		}

		/*
		 * This PEER_ERROR non-req packet masquerades as an RTM so it can sit in
		 * the msg_id-keyed reorder window: efa_proto_pke_get_rtm_msg_id() reads
		 * rtm_hdr->msg_id and asserts REQ_MSG/REQ_ATOMIC, so set msg_id and
		 * REQ_MSG. EFA_PROTO_PKE_ABORTED makes the drain loop cleanly drop the
		 * packet when processed, unblocking the reorder window; set it last,
		 * as the get_ooo_pke clone path resets pke->flags.
		 */
		rtm_hdr = efa_proto_pke_get_rtm_base_hdr(ooo_entry);
		rtm_hdr->msg_id = msg_id;
		rtm_hdr->flags |= EFA_PROTO_REQ_MSG;
		ooo_entry->flags |= EFA_PROTO_PKE_ABORTED;

		if (ofi_recvwin_id_valid(robuf, msg_id)) {
			efa_proto_peer_recvwin_queue_or_append_pke(ooo_entry, msg_id, robuf);
		} else {
			/*
			 * Out of window: stash in the overflow list, promoted into the
			 * recvwin later by efa_proto_peer_move_overflow_pke_to_recvwin.
			 */
			struct efa_proto_peer_overflow_pke_list_entry *overflow_entry;

			overflow_entry = ofi_buf_alloc(ep->overflow_pke_pool);
			if (OFI_UNLIKELY(!overflow_entry)) {
				EFA_WARN(FI_LOG_EP_CTRL,
					 "Unable to allocate overflow entry for "
					 "aborted msg_id %u abort marker\n", msg_id);
				efa_proto_pke_release_rx(ooo_entry);
				return -FI_ENOMEM;
			}
			overflow_entry->pkt_entry = ooo_entry;
			dlist_insert_head(&overflow_entry->entry, &peer->overflow_pke_list);
		}
	}

	/* Advance the window now in case msg_id was the head slot. */
	efa_proto_peer_proc_pending_items_in_robuf(peer, ep);
	return 1;
}

/**
 * @brief process packet entries in reorder buffer
 * This function is called after processing the expected packet entry
 *
 * @param[in,out]	peer 		peer
 * @param[in,out]	ep		end point
 */
void efa_proto_peer_proc_pending_items_in_robuf(struct efa_proto_peer *peer, struct efa_proto_ep *ep)
{
	struct efa_proto_pke *pending_pkt;
	int ret = 0;
	uint32_t msg_id = 0, exp_msg_id = 0;

	while (1) {
		ret = 0;
		pending_pkt = *ofi_recvwin_peek((&peer->robuf));
		if (!pending_pkt)
			return;

		/*
		 * An abort marker owes no completion -- it is either an aborted
		 * RTM segment or an inbound PEER_ERROR packet stamped to sit in
		 * the window -- so free its pke chain rather than processing it
		 * as a real message. Anything else is a real RTM/RTA. Either way
		 * the slot is then cleared and the window advanced below.
		 */
		if (efa_proto_peer_slot_is_processed(pending_pkt)) {
			/* processed early, nothing to free or process */
		} else if (pending_pkt->flags & EFA_PROTO_PKE_ABORTED) {
			efa_proto_pke_release_rx_list(pending_pkt);
		} else {
			msg_id = efa_proto_pke_get_rtm_msg_id(pending_pkt);
			EFA_DBG(FI_LOG_EP_CTRL,
			       "Processing msg_id %d from robuf\n", msg_id);
			assert(pending_pkt->handle_pke);
			ret = pending_pkt->handle_pke(pending_pkt);
		}

		*ofi_recvwin_get_next_msg((&peer->robuf)) = NULL;
		exp_msg_id = ofi_recvwin_next_exp_id((&peer->robuf));
		if (exp_msg_id % efa_env.recvwin_size == 0)
			efa_proto_peer_move_overflow_pke_to_recvwin(peer);

		if (OFI_UNLIKELY(ret)) {
			EFA_WARN(FI_LOG_CQ,
				"Error processing msg_id %d from robuf: %s\n",
				msg_id, fi_strerror(-ret));
		}
	}
	return;
}

/**
 * @brief Get the runt size for a given peer and ope
 *
 * @param peer rdm peer
 * @param ep efa proto ep
 * @param ope efa proto ope
 * @return size_t the number of bytes that can be runt
 */
size_t efa_proto_peer_get_runt_size(struct efa_proto_peer *peer,
				  struct efa_proto_ep *ep, struct efa_proto_ope *ope)
{
	size_t runt_size;
	size_t memory_alignment;
	int iface;

	iface = ope->desc[0] ? ((struct efa_mr*) ope->desc[0])->iface : FI_HMEM_SYSTEM;

	if (g_efa_hmem_info[iface].runt_size < peer->num_runt_bytes_in_flight)
		return 0;

	runt_size = MIN(g_efa_hmem_info[iface].runt_size - peer->num_runt_bytes_in_flight, ope->total_len);
	memory_alignment = efa_proto_ep_get_memory_alignment(ep, iface);
	/*
	 * runt size must be aligned because:
	 * 1. For LL128 protocol, the size to be copied on the receiver side must be 128-multiple,
	 * 128 is the alignment in this case.
	 * 2. For non-LL128 protocol, using aligned runt size has optimal performance for data copy.
	 * Note the returned value can be 0. In that case we will not use runting read protocol.
	 */
	return (runt_size & ~(memory_alignment - 1));
}
