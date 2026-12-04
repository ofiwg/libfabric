/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "efa.h"

#include "efa_proto_msg.h"
#include "efa_cntr.h"
#include "efa_proto_pke_cmd.h"
#include "efa_proto_pke_utils.h"
#include "efa_proto_pke_nonreq.h"
#include "efa_proto_peer.h"

#include "efa_proto_tracepoint.h"
#include "efa_proto_rma.h"
#include "protocols/efa_proto_proto_longcts.h"
#include "protocols/efa_proto_proto_longcts_write.h"

/* This file define functons for the following packet type:
 *       HANDSHAKE
 *       CTS
 *       CTSDATA
 *       READRSP
 *       RMA_CONTEXT
 *       EOR
 */

/* HANDSHAKE packet related functions */

ssize_t efa_proto_pke_init_handshake(struct efa_proto_pke *pkt_entry,
				   struct efa_proto_peer *peer)
{
	int nex;
	struct efa_proto_handshake_hdr *handshake_hdr;
	struct efa_proto_handshake_opt_connid_hdr *connid_hdr;
	struct efa_proto_handshake_opt_host_id_hdr *host_id_hdr;
	struct efa_proto_handshake_opt_device_version_hdr *device_version_hdr;
	struct efa_proto_handshake_opt_hmem_cap_hdr *hmem_cap_hdr;

	handshake_hdr = (struct efa_proto_handshake_hdr *)pkt_entry->wiredata;
	handshake_hdr->type = EFA_PROTO_HANDSHAKE_PKT;
	handshake_hdr->version = EFA_PROTO_PROTOCOL_VERSION;
	handshake_hdr->flags = 0;

	nex = (EFA_PROTO_NUM_EXTRA_FEATURE_OR_REQUEST-1)/64 + 1;
	/*
	 * The action of plus 3 is for backward compatibility.
	 * See section 2.1 of protocol v4 document for detail.
	 */
	handshake_hdr->nextra_p3 = nex + 3;
	memcpy(handshake_hdr->extra_info, pkt_entry->ep->extra_info, nex * sizeof(uint64_t));
	pkt_entry->pkt_size = sizeof(struct efa_proto_handshake_hdr) + nex * sizeof(uint64_t);

	/*
	 * Always include connid at the end of a handshake packet.
	 * If peer cannot make use of connid, the connid will be ignored.
	 */
	connid_hdr = (struct efa_proto_handshake_opt_connid_hdr *)(pkt_entry->wiredata + pkt_entry->pkt_size);
	connid_hdr->connid = efa_proto_ep_raw_addr(pkt_entry->ep)->qkey;
	handshake_hdr->flags |= EFA_PROTO_PKT_CONNID_HDR;
	pkt_entry->pkt_size += sizeof(struct efa_proto_handshake_opt_connid_hdr);

	/**
	 * Include the optional host id if it is non-zero
	 */
	if (pkt_entry->ep->host_id) {
		host_id_hdr = (struct efa_proto_handshake_opt_host_id_hdr *)(pkt_entry->wiredata + pkt_entry->pkt_size);
		host_id_hdr->host_id = pkt_entry->ep->host_id;
		handshake_hdr->flags |= EFA_PROTO_HANDSHAKE_HOST_ID_HDR;
		pkt_entry->pkt_size += sizeof(struct efa_proto_handshake_opt_host_id_hdr);
	}

	/* Include the device version (0xEFA0, 0xEFA1, etc) */
	device_version_hdr = (struct efa_proto_handshake_opt_device_version_hdr *) (pkt_entry->wiredata + pkt_entry->pkt_size);

	/* This assumes the global device list will never contain dissimilar EFA
	 * devices. I.e. the PCI bus will only contain EFA devices with the same
	 * vendor_part_id (0xEFA0, 0xEFA1, etc)
	 */
	device_version_hdr->device_version = g_efa_selected_device_list[0].ibv_attr.vendor_part_id;
	handshake_hdr->flags |= EFA_PROTO_HANDSHAKE_DEVICE_VERSION_HDR;
	pkt_entry->pkt_size += sizeof (struct efa_proto_handshake_opt_device_version_hdr);

	/* Include HMEM capability header.
	 * p2p_supported = 1 means the peer's buffers can be accessed by
	 * the NIC directly for all operations posted to the NIC.
	 */
	hmem_cap_hdr = (struct efa_proto_handshake_opt_hmem_cap_hdr *)
		       (pkt_entry->wiredata + pkt_entry->pkt_size);
	hmem_cap_hdr->p2p_supported = efa_proto_ep_use_p2p(pkt_entry->ep);
	handshake_hdr->flags |= EFA_PROTO_HANDSHAKE_HMEM_P2P_HDR;
	pkt_entry->pkt_size += sizeof(struct efa_proto_handshake_opt_hmem_cap_hdr);

	pkt_entry->peer = peer;
	pkt_entry->handle_pke = &efa_proto_pke_handle_handshake_send_completion;
	return 0;
}

/**
 * @brief Handle the send completion of a HANDSHAKE packet.
 *
 * The internal txe that carried the handshake has no further work, so it is
 * released along with the packet.
 */
ssize_t efa_proto_pke_handle_handshake_send_completion(struct efa_proto_pke *pkt_entry)
{
	efa_proto_pke_assert_ope_valid(pkt_entry);
	efa_proto_tracepoint(handshake_send_completion,
			   (size_t) pkt_entry, pkt_entry->pkt_size,
			   pkt_entry->ope->msg_id,
			   (size_t) pkt_entry->ope->cq_entry.op_context,
			   pkt_entry->ope->total_len);
	efa_proto_txe_release(pkt_entry->ope);
	efa_proto_pke_release_tx(pkt_entry);
	return 0;
}

void efa_proto_pke_handle_handshake_recv(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_handshake_hdr *handshake_pkt;
	struct efa_proto_peer *peer;
	struct efa_proto_ope *txe;
	struct dlist_entry *tmp;
	uint64_t *host_id_ptr;

	peer = pkt_entry->peer;
	assert(peer);

	efa_proto_tracepoint(handshake_recv_completion, (size_t) pkt_entry);

	EFA_INFO(FI_LOG_CQ,
		 "HANDSHAKE received from peer with explicit fi_addr %" PRIu64
		 " implicit fi_addr %" PRIu64 "\n",
		 efa_proto_peer_av_index(pkt_entry->peer),
		 efa_proto_peer_implicit_fi_addr(pkt_entry->peer));

	handshake_pkt = (struct efa_proto_handshake_hdr *)pkt_entry->wiredata;

	/* nextra_p3 is number of members in extra_info plus 3.
	 * See section 2.1 of protocol v4 document for detail.
	 *
	 * nextra_p3 comes from the remote peer and is used below to derive a
	 * memcpy length into the fixed-size peer->extra_info array, so check
	 * it against the range the protocol allows before using it. extra_info
	 * holds at most EFA_PROTO_MAX_NUM_EXINFO members, which makes the
	 * conformant range [3, EFA_PROTO_MAX_NUM_EXINFO + 3]. A value outside
	 * it means the peer is not speaking the protocol: the feature bits
	 * cannot be trusted and the handshake cannot complete, so report an
	 * endpoint-level error to the EQ and drop the packet.
	 */
	if (OFI_UNLIKELY(handshake_pkt->nextra_p3 < 3 ||
			 handshake_pkt->nextra_p3 > EFA_PROTO_MAX_NUM_EXINFO + 3)) {
		EFA_WARN(FI_LOG_CQ,
			 "Invalid nextra_p3 %u in HANDSHAKE packet, conformant "
			 "range is [3, %d]\n",
			 handshake_pkt->nextra_p3, EFA_PROTO_MAX_NUM_EXINFO + 3);
		efa_base_ep_write_eq_error(&pkt_entry->ep->base_ep, FI_EINVAL,
					   FI_EFA_ERR_INVALID_HANDSHAKE);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	peer->nextra_p3 = handshake_pkt->nextra_p3;
	memcpy(peer->extra_info, handshake_pkt->extra_info,
		   (handshake_pkt->nextra_p3 - 3) * sizeof(uint64_t));
	peer->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;

	if (peer->extra_info[0] & EFA_PROTO_EXTRA_FEATURE_REQUEST_USER_RECV_QP) {
		EFA_WARN(FI_LOG_CQ,
			 "Peer requested zero-copy receive via USER_RECV_QP "
			 "which has been deprecated in newer Libfabric "
			 "versions. Communication will continue. Consider "
			 "upgrading peer to a newer Libfabric version.\n");
		if (handshake_pkt->flags & EFA_PROTO_HANDSHAKE_USER_RECV_QP_HDR) {
			struct efa_proto_handshake_opt_user_recv_qp_hdr *user_recv_qp_hdr;
			user_recv_qp_hdr = efa_proto_pke_get_handshake_opt_user_recv_qp_ptr(pkt_entry);
			peer->user_recv_qp.qpn = user_recv_qp_hdr->qpn;
			peer->user_recv_qp.qkey = user_recv_qp_hdr->qkey;
		}
	}

	host_id_ptr = efa_proto_pke_get_handshake_opt_host_id_ptr(pkt_entry);
	if (host_id_ptr) {
		peer->host_id = *host_id_ptr;
		EFA_INFO(FI_LOG_CQ, "Received peer host id: i-%017lx\n", peer->host_id);
	}

	peer->device_version = efa_proto_pke_get_handshake_opt_device_version(pkt_entry);
	EFA_INFO(FI_LOG_CQ, "Received peer EFA device version: 0x%x\n", peer->device_version);

	if (handshake_pkt->flags & EFA_PROTO_HANDSHAKE_HMEM_P2P_HDR) {
		struct efa_proto_handshake_opt_hmem_cap_hdr *hmem_cap_hdr;

		hmem_cap_hdr = efa_proto_pke_get_handshake_opt_hmem_cap_ptr(pkt_entry);
		peer->p2p_supported = hmem_cap_hdr->p2p_supported;
		EFA_INFO(FI_LOG_CQ,
			 "Received peer HMEM caps: p2p_supported=%u\n",
			 peer->p2p_supported);
	}
	/* else: legacy peer without HMEM_P2P_HDR, peer->p2p_supported
	 * remains true as initialized in efa_proto_peer_construct(). */

	/*
	 * Peer-abort emits decided before this handshake were parked because
	 * PEER_ERROR support was unknown; re-drive them now that the peer's
	 * feature flags are known. The helper is idempotent and drain-gated;
	 * it may release the txe (unsupported peer), so walk safely.
	 */
	dlist_foreach_container_safe(&peer->txe_list,
				     struct efa_proto_ope, txe,
				     peer_entry, tmp) {
		if ((txe->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING) &&
		    !(txe->internal_flags & EFA_PROTO_PEER_ERROR_EMITTED_OR_SKIPPED))
			efa_proto_txe_progress_peer_abort_if_drained(txe);
	}

	efa_proto_pke_release_rx(pkt_entry);
}

/*  CTS packet related functions */
ssize_t efa_proto_pke_init_cts(struct efa_proto_pke *pkt_entry,
			     struct efa_proto_ope *ope)
{
	struct efa_proto_cts_hdr *cts_hdr;
	size_t bytes_left;

	cts_hdr = (struct efa_proto_cts_hdr *)pkt_entry->wiredata;
	cts_hdr->type = EFA_PROTO_CTS_PKT;
	cts_hdr->version = EFA_PROTO_PROTOCOL_VERSION;
	cts_hdr->flags = 0;

	if (ope->cq_entry.flags & FI_READ)
		cts_hdr->flags |= EFA_PROTO_CTS_READ_REQ;

	/* CTS is sent by different communication protocols.
	 * CTS is sent using txe in the emulated longcts read
	 * protocol. The emulated longcts write and the longcts
	 * message protocols sends CTS using rxe.
	 * This check ensures appropriate tx_id and rx_id are
	 * assigned for the respective protocols */
	if (ope->type == EFA_PROTO_TXE){
		cts_hdr->send_id = ope->rx_id;
		cts_hdr->recv_id = ope->tx_id;
	} else {
		assert(ope->type == EFA_PROTO_RXE);
		cts_hdr->send_id = ope->tx_id;
		cts_hdr->recv_id = ope->rx_id;
	}

	bytes_left = ope->total_len - ope->bytes_received;
	cts_hdr->recv_length = MIN(bytes_left, efa_env.tx_min_credits * ope->ep->max_data_payload_size);
	assert(cts_hdr->recv_length > 0);
	pkt_entry->pkt_size = sizeof(struct efa_proto_cts_hdr);

	/*
	 * always set connid header. If the peer does not need it,
	 * it will be ignored.
	 */
	cts_hdr->flags |= EFA_PROTO_PKT_CONNID_HDR;
	cts_hdr->connid = efa_proto_ep_raw_addr(ope->ep)->qkey;

	pkt_entry->peer = ope->peer;
	efa_proto_pke_set_ope(pkt_entry, (void *)ope);
	pkt_entry->handle_pke = &efa_proto_pke_handle_cts_send_completion;
	return 0;
}

void efa_proto_pke_handle_cts_sent(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *ope;

	ope = pkt_entry->ope;
	ope->window = efa_proto_pke_get_cts_hdr(pkt_entry)->recv_length;
}

/**
 * @brief Handle CTS packet send completion.
 *
 * CTS can be sent by two different ope types:
 *
 * 1. rxe for longcts msg/write (DC and non-DC):
 *    Release if efa_proto_rxe_cts_ready_for_release(), which
 *    checks recv completed, ops == 0, and no ACK in flight.
 *
 * 2. txe for emulated longcts read:
 *    Release if efa_proto_txe_emulated_read_ready_for_release(),
 *    which checks recv completed and ops == 0.
 *
 * In both cases, the ope is released either here or in
 * efa_proto_ope_handle_recv_completed(), whichever happens last. If the ope is
 * being aborted by the peer, its release is left to the peer-abort drain.
 *
 * @param[in] pkt_entry the CTS packet entry whose send completed
 */
ssize_t efa_proto_pke_handle_cts_send_completion(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *ope;

	ope = pkt_entry->ope;
	assert(ope);

	if (ope->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING) {
		efa_proto_rxe_release_peer_abort_if_drained(ope);
	} else if (ope->type == EFA_PROTO_RXE) {
		if (efa_proto_rxe_cts_ready_for_release(ope))
			efa_proto_rxe_release(ope);
	} else {
		assert(ope->type == EFA_PROTO_TXE);
		if (efa_proto_txe_emulated_read_ready_for_release(ope))
			efa_proto_txe_release(ope);
	}

	efa_proto_pke_release_tx(pkt_entry);
	return 0;
}

/* CTSDATA pakcet related functions */
int efa_proto_pke_init_ctsdata(struct efa_proto_pke *pkt_entry,
			     struct efa_proto_ope *ope,
			     size_t data_offset,
			     int data_size)
{
	struct efa_proto_ctsdata_hdr *data_hdr;
	struct efa_proto_ep *ep;
	size_t hdr_size;
	int ret;

	ep = ope->ep;
	data_hdr = efa_proto_pke_get_ctsdata_hdr(pkt_entry);
	data_hdr->type = EFA_PROTO_CTSDATA_PKT;
	data_hdr->version = EFA_PROTO_PROTOCOL_VERSION;
	data_hdr->flags = 0;

	/* Data is sent using rxe in the emulated longcts read
	 * protocol. The emulated longcts write and the longcts
	 * message protocols sends data using txe.
	 * This check ensures appropriate recv_id is
	 * assigned for the respective protocols */
	if (ope->type == EFA_PROTO_RXE) {
		data_hdr->recv_id = ope->tx_id;
	} else {
		assert(ope->type == EFA_PROTO_TXE);
		data_hdr->recv_id = ope->rx_id;
		if (ope->internal_flags & EFA_PROTO_TXE_DELIVERY_COMPLETE_REQUESTED)
			pkt_entry->flags |= EFA_PROTO_PKE_DC_LONGCTS_DATA;
	}

	hdr_size = sizeof(struct efa_proto_ctsdata_hdr);
	assert(ope->peer);
	if (efa_proto_peer_need_connid(ope->peer)) {
		data_hdr->flags |= EFA_PROTO_PKT_CONNID_HDR;
		data_hdr->connid_hdr->connid = efa_proto_ep_raw_addr(ep)->qkey;
		hdr_size += sizeof(struct efa_proto_ctsdata_opt_connid_hdr);
	}

	/*
	 * Data packets are sent in order so using bytes_sent is okay here.
	 */
	data_hdr->seg_offset = data_offset;
	data_hdr->seg_length = data_size;
	ret = efa_proto_pke_init_payload_from_ope(pkt_entry,
						ope,
						hdr_size,
						data_offset,
						data_size);
	if (ret)
		return ret;

	efa_proto_pke_set_ope(pkt_entry, (void *)ope);
	pkt_entry->peer = ope->peer;

	return 0;
}

static void efa_proto_pke_proc_ctsdata_handle_error(struct efa_proto_ope *ope,
						   int err, int prov_errno){
	if (ope->type == EFA_PROTO_RXE)
		efa_proto_rxe_handle_error(ope, err, prov_errno);
	else if (!efa_proto_txe_handle_error(ope, err, prov_errno))
		efa_proto_txe_release_error_if_drained(ope);
}

void efa_proto_pke_proc_ctsdata(struct efa_proto_pke *pkt_entry,
			      struct efa_proto_ope *ope,
			      char *data, size_t seg_offset,
			      size_t seg_size)
{
	bool all_received = 0;
	ssize_t err;

#if ENABLE_DEBUG
	int pkt_type = efa_proto_pke_get_base_hdr(pkt_entry)->type;

	assert(pkt_type == EFA_PROTO_CTSDATA_PKT || pkt_type == EFA_PROTO_READRSP_PKT);
#endif
	ope->bytes_received += seg_size;
	assert(ope->bytes_received <= ope->total_len);
	all_received = (ope->bytes_received == ope->total_len);

	ope->window -= seg_size;
#if ENABLE_DEBUG
	/* ope can be released by #efa_proto_pke_copy_payload_to_ope
	 * so the call to dlist_remove must happen before
	 * call to #efa_proto_pke_copy_payload_to_ope
	 */
	if (all_received) {
		dlist_remove(&ope->pending_recv_entry);
		ope->ep->pending_recv_counter--;
	}
#endif
	err = efa_proto_pke_copy_payload_to_ope(pkt_entry, ope);
	if (err) {
		/* copy_payload_to_ope() releases pkt_entry on error; do not release it here. */
		efa_proto_pke_proc_ctsdata_handle_error(ope, -err, FI_EFA_ERR_RXE_COPY);
		return;
	}

	if (all_received)
		return;

	if (!ope->window) {
		err = efa_proto_ope_post_send_or_queue(ope, EFA_PROTO_CTS_PKT);
		if (err) {
			EFA_WARN(FI_LOG_CQ,
				 "post CTS packet failed! ope type %d, op %u, ope id %u: %s\n",
				 ope->type, ope->op, efa_proto_ope_get_ope_id(ope),
				 fi_strerror(-err));
			if (ope->type == EFA_PROTO_RXE)
				efa_proto_rxe_handle_cts_post_error(ope, -err);
			else
				efa_proto_pke_proc_ctsdata_handle_error(ope, -err, FI_EFA_ERR_PKT_POST);
		}
	}
}

/*  READRSP packet functions */
int efa_proto_pke_init_readrsp(struct efa_proto_pke *pkt_entry,
			     struct efa_proto_ope *rxe)
{
	struct efa_proto_readrsp_hdr *readrsp_hdr;
	int ret;

	readrsp_hdr = efa_proto_pke_get_readrsp_hdr(pkt_entry);
	readrsp_hdr->type = EFA_PROTO_READRSP_PKT;
	readrsp_hdr->version = EFA_PROTO_PROTOCOL_VERSION;
	readrsp_hdr->flags = 0;
	readrsp_hdr->send_id = rxe->rx_id;
	readrsp_hdr->recv_id = rxe->tx_id;
	readrsp_hdr->flags |= EFA_PROTO_PKT_CONNID_HDR;
	readrsp_hdr->connid = efa_proto_ep_raw_addr(rxe->ep)->qkey;
	readrsp_hdr->seg_length = MIN(rxe->ep->mtu_size - sizeof(struct efa_proto_readrsp_hdr),
				      rxe->total_len);
	pkt_entry->peer = rxe->peer;
	pkt_entry->handle_pke = &efa_proto_pke_handle_readrsp_send_completion;
	ret = efa_proto_pke_init_payload_from_ope(pkt_entry, rxe,
						sizeof(struct efa_proto_readrsp_hdr),	/* payload offset */
						0,					/* segment offset */
						readrsp_hdr->seg_length);
	return ret;
}

void efa_proto_pke_handle_readrsp_sent(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *rxe;
	size_t data_len;

	rxe = pkt_entry->ope;
	data_len = efa_proto_pke_get_readrsp_hdr(pkt_entry)->seg_length;
	rxe->bytes_sent += data_len;
	rxe->window -= data_len;
	assert(rxe->window >= 0);
	if (rxe->bytes_sent < rxe->total_len) {
		if (efa_is_cache_available(efa_proto_ep_proto_domain(pkt_entry->ep)))
			efa_proto_ope_try_fill_desc(rxe, 0, FI_SEND);

		rxe->state = EFA_PROTO_OPE_SEND;
		dlist_insert_tail(&rxe->entry, &pkt_entry->ep->ope_longcts_send_list);
		efa_proto_ep_enqueue_progress_list(pkt_entry->ep);
	}
}

ssize_t efa_proto_pke_handle_readrsp_send_completion(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *rxe;
	struct efa_proto_readrsp_hdr *readrsp_hdr;

	readrsp_hdr = (struct efa_proto_readrsp_hdr *)pkt_entry->wiredata;

	rxe = pkt_entry->ope;
	assert(rxe->cq_entry.flags & FI_READ);
	rxe->bytes_acked += readrsp_hdr->seg_length;
	if (rxe->total_len == rxe->bytes_acked)
		efa_proto_ope_handle_send_completed(rxe);

	efa_proto_pke_release_tx(pkt_entry);
	return 0;
}

void efa_proto_pke_handle_readrsp_recv(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_readrsp_pkt *readrsp_pkt = NULL;
	struct efa_proto_readrsp_hdr *readrsp_hdr = NULL;
	struct efa_proto_ope *txe = NULL;

	readrsp_pkt = (struct efa_proto_readrsp_pkt *)pkt_entry->wiredata;
	readrsp_hdr = &readrsp_pkt->hdr;
	txe = efa_proto_ep_live_txe_from_id(pkt_entry->ep, readrsp_hdr->recv_id);
	if (!txe) {
		EFA_PROTO_GET_PKE_PEER_ADDR_STR(pkt_entry, peer_addr_str);
		EFA_INFO(FI_LOG_CQ,
			 "READRSP recv_id %u send_id %u seg_length %" PRIu64 " from peer %s names a read that is no longer live, dropping it\n",
			 readrsp_hdr->recv_id, readrsp_hdr->send_id,
			 readrsp_hdr->seg_length, peer_addr_str);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	if (txe->state == EFA_PROTO_OPE_ERR) {
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	assert(txe->cq_entry.flags & FI_READ);
	txe->rx_id = readrsp_hdr->send_id;
	efa_proto_pke_proc_ctsdata(pkt_entry, txe,
				 readrsp_pkt->data,
				 0, readrsp_hdr->seg_length);
}

/*  RMA_CONTEXT packet functions
 *
 *  RMA context packet is used a context of RMA operations and is not
 *  sent over wire. It is named packet because currently all EFA operation
 *  use a packet as context.
 */
void efa_proto_pke_init_write_context(struct efa_proto_pke *pkt_entry,
				    struct efa_proto_ope *txe, void *local_buf,
				    size_t seg_size, void *desc,
				    uint64_t remote_buf, size_t remote_key)
{
	struct efa_proto_rma_context_pkt *rma_context_pkt;

	efa_proto_pke_set_ope(pkt_entry, (void *)txe);
	pkt_entry->peer = txe->peer;
	rma_context_pkt = (struct efa_proto_rma_context_pkt *)pkt_entry->wiredata;
	rma_context_pkt->type = EFA_PROTO_RMA_CONTEXT_PKT;
	rma_context_pkt->version = EFA_PROTO_PROTOCOL_VERSION;
	rma_context_pkt->context_type = EFA_PROTO_RDMA_WRITE_CONTEXT;
	rma_context_pkt->tx_id = txe->tx_id;

	rma_context_pkt->local_buf = local_buf;
	rma_context_pkt->seg_size = seg_size;
	rma_context_pkt->desc = desc;
	rma_context_pkt->remote_buf = remote_buf;
	rma_context_pkt->remote_key = remote_key;
	pkt_entry->handle_pke = &efa_proto_pke_handle_rma_completion;
}

void efa_proto_pke_init_read_context(struct efa_proto_pke *pkt_entry,
				   struct efa_proto_ope *ope,
				   int read_id,
				   size_t seg_size)
{
	struct efa_proto_rma_context_pkt *ctx_pkt;

	efa_proto_pke_set_ope(pkt_entry, ope);
	pkt_entry->peer = ope->peer;
	pkt_entry->pkt_size = sizeof(struct efa_proto_rma_context_pkt);

	ctx_pkt = (struct efa_proto_rma_context_pkt *)pkt_entry->wiredata;
	ctx_pkt->type = EFA_PROTO_RMA_CONTEXT_PKT;
	ctx_pkt->flags = 0;
	ctx_pkt->version = EFA_PROTO_PROTOCOL_VERSION;
	ctx_pkt->context_type = EFA_PROTO_RDMA_READ_CONTEXT;
	ctx_pkt->read_id = read_id;
	ctx_pkt->seg_size = seg_size;
	pkt_entry->handle_pke = &efa_proto_pke_handle_rma_completion;
}

/* Cancel unposted work and retire the copy after all accepted reads finish. */
bool efa_proto_pke_drain_failed_cts_read(struct efa_proto_ope *txe)
{
	struct efa_proto_pke *data_pkt = txe->local_read_pkt_entry;
	struct efa_proto_ope *rxe;

	if (!data_pkt)
		return false;

	rxe = data_pkt->ope;
	if (rxe->type != EFA_PROTO_RXE || !rxe->cts_post_err)
		return false;

	efa_proto_pke_assert_ope_valid(data_pkt);
	if (txe->internal_flags & EFA_PROTO_OPE_QUEUED_READ) {
		dlist_remove(&txe->queued_entry);
		txe->internal_flags &= ~EFA_PROTO_OPE_QUEUED_READ;
	}

	if (!txe->efa_outstanding_tx_ops) {
		assert(rxe->efa_outstanding_tx_ops > 0);
		rxe->efa_outstanding_tx_ops--;
		txe->local_read_pkt_entry = NULL;
		efa_proto_pke_release_rx(data_pkt);
		efa_proto_txe_release(txe);
		efa_proto_rxe_finish_cts_post_error(rxe);
	}

	return true;
}

static
void efa_proto_pke_handle_rma_read_completion(struct efa_proto_pke *context_pkt_entry)
{
	enum efa_proto_ope_type x_entry_type;
	struct efa_proto_ope *txe;
	struct efa_proto_ope *rxe;
	struct efa_proto_pke *data_pkt_entry;
	struct efa_proto_rma_context_pkt *rma_context_pkt;
	int err;

	rma_context_pkt = (struct efa_proto_rma_context_pkt *)context_pkt_entry->wiredata;
	assert(rma_context_pkt->type == EFA_PROTO_RMA_CONTEXT_PKT);
	assert(rma_context_pkt->context_type == EFA_PROTO_RDMA_READ_CONTEXT);

	x_entry_type = context_pkt_entry->ope->type;
	if (x_entry_type == EFA_PROTO_TXE) {
		txe = context_pkt_entry->ope;
		assert(txe->op == ofi_op_read_req);
		if (efa_proto_pke_drain_failed_cts_read(txe))
			return;

		txe->bytes_read_completed += rma_context_pkt->seg_size;
		if (txe->bytes_read_total_len == txe->bytes_read_completed) {
			if (txe->peer == NULL) {
				data_pkt_entry = txe->local_read_pkt_entry;
				assert(data_pkt_entry->payload_size > 0);
				efa_proto_pke_assert_ope_valid(data_pkt_entry);
				rxe = data_pkt_entry->ope;
				efa_proto_tracepoint(rx_pke_local_read_copy_payload_end, (size_t) data_pkt_entry, data_pkt_entry->payload_size, data_pkt_entry->ope->msg_id, (size_t) data_pkt_entry->ope->cq_entry.op_context, data_pkt_entry->ope->total_len);
				/* The copy landed, so drop its rxe reference. */
				assert(rxe->efa_outstanding_tx_ops > 0);
				rxe->efa_outstanding_tx_ops--;
				txe->local_read_pkt_entry = NULL;
				if (rxe->internal_flags &
				    EFA_PROTO_OPE_PEER_ABORT_PENDING) {
					/* Canceled recv: the drain owns its
					 * completion, so skip the success path. */
					efa_proto_pke_release_rx(data_pkt_entry);
					efa_proto_rxe_release_peer_abort_if_drained(rxe);
				} else {
					/* Hand off pkt release to efa_proto_pke_handle_data_copied(). */
					efa_proto_pke_handle_data_copied(data_pkt_entry);
				}
			} else {
				assert(txe && txe->cq_entry.flags & FI_READ);
				/*
				 * efa_proto_txe_report_completion() honors
				 * EFA_PROTO_TXE_NO_COMPLETION and
				 * EFA_PROTO_TXE_NO_COUNTER, so a txe whose
				 * error was already returned synchronously
				 * (both flags, set by
				 * efa_proto_rma_generic_readmsg()) stays
				 * appropriately silent here.
				 */
				efa_proto_txe_report_completion(txe);
			}

			efa_proto_txe_release(txe);
		}
	} else {
		assert(x_entry_type == EFA_PROTO_RXE);
		rxe = context_pkt_entry->ope;

		if (rxe->cts_post_err) {
			efa_proto_rxe_finish_cts_post_error(rxe);
			return;
		}

		/*
		 * A long-read posts multiple READ WRs on one rxe; on a
		 * source-MR cancel some fail and some succeed. The failed
		 * one(s) marked the rxe peer-aborted, so a sibling that
		 * still succeeds must NOT take the EOR / recv-completed path
		 * (it would post a spurious EOR and a bogus success). The
		 * error completion and free are deferred to the drain helper,
		 * run here in case this is the last reference.
		 */
		if (rxe->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING) {
			efa_proto_rxe_release_peer_abort_if_drained(rxe);
			return;
		}

		rxe->bytes_read_completed += rma_context_pkt->seg_size;
		assert(rxe->bytes_read_completed <= rxe->bytes_read_total_len);
		if (rxe->bytes_read_completed == rxe->bytes_read_total_len) {
			efa_proto_tracepoint(read_completed,
				    rxe->msg_id, (size_t) rxe->cq_entry.op_context,
				    rxe->total_len, (size_t) rxe);
			err = efa_proto_ope_post_send_or_queue(rxe, EFA_PROTO_EOR_PKT);
			if (OFI_UNLIKELY(err)) {
				EFA_WARN(FI_LOG_CQ,
					"Posting of EOR failed! op %u, tx_id %u, rx_id %u, err=%s(%d)\n",
					rxe->op, rxe->tx_id, rxe->rx_id,
					fi_strerror(-err), -err);
				efa_proto_rxe_handle_error(rxe, -err, FI_EFA_ERR_PKT_POST);
				efa_proto_rxe_release(rxe);
				return;
			}

			rxe->internal_flags |= EFA_PROTO_RXE_ACK_IN_FLIGHT;
			rxe->bytes_received += rxe->bytes_read_completed;
			rxe->bytes_copied += rxe->bytes_read_completed;
			if (rxe->bytes_copied == rxe->total_len) {
				efa_proto_ope_handle_recv_completed(rxe);
			} else if(rxe->bytes_copied + rxe->bytes_queued_blocking_copy == rxe->total_len) {
				efa_proto_ep_flush_queued_blocking_copy_to_hmem(context_pkt_entry->ep);
			}
		}
	}
}

/**
 * @brief Handle the completion of a device RDMA read or write
 *
 * The packet is never sent; it only serves as the context of the RDMA
 * operation. This handler updates the progress of the operation that owns the
 * packet, finishes that operation once all of its data has been transferred,
 * and releases the packet.
 *
 * @param[in,out]	context_pkt_entry	RMA context packet
 * @return		0; the packet is always released
 */
ssize_t efa_proto_pke_handle_rma_completion(struct efa_proto_pke *context_pkt_entry)
{
	struct efa_proto_ope *txe = NULL;
	struct efa_proto_rma_context_pkt *rma_context_pkt;

	assert(efa_proto_pke_get_base_hdr(context_pkt_entry)->version == EFA_PROTO_PROTOCOL_VERSION);

	/* pkt_entry->peer can be NULL for a local read operation, which shouldn't be ignored. */
	if (!context_pkt_entry->peer && !(context_pkt_entry->flags & EFA_PROTO_PKE_LOCAL_READ)) {
		EFA_WARN(FI_LOG_CQ, "ignoring rma completion of a packet to a removed peer.\n");
		efa_proto_pke_release_tx(context_pkt_entry);
		return 0;
	}

	if (OFI_UNLIKELY(context_pkt_entry->flags & EFA_PROTO_PKE_RNR_RETRANSMIT) &&
	    context_pkt_entry->peer)
		efa_proto_pke_reset_rnr_backoff(context_pkt_entry);

	rma_context_pkt = (struct efa_proto_rma_context_pkt *)context_pkt_entry->wiredata;

	switch (rma_context_pkt->context_type) {
	case EFA_PROTO_RDMA_WRITE_CONTEXT:
		txe = context_pkt_entry->ope;
		txe->bytes_write_completed += rma_context_pkt->seg_size;
		if (txe->bytes_write_completed == txe->bytes_write_total_len) {
			if (txe->fi_flags & FI_COMPLETION)
				efa_proto_txe_report_completion(txe);
			else if (!(txe->internal_flags & EFA_PROTO_TXE_NO_COUNTER))
				efa_cntr_report_tx_completion(&context_pkt_entry->ep->base_ep.util_ep, txe->cq_entry.flags);
			efa_proto_txe_release(txe);
		}
		break;
	case EFA_PROTO_RDMA_READ_CONTEXT:
		efa_proto_pke_handle_rma_read_completion(context_pkt_entry);
		break;
	default:
		EFA_WARN(FI_LOG_CQ, "invalid rma_context_type in EFA_PROTO_RMA_CONTEXT_PKT %d\n",
			rma_context_pkt->context_type);
		assert(0 && "invalid EFA_PROTO_RMA_CONTEXT_PKT rma_context_type\n");
	}

	efa_proto_pke_release_tx(context_pkt_entry);
	return 0;
}

/*  EOR packet related functions */
int efa_proto_pke_init_eor(struct efa_proto_pke *pkt_entry, struct efa_proto_ope *rxe)
{
	struct efa_proto_eor_hdr *eor_hdr;

	eor_hdr = (struct efa_proto_eor_hdr *)pkt_entry->wiredata;
	eor_hdr->type = EFA_PROTO_EOR_PKT;
	eor_hdr->version = EFA_PROTO_PROTOCOL_VERSION;
	eor_hdr->flags = 0;
	eor_hdr->send_id = rxe->tx_id;
	eor_hdr->recv_id = rxe->rx_id;
	eor_hdr->flags |= EFA_PROTO_PKT_CONNID_HDR;
	eor_hdr->connid = efa_proto_ep_raw_addr(rxe->ep)->qkey;
	pkt_entry->pkt_size = sizeof(struct efa_proto_eor_hdr);
	pkt_entry->peer = rxe->peer;
	efa_proto_pke_set_ope(pkt_entry, rxe);
	pkt_entry->handle_pke = &efa_proto_pke_handle_eor_send_completion;
	return 0;
}

ssize_t efa_proto_pke_handle_eor_send_completion(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *rxe;

	rxe = pkt_entry->ope;
	assert(rxe && rxe->rx_id == efa_proto_pke_get_eor_hdr(pkt_entry)->recv_id);

	if (rxe->bytes_copied == rxe->total_len) {
		efa_proto_rxe_release(rxe);
	} else {
		rxe->internal_flags &= ~EFA_PROTO_RXE_ACK_IN_FLIGHT;
	}

	efa_proto_pke_release_tx(pkt_entry);
	return 0;
}

/*  Read NACK packet related functions */
int efa_proto_pke_init_read_nack(struct efa_proto_pke *pkt_entry, struct efa_proto_ope *rxe)
{
	struct efa_proto_read_nack_hdr *nack_hdr;

	nack_hdr = (struct efa_proto_read_nack_hdr *)pkt_entry->wiredata;
	nack_hdr->type = EFA_PROTO_READ_NACK_PKT;
	nack_hdr->version = EFA_PROTO_PROTOCOL_VERSION;
	nack_hdr->flags = 0;
	nack_hdr->send_id = rxe->tx_id;
	nack_hdr->recv_id = rxe->rx_id;
	nack_hdr->flags |= EFA_PROTO_PKT_CONNID_HDR;
	nack_hdr->connid = efa_proto_ep_raw_addr(rxe->ep)->qkey;
	pkt_entry->pkt_size = sizeof(struct efa_proto_read_nack_hdr);
	pkt_entry->peer = rxe->peer;
	efa_proto_pke_set_ope(pkt_entry, rxe);
	pkt_entry->handle_pke = &efa_proto_pke_handle_read_nack_send_completion;
	return 0;
}

/**
 * @brief Handle the send completion of a READ_NACK packet.
 *
 * A message continues on the same rxe, which the long CTS REQ finds by
 * msg_id. A write continues on a new rxe allocated for the long CTS RTW, so
 * the rxe that sent the NACK is released once it has drained.
 */
ssize_t efa_proto_pke_handle_read_nack_send_completion(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *rxe = pkt_entry->ope;

	efa_proto_pke_release_tx(pkt_entry);

	if (rxe->op == ofi_op_write && rxe->efa_outstanding_tx_ops == 0 &&
	    !(rxe->internal_flags & EFA_PROTO_OPE_QUEUED_FLAGS))
		efa_proto_rxe_release(rxe);

	return 0;
}

/*
 *   Sender handles the read NACK from receiver when receiver has failed to register the receive buffer
 */
void efa_proto_pke_handle_read_nack_recv(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_read_nack_hdr *nack_hdr;
	struct efa_proto_ope *txe;
	bool delivery_complete_requested;
	ssize_t err;

	nack_hdr = (struct efa_proto_read_nack_hdr *) pkt_entry->wiredata;

	txe = efa_proto_ep_live_txe_from_id(pkt_entry->ep, nack_hdr->send_id);
	if (!txe) {
		EFA_PROTO_GET_PKE_PEER_ADDR_STR(pkt_entry, peer_addr_str);
		EFA_INFO(FI_LOG_CQ,
			 "READ_NACK send_id %u recv_id %u from peer %s names a send that is no longer live, dropping it\n",
			 nack_hdr->send_id, nack_hdr->recv_id, peer_addr_str);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	if (txe->state == EFA_PROTO_OPE_ERR) {
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	efa_proto_txe_release_read_msg_slot(txe);

	efa_proto_pke_release_rx(pkt_entry);
	txe->internal_flags |= EFA_PROTO_OPE_READ_NACK;

	delivery_complete_requested = txe->fi_flags & FI_DELIVERY_COMPLETE;

	if (txe->op == ofi_op_write) {
		EFA_INFO(FI_LOG_EP_CTRL,
			 "Sender fallback to emulated long CTS write "
			 "protocol because p2p is not available\n");
		txe->req_pkt_type = delivery_complete_requested ?
				EFA_PROTO_DC_LONGCTS_RTW_PKT :
				EFA_PROTO_LONGCTS_RTW_PKT;
		txe->proto = &efa_proto_proto_longcts_write;
		err = efa_proto_ope_post_send_or_queue(txe, txe->req_pkt_type);
		if (OFI_UNLIKELY(err)) {
			EFA_WARN(FI_LOG_EP_CTRL,
				 "READ_NACK fallback: posting pkt type %u failed, op %u, ope id %u: %s\n",
				 txe->req_pkt_type, txe->op,
				 efa_proto_ope_get_ope_id(txe), fi_strerror(-err));
			if (!efa_proto_txe_handle_error(txe, -err, FI_EFA_ERR_PKT_POST))
				efa_proto_txe_release_error_if_drained(txe);
		}
	} else {
		EFA_INFO(FI_LOG_EP_CTRL,
			 "Sender fallback to long CTS %s "
			 "protocol because memory registration limit "
			 "was reached on the receiver\n",
			 (txe->op == ofi_op_tagged) ? "tagged" : "untagged");
		/* Continue the message with the long CTS protocol. */
		txe->req_pkt_type =
			(delivery_complete_requested ?
				 efa_proto_proto_longcts.req_pkt_type_dc :
				 efa_proto_proto_longcts.req_pkt_type) +
			efa_proto_proto_get_tagged(txe);
		txe->proto = &efa_proto_proto_longcts;
		err = efa_proto_ope_post_send_or_queue(txe, txe->req_pkt_type);
		if (OFI_UNLIKELY(err)) {
			EFA_WARN(FI_LOG_EP_CTRL,
				 "READ_NACK fallback: posting pkt type %u failed, msg_id %u: %s\n",
				 txe->req_pkt_type, txe->msg_id, fi_strerror(-err));
			if (!efa_proto_txe_handle_error(txe, -err, FI_EFA_ERR_PKT_POST))
				efa_proto_txe_release_error_if_drained(txe);
		}
	}
}

/* PEER_ERROR packet related functions */

/**
 * @brief Initialize an EFA_PROTO_PEER_ERROR_PKT packet entry's wiredata
 *
 * @param[out] pkt_entry   packet entry whose wiredata will be filled
 * @param[in]  msg_id      per-peer msg_id of the aborted transfer (always valid)
 * @param[in]  op_id       peer-owned ope id, or EFA_PROTO_OPE_ID_INVALID
 * @param[in]  emitter_ope_type  the emitting side's enum efa_proto_ope_type
 * @param[in]  prov_errno  the prov_errno that triggered the abort
 * @param[in]  connid      local endpoint's connection ID (qkey)
 * @return     0 on success
 */
int efa_proto_pke_init_peer_error(struct efa_proto_pke *pkt_entry,
				uint32_t msg_id, uint32_t op_id,
				uint32_t emitter_ope_type, int prov_errno,
				uint32_t connid)
{
	struct efa_proto_peer_error_hdr *err_hdr;

	err_hdr = efa_proto_pke_get_peer_error_hdr(pkt_entry);
	err_hdr->type = EFA_PROTO_PEER_ERROR_PKT;
	err_hdr->version = EFA_PROTO_PROTOCOL_VERSION;
	err_hdr->flags = EFA_PROTO_PKT_CONNID_HDR;
	err_hdr->msg_id = msg_id;
	err_hdr->op_id = op_id;
	err_hdr->emitter_ope_type = emitter_ope_type;
	err_hdr->prov_errno = (uint32_t) prov_errno;
	err_hdr->connid = connid;
	pkt_entry->pkt_size = sizeof(struct efa_proto_peer_error_hdr);
	return 0;
}

/**
 * @brief Initialize a PEER_ERROR_PKT from a aborted ope (rxe or txe).
 *
 * @param[out] pkt_entry packet entry whose wiredata will be filled
 * @param[in]  ope       failing ope; ope->type is serialized as emitter_ope_type
 * @return     0 on success
 */
int efa_proto_pke_init_peer_error_for_ope(struct efa_proto_pke *pkt_entry,
					struct efa_proto_ope *ope)
{
	uint32_t op_id = EFA_PROTO_OPE_ID_INVALID;
	uint32_t connid;

	if (ope->type == EFA_PROTO_RXE) {
		/* An aborting receiver in the read based protocols carries the
		 * peer's txe id, learned from the RTM, which the TX side needs
		 * to resolve its txe. It is still the sentinel if no RTM ever
		 * carried one. */
		op_id = ope->tx_id;
	} else {
		/* An aborting sender never learns the receiver's rxe id, so
		 * msg_id is the only key it can offer. */
		assert(ope->type == EFA_PROTO_TXE);
	}

	connid = efa_proto_ep_raw_addr(ope->ep)->qkey;

	efa_proto_pke_set_ope(pkt_entry, ope);
	pkt_entry->peer = ope->peer;
	pkt_entry->handle_pke = &efa_proto_pke_handle_peer_error_send_completion;
	return efa_proto_pke_init_peer_error(pkt_entry, ope->msg_id, op_id,
					   ope->type,
					   ope->peer_error_prov_errno, connid);
}

/**
 * @brief Handle the send completion of a PEER_ERROR packet.
 *
 * The ope that sent it is released once all of its outstanding sends drain.
 */
ssize_t efa_proto_pke_handle_peer_error_send_completion(struct efa_proto_pke *pkt_entry)
{
	assert(pkt_entry->ope);
	if (pkt_entry->ope->type == EFA_PROTO_RXE)
		efa_proto_rxe_release_peer_abort_if_drained(pkt_entry->ope);
	else
		efa_proto_txe_progress_peer_abort_if_drained(pkt_entry->ope);

	efa_proto_pke_release_tx(pkt_entry);
	return 0;
}

/**
 * @brief RX-side outcome for an inbound PEER_ERROR that names an rxe.
 *
 * Decided purely from the rxe's local state, never from the wire, because a
 * device TX error can fire after data landed: an already-completed recv is
 * dropped (no double completion), an unexpected rxe owes no completion and
 * is reaped, and a matched rxe completes FI_ECANCELED at WR drain.
 */
static void efa_proto_pke_peer_error_handle_rxe(struct efa_proto_ope *rxe,
						      int prov_errno)
{
	if (rxe->cts_post_err)
		return;

	if (rxe->internal_flags & EFA_PROTO_OPE_RECV_COMPLETED) {
		EFA_INFO(FI_LOG_CQ,
			 "PEER_ERROR names msg_id=%u whose recv already "
			 "completed; dropping (no double completion).\n",
			 rxe->msg_id);
		return;
	}

	if (rxe->state == EFA_PROTO_RXE_UNEXP) {
		/*
		 * No user op bound -> no CQ entry owed: release the buffered
		 * segments, then the rxe (efa_proto_rxe_release frees peer_rxe via
		 * free_entry, then release_internal).
		 */
		if (rxe->unexp_pkt) {
			efa_proto_pke_release_rx_list(rxe->unexp_pkt);
			rxe->unexp_pkt = NULL;
		}
		efa_proto_rxe_release(rxe);
		return;
	}

	/*
	 * Matched to a posted recv: owed a completion. Mark peer-aborted and
	 * attempt the drain-gated release (a no-op while any WR still
	 * references the rxe, e.g. an in-flight LONGCTS/RUNTREAD READ).
	 * A declined rxe is left alone and the packet is dropped.
	 */
	if (!efa_proto_rxe_mark_peer_aborted_if_needed(rxe, prov_errno)) {
		EFA_WARN(FI_LOG_CQ,
			 "PEER_ERROR resolved to rxe %p (op=%u), which is not "
			 "a two-sided recv. A PEER_ERROR is never emitted for "
			 "an emulated op.\n", rxe, rxe->op);
		efa_base_ep_write_eq_error(&rxe->ep->base_ep, FI_EIO,
					   FI_EFA_ERR_INVALID_PKT_TYPE);
		return;
	}
	efa_proto_rxe_release_peer_abort_if_drained(rxe);
}

/**
 * @brief find an rxe by msg_id on the peer's rxe_list.
 *
 * Only mulreq (medium/runtread) rxes are inserted into the rxe_map for
 * segment routing, but a msg_id-only PEER_ERROR still needs to find a
 * matched or unexpected rxe of any protocol -- e.g. an unexpected eager
 * message whose sender aborted after the data already landed.
 *
 * @param[in] peer    peer the PEER_ERROR arrived from
 * @param[in] msg_id  per-peer message id named by the PEER_ERROR
 * @return the rxe with a matching msg_id, or NULL if none exists
 */
static struct efa_proto_ope *
efa_proto_pke_peer_error_find_rxe_via_msg_id(struct efa_proto_peer *peer, uint32_t msg_id)
{
	struct efa_proto_ope *rxe;

	dlist_foreach_container(&peer->rxe_list, struct efa_proto_ope, rxe,
				peer_entry) {
		if (rxe->msg_id == msg_id)
			return rxe;
	}

	return NULL;
}

/**
 * @brief Receiver-side dispatcher for inbound EFA_PROTO_PEER_ERROR_PKT.
 *
 * A device TX error does not prove the data never reached the peer, so the
 * emitting side cannot dictate the cleanup; the outcome is decided here from
 * local state alone. The op_id hint is trusted only while its slot still
 * names this transfer, since pooled opes are freed and reused and acting on
 * a stale one would corrupt unrelated state. The TX side keeps no
 * msg_id->txe map, so the hint is required to resolve a txe; rxes resolve
 * via the msg_id-keyed rxe_map.
 *
 * @param[in] pkt_entry inbound PEER_ERROR_PKT to dispatch
 */
void efa_proto_pke_handle_peer_error_recv(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_peer_error_hdr *err_hdr = efa_proto_pke_get_peer_error_hdr(pkt_entry);
	struct efa_proto_ep *ep = pkt_entry->ep;
	struct efa_proto_ope *ope = NULL;

	EFA_INFO(FI_LOG_CQ,
		 "Received PEER_ERROR_PKT (msg_id=%u op_id=%u "
		 "emitter_ope_type=%d prov_errno=%d  %s)\n",
		 err_hdr->msg_id, err_hdr->op_id, err_hdr->emitter_ope_type, err_hdr->prov_errno,
		 efa_strerror(err_hdr->prov_errno));

	/*
	 * The transfer's receiver is aborting (emitter_ope_type == RXE): its
	 * RDMA READ failed. The wire carries our txe id, which the emitter
	 * learned from the RTM, so trust it only if it still resolves to a
	 * live txe of the generation that created it and still to this
	 * transfer. An id the emitter never learned is the sentinel, which
	 * resolves to nothing, and either way an unresolved hint means the txe
	 * already cleaned up locally so the packet is dropped. Never fall
	 * through to msg_id resolution, because TX and RX msg_id spaces are
	 * independent counters and misrouting one into the receive reorder
	 * state would corrupt it.
	 */
	if (err_hdr->emitter_ope_type == EFA_PROTO_RXE) {
		ope = efa_proto_ep_live_txe_from_id(ep, err_hdr->op_id);
		if (ope && ope->msg_id == err_hdr->msg_id) {
			/*
			* PEER_ERROR is part of the two-sided msg/tagged MR-abort protocol.
			* Atomic TXEs have their own terminal-response lifetime and must not enter 
			* the peer-abort drain path.
			*/
			if (!efa_proto_ope_is_peer_abort_capable(ope)) {
				EFA_INFO(FI_LOG_CQ,
					 "PEER_ERROR names txe %p with unsupported peer-abort op=%u; dropping.\n",
					 ope, ope->op);
				goto out;
			}

			if (ope->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING) {
				EFA_INFO(FI_LOG_CQ,
					 "PEER_ERROR for a txe already "
					 "peer-aborting; dropping.\n");
				goto out;
			}

			/*
			 * A PEER_ERROR is sent in place of the EOR, so
			 * mirror the EOR recv bookkeeping the success
			 * path would have done.
			 */
			efa_proto_txe_release_read_msg_slot(ope);

			/*
			 * Mark aborted and EMITTED (we owe no PEER_ERROR
			 * back), then let handle_error drive the
			 * drain-gated TX error completion once every WR
			 * referencing this txe has drained (e.g. a
			 * RUNTREAD whose runt sends are still
			 * outstanding).
			 */
			ope->internal_flags |= EFA_PROTO_OPE_PEER_ABORT_PENDING |
					       EFA_PROTO_PEER_ERROR_EMITTED_OR_SKIPPED;
			efa_proto_txe_handle_error(ope, FI_ECANCELED,
						 FI_EFA_ERR_PEER_ABORTED);
			goto out;
		}
		EFA_INFO(FI_LOG_CQ,
			 "PEER_ERROR for a txe that has already cleaned up, "
			 "dropping PEER_ERROR packet.\n");
		goto out;
	}

	/*
	 * The transfer's sender is aborting (emitter_ope_type == TXE). The
	 * sender never learns the receiver's rxe id, so the packet carries no
	 * usable hint and the rxe is resolved from local state by msg_id.
	 */
	assert(err_hdr->emitter_ope_type == EFA_PROTO_TXE);
	assert(pkt_entry->peer);

	ope = efa_proto_rxe_map_lookup(&pkt_entry->peer->rxe_map, err_hdr->msg_id);
	if (ope && ope->type == EFA_PROTO_RXE) {
		efa_proto_pke_peer_error_handle_rxe(ope, err_hdr->prov_errno);
		goto out;
	}

	/*
	 * rxe_map only holds mulreq rxes; fall back to scanning the peer's
	 * rxe_list so non-mulreq rxes are found too (e.g. an unexpected
	 * eager rxe must be reaped so the aborted message does not stay
	 * matchable by a later recv).
	 */
	ope = efa_proto_pke_peer_error_find_rxe_via_msg_id(pkt_entry->peer, err_hdr->msg_id);
	if (ope) {
		efa_proto_pke_peer_error_handle_rxe(ope, err_hdr->prov_errno);
		goto out;
	}

	/*
	 * No rxe found for this msg_id: it is in exactly one of three states -- fully
	 * processed (clean drop), buffered out-of-order (mark the buffered
	 * segment aborted), or never arrived (queue an abort marker so the
	 * reorder window slides past it). efa_proto_peer_queue_aborted_msg_marker()
	 * handles whichever applies and consumes pkt_entry -- do not touch it
	 * afterward.
	 */
	(void) efa_proto_peer_queue_aborted_msg_marker(pkt_entry->peer, ep, pkt_entry, err_hdr->msg_id);
	return;

out:
	efa_proto_pke_release_rx(pkt_entry);
}

/* receipt packet related functions */
int efa_proto_pke_init_receipt(struct efa_proto_pke *pkt_entry, struct efa_proto_ope *rxe)
{
	struct efa_proto_receipt_hdr *receipt_hdr;

	receipt_hdr = efa_proto_pke_get_receipt_hdr(pkt_entry);
	receipt_hdr->type = EFA_PROTO_RECEIPT_PKT;
	receipt_hdr->version = EFA_PROTO_PROTOCOL_VERSION;
	receipt_hdr->flags = 0;
	receipt_hdr->tx_id = rxe->tx_id;
	receipt_hdr->msg_id = rxe->msg_id;
	receipt_hdr->flags |= EFA_PROTO_PKT_CONNID_HDR;
	receipt_hdr->connid = efa_proto_ep_raw_addr(rxe->ep)->qkey;

	pkt_entry->pkt_size = sizeof(struct efa_proto_receipt_hdr);
	pkt_entry->peer = rxe->peer;
	efa_proto_pke_set_ope(pkt_entry, rxe);
	pkt_entry->handle_pke = &efa_proto_pke_handle_receipt_send_completion;

	return 0;
}

ssize_t efa_proto_pke_handle_receipt_send_completion(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *rxe;

	rxe = pkt_entry->ope;
	/*
	 * Clear ACK_IN_FLIGHT so the CTS send completion handler
	 * (efa_proto_pke_handle_cts_send_completion) can see that
	 * no ack is pending and proceed with release.
	 */
	rxe->internal_flags &= ~EFA_PROTO_RXE_ACK_IN_FLIGHT;
	/*
	 * Release the rxe if the CTS send completion has already
	 * arrived (efa_outstanding_tx_ops == 0). Otherwise, the
	 * CTS send completion handler will release it.
	 */
	if (rxe->efa_outstanding_tx_ops == 0)
		efa_proto_rxe_release(rxe);

	efa_proto_pke_release_tx(pkt_entry);
	return 0;
}

/* atomrsp packet related functions: init, handle_sent, handle_send_completion and recv
 *
 * initialize atomic response packet by creating a packet that hold original data
 * in rxe->iov. rxe->iov will then be changed by atomic operation.
 * release that packet entry until it is sent.
 */
int efa_proto_pke_init_atomrsp(struct efa_proto_pke *pkt_entry, struct efa_proto_ope *rxe)
{
	struct efa_proto_atomrsp_pkt *atomrsp_pkt;
	struct efa_proto_atomrsp_hdr *atomrsp_hdr;

	assert(rxe->atomrsp_data);
	pkt_entry->peer = rxe->peer;
	efa_proto_pke_set_ope(pkt_entry, rxe);

	atomrsp_pkt = (struct efa_proto_atomrsp_pkt *)pkt_entry->wiredata;
	atomrsp_hdr = &atomrsp_pkt->hdr;
	atomrsp_hdr->type = EFA_PROTO_ATOMRSP_PKT;
	atomrsp_hdr->version = EFA_PROTO_PROTOCOL_VERSION;
	atomrsp_hdr->flags = 0;
	atomrsp_hdr->recv_id = rxe->tx_id;
	atomrsp_hdr->seg_length = ofi_total_iov_len(rxe->iov, rxe->iov_count);
	atomrsp_hdr->flags |= EFA_PROTO_PKT_CONNID_HDR;
	atomrsp_hdr->connid = efa_proto_ep_raw_addr(rxe->ep)->qkey;
	assert(sizeof(struct efa_proto_atomrsp_hdr) + atomrsp_hdr->seg_length <= rxe->ep->mtu_size);
	/* rxe->atomrsp_data was filled in efa_proto_pke_handle_req_recv() */
	memcpy(atomrsp_pkt->data, rxe->atomrsp_data, atomrsp_hdr->seg_length);
	pkt_entry->pkt_size = sizeof(struct efa_proto_atomrsp_hdr) + atomrsp_hdr->seg_length;
	pkt_entry->handle_pke = &efa_proto_pke_handle_atomrsp_send_completion;
	return 0;
}

ssize_t efa_proto_pke_handle_atomrsp_send_completion(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *rxe;

	rxe = pkt_entry->ope;

	efa_proto_pke_release_tx(pkt_entry);
	assert(rxe->efa_outstanding_tx_ops == 0);
	efa_proto_rxe_release(rxe);
	return 0;
}

void efa_proto_pke_handle_atomrsp_recv(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_atomrsp_pkt *atomrsp_pkt = NULL;
	struct efa_proto_atomrsp_hdr *atomrsp_hdr = NULL;
	struct efa_proto_ope *txe = NULL;
	ssize_t ret;

	atomrsp_pkt = (struct efa_proto_atomrsp_pkt *)pkt_entry->wiredata;
	atomrsp_hdr = &atomrsp_pkt->hdr;
	if (pkt_entry->pkt_size < sizeof(*atomrsp_hdr)) {
		EFA_WARN(FI_LOG_CQ,
			 "ATOMRSP pkt_size %zu is smaller than its header size %zu, dropping it\n",
			 pkt_entry->pkt_size, sizeof(*atomrsp_hdr));
		efa_base_ep_write_eq_error(&pkt_entry->ep->base_ep, FI_ETRUNC,
			EFA_IO_COMP_STATUS_LOCAL_ERROR_BAD_LENGTH);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	txe = efa_proto_ep_live_txe_from_id(pkt_entry->ep, atomrsp_hdr->recv_id);
	if (!txe) {
		/*
		 * An asynchronous request-send error does not prove that the
		 * request failed to reach the peer. The local operation may have
		 * already reported that terminal error and released its TXE before
		 * the peer's ATOMRSP arrives. The application can reuse the result
		 * buffer after the error completion, so this stale response must
		 * not be applied as an internal error.
		 */
		EFA_INFO(FI_LOG_CQ,
			 "ATOMRSP names atomic ope id %" PRIu32 ", which is no longer live; dropping it\n",
			 atomrsp_hdr->recv_id);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	if (pkt_entry->pkt_size - sizeof(*atomrsp_hdr) != atomrsp_hdr->seg_length ||
	    ofi_total_iov_len(txe->atomic_ex.resp_iov, txe->atomic_ex.resp_iov_count) != atomrsp_hdr->seg_length)
		ret = -FI_ETRUNC;
	else
		ret = efa_copy_to_hmem_iov(txe->atomic_ex.result_desc, txe->atomic_ex.resp_iov,
	                           txe->atomic_ex.resp_iov_count, atomrsp_pkt->data,
	                           atomrsp_hdr->seg_length);
	if (OFI_UNLIKELY(ret < 0)) {
		efa_proto_txe_handle_error(txe, -ret,ret == -FI_ETRUNC ? EFA_IO_COMP_STATUS_LOCAL_ERROR_BAD_LENGTH : FI_EFA_ERR_RXE_COPY);
		txe->internal_flags |= EFA_PROTO_TXE_REMOTE_ACK_RECEIVED;
		if (efa_proto_txe_with_remote_ack_ready_for_release(txe))
			efa_proto_txe_release(txe);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	efa_proto_txe_report_completion(txe);

	/*
	 * Mark that the remote response (ATOMRSP) has arrived.
	 * The txe is released either here or in
	 * efa_proto_pke_handle_send_completion() for the
	 * FETCH_RTA/COMPARE_RTA packet, whichever happens last.
	 * Release here if the send completion already arrived.
	 */
	txe->internal_flags |= EFA_PROTO_TXE_REMOTE_ACK_RECEIVED;
	if (efa_proto_txe_with_remote_ack_ready_for_release(txe))
		efa_proto_txe_release(txe);
	efa_proto_pke_release_rx(pkt_entry);
}
