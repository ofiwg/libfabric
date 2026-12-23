/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include <assert.h>
#include "efa.h"
#include "efa_cntr.h"
#include "efa_proto_msg_fiops.h"
#include "efa_proto_rma_fiops.h"
#include "efa_proto_atomic_fiops.h"
#include "efa_proto_pke_cmd.h"
#include "efa_proto_pke_nonreq.h"
#include "efa_proto_tracepoint.h"
#include "efa_proto_pke_req.h"
#include "efa_proto_pkt_type.h"
#include "efa_proto_mr.h"
#include "efa_proto_cq.h"
#include "efa_proto_iface.h"
#include "protocols/efa_proto_atomic.h"
#include "protocols/efa_proto_longcts.h"
#include "protocols/efa_proto_longcts_write.h"
#include "protocols/efa_proto_device_read.h"
#include "protocols/efa_proto_longcts_rtr.h"
#include "protocols/efa_proto_short_rtr.h"

void efa_proto_txe_construct_common(struct efa_proto_ope *txe,
				  struct efa_proto_ep *ep,
				  struct efa_proto_peer *peer,
				  const struct fi_msg *msg,
				  uint32_t op, uint64_t fi_flags,
				  uint32_t internal_flags)
{
	txe->ep = ep;
	txe->type = EFA_PROTO_TXE;
	txe->op = op;
	txe->local_ope_id = efa_proto_ope_get_ope_id(txe);
	/* the receiver's id is only learned from its first CTS */
	txe->remote_ope_id = EFA_PROTO_OPE_ID_INVALID;
	txe->state = EFA_PROTO_TXE_REQ;
	txe->peer = peer;
	/* peer would be NULL for local read operation */
	if (txe->peer) {
		dlist_insert_tail(&txe->peer_entry, &txe->peer->txe_list);
	}

	txe->internal_flags = internal_flags;
	txe->msg_id = 0;
	txe->efa_outstanding_tx_ops = 0;
	dlist_init(&txe->queued_pkts);

	/* cq_entry on completion */
	txe->cq_entry.op_context = msg->context;
	txe->cq_entry.data = msg->data;
	txe->cq_entry.len = txe->total_len;
	txe->cq_entry.buf = OFI_LIKELY(txe->cq_entry.len > 0) ? txe->iov[0].iov_base : NULL;

	/* set flags */
	txe->fi_flags = efa_proto_msg_get_tx_flags(ep, fi_flags);
	dlist_init(&txe->entry);

	switch (op) {
	case ofi_op_tagged:
		txe->cq_entry.flags = FI_TRANSMIT | FI_MSG | FI_TAGGED;
		break;
	case ofi_op_write:
		txe->cq_entry.flags = FI_RMA | FI_WRITE;
		break;
	case ofi_op_read_req:
		txe->cq_entry.flags = FI_RMA | FI_READ;
		break;
	case ofi_op_msg:
		txe->cq_entry.flags = FI_TRANSMIT | FI_MSG;
		break;
	case ofi_op_atomic:
		txe->cq_entry.flags = (FI_WRITE | FI_ATOMIC);
		break;
	case ofi_op_atomic_fetch:
	case ofi_op_atomic_compare:
		txe->cq_entry.flags = (FI_READ | FI_ATOMIC);
		break;
	default:
		EFA_WARN(FI_LOG_CQ, "invalid operation type\n");
		assert(0);
	}

	efa_proto_domain_ope_list_lock(efa_proto_ep_proto_domain(ep));
	dlist_insert_tail(&txe->ep_entry, &ep->base_ep.ope_list);
	efa_proto_domain_ope_list_unlock(efa_proto_ep_proto_domain(ep));
}

void efa_proto_txe_construct(struct efa_proto_ope *txe,
			   struct efa_proto_ep *ep,
			   struct efa_proto_peer *peer,
			   const struct fi_msg *msg,
			   uint32_t op, struct efa_proto_iface *proto,
			   uint64_t fi_flags, uint32_t internal_flags)
{
	efa_proto_txe_init_buffers(ep, msg, txe);
	txe->proto = proto;
	assert(proto->fill_txe);
	proto->fill_txe(txe, ep, peer, msg, op, fi_flags, internal_flags);
	txe->req_pkt_type = 0;
}

#if ENABLE_DEBUG
static void efa_proto_ope_remove_pending_recv(struct efa_proto_ope *ope)
{
	struct efa_proto_ep *ep = ope->ep;

	if (dlist_entry_in_list(&ep->ope_recv_list, &ope->pending_recv_entry)) {
		dlist_remove(&ope->pending_recv_entry);
		assert(ep->pending_recv_counter > 0);
		ep->pending_recv_counter--;
	}
}
#endif

/**
 * @brief Close the MR the provider registered for one of an ope's iovs
 */
void efa_proto_ope_close_mr(struct efa_proto_ope *ope, size_t i)
{
	int err;

	assert(ope->mr[i]);
	err = fi_close((struct fid *)ope->mr[i]);
	if (OFI_UNLIKELY(err)) {
		EFA_WARN(FI_LOG_CQ, "mr dereg failed. err=%d\n", err);
		efa_base_ep_write_eq_error(&ope->ep->base_ep, err, FI_EFA_ERR_MR_DEREG);
	}

	ope->mr[i] = NULL;
	ope->desc[i] = NULL;
}

/**
 * @brief Whether a txe is an emulated read, the only txe that receives its
 * data as packets
 */
static inline bool
efa_proto_txe_is_emulated_read(const struct efa_proto_ope *txe)
{
	assert(txe->type == EFA_PROTO_TXE);
	return txe->proto == &efa_proto_short_rtr ||
	       txe->proto == &efa_proto_longcts_rtr;
}

void efa_proto_txe_release(struct efa_proto_ope *txe)
{
	uint8_t gen;
	struct dlist_entry *tmp;
	struct efa_proto_pke *pkt_entry;

	efa_proto_txe_release_read_msg_slot(txe);

#if ENABLE_DEBUG
	efa_proto_ope_remove_pending_recv(txe);
#endif

	assert(txe->proto);
	if (txe->proto->release_txe)
		txe->proto->release_txe(txe);

	/* txe->peer would be NULL for local read operation */
	if (txe->peer)
		dlist_remove(&txe->peer_entry);

	efa_proto_ope_close_mrs(txe);

	efa_proto_domain_ope_list_lock(efa_proto_ep_proto_domain(txe->ep));
	dlist_remove(&txe->ep_entry);
	efa_proto_domain_ope_list_unlock(efa_proto_ep_proto_domain(txe->ep));

	/**
	 * Make sure the entry is removed
	 * from ope_longcts_list when the ope
	 * is released for whatever reasons.
	 * Skip removal if receipt was already processed
	 * (which would have already removed it from the list).
	 */
	if (txe->state == EFA_PROTO_OPE_SEND &&
	    !(txe->internal_flags & EFA_PROTO_TXE_REMOTE_ACK_RECEIVED))
		dlist_remove(&txe->entry);

	dlist_foreach_container_safe(&txe->queued_pkts,
				     struct efa_proto_pke,
				     pkt_entry, entry, tmp) {
		efa_proto_pke_release_tx(pkt_entry);
	}

	if (efa_proto_txe_is_emulated_read(txe))
		efa_proto_ep_purge_queued_blocking_copy(
			txe, efa_proto_ope_recv_progress(txe));

	if (txe->internal_flags & EFA_PROTO_OPE_QUEUED_FLAGS) {
		dlist_remove(&txe->queued_entry);
		txe->internal_flags &= ~EFA_PROTO_OPE_QUEUED_FLAGS;
	}

	/* Bump the slot generation so any id this txe handed the peer stops
	 * resolving, and carry it across the poisoning: it is the only thing
	 * that tells such an id from one naming the slot's next occupant. */
	gen = txe->gen + 1;
#ifdef ENABLE_EFA_POISONING
	efa_proto_poison_mem_region(txe, sizeof(union efa_proto_txe_slot));
#endif
	txe->gen = gen;
	ofi_buf_free(txe);
}

void efa_proto_txe_release_error_if_drained(struct efa_proto_ope *txe)
{
	if (!efa_proto_txe_releases_on_error(txe) ||
	    (txe->internal_flags & EFA_PROTO_OPE_QUEUED_FLAGS) ||
	    txe->efa_outstanding_tx_ops || !dlist_empty(&txe->queued_pkts))
		return;

	efa_proto_txe_release(txe);
}

/**
 * @brief Continue a drained txe's operation on a new txe of another protocol.
 *
 * Releases the txe, which bumps its slot generation so its id stops
 * resolving, and constructs a new txe in the same pool slot. The new
 * txe takes over the operation: its buffers, MRs, completion context, tag,
 * msg_id and flags. It has a new ope_id, which the peer learns from the new
 * protocol's REQ packet.
 *
 * @param[in]	txe		txe with no packet in flight or queued
 * @param[in]	proto		protocol the operation continues with
 * @param[in]	req_pkt_type	REQ packet type the new txe sends
 * @return the new txe
 */
static struct efa_proto_ope *
efa_proto_txe_switch_protocol(struct efa_proto_ope *txe,
			    struct efa_proto_iface *proto,
			    uint32_t req_pkt_type)
{
	struct efa_proto_ep *ep = txe->ep;
	struct efa_proto_rma_target old_rma = {0};
	int old_peer_error_prov_errno = 0;
	struct efa_proto_ope *new_txe;
	struct efa_proto_ope old;
	struct fi_msg msg = {0};
	size_t i;

	assert(txe->type == EFA_PROTO_TXE);
	assert(efa_proto_ope_drained(txe));
	assert(dlist_empty(&txe->queued_pkts));

	old = *txe;
	/* a long read write continues as a long CTS write to the same iovs */
	if (proto == &efa_proto_longcts_write)
		old_rma = *efa_proto_txe_rma(txe);
	else
		old_peer_error_prov_errno =
			efa_proto_txe_msg(txe)->peer_error_prov_errno;

	/* the new txe owns the MRs, so release must not close them */
	for (i = 0; i < txe->iov_count; i++)
		txe->mr[i] = NULL;

	efa_proto_txe_release(txe);

	/* the free list is LIFO, so this gets back the slot just released */
	new_txe = ofi_buf_alloc(ep->base_ep.txe_pool);
	assert(new_txe == txe);

	/* efa_proto_txe_construct_common() reads the buffers, so fill them first */
	new_txe->iov_count = old.iov_count;
	memcpy(new_txe->iov, old.iov, sizeof(old.iov));
	new_txe->total_len = old.total_len;
	memcpy(new_txe->desc, old.desc, sizeof(old.desc));
	memcpy(new_txe->desc_gen, old.desc_gen, sizeof(old.desc_gen));
	memcpy(new_txe->mr, old.mr, sizeof(old.mr));

	msg.context = old.cq_entry.op_context;
	msg.data = old.cq_entry.data;
	new_txe->proto = proto;
	proto->fill_txe(new_txe, ep, old.peer, &msg, old.op, old.fi_flags,
			old.internal_flags);

	new_txe->fi_flags = old.fi_flags;
	new_txe->cq_entry.tag = old.cq_entry.tag;
	new_txe->state = old.state;
	new_txe->msg_id = old.msg_id;
	new_txe->remote_ope_id = old.remote_ope_id;
	if (proto == &efa_proto_longcts_write)
		*efa_proto_txe_rma(new_txe) = old_rma;
	else
		efa_proto_txe_msg(new_txe)->peer_error_prov_errno =
			old_peer_error_prov_errno;
	new_txe->req_pkt_type = req_pkt_type;

	return new_txe;
}

/**
 * @brief Continue a txe that received a READ_NACK on the long CTS protocol.
 *
 * Moves the operation to a new txe of the long CTS (or long CTS write)
 * protocol and posts its REQ. The txe must have drained, so no packet of the
 * read protocol still refers to it. The long CTS message continues from the
 * bytes the read protocol sent and had acked.
 *
 * @param[in,out]	txe		drained txe with EFA_PROTO_OPE_READ_NACK
 *					set, continued in place as a txe of
 *					the new protocol
 * @param[in]		bytes_sent	bytes of the message the txe sent
 * @param[in]		bytes_acked	bytes of the message the txe had acked
 */
void efa_proto_txe_continue_after_read_nack(struct efa_proto_ope *txe,
					    uint64_t bytes_sent,
					    uint64_t bytes_acked)
{
	struct efa_proto_iface *proto;
	uint32_t req_pkt_type;
	bool delivery_complete_requested;
	ssize_t err;

	assert(txe->internal_flags & EFA_PROTO_OPE_READ_NACK);
	assert(efa_proto_ope_drained(txe));

	delivery_complete_requested = txe->fi_flags & FI_DELIVERY_COMPLETE;

	if (txe->op == ofi_op_write) {
		EFA_INFO(FI_LOG_EP_CTRL,
			 "Sender fallback to emulated long CTS write "
			 "protocol because p2p is not available\n");
		proto = &efa_proto_longcts_write;
		req_pkt_type = delivery_complete_requested ?
				EFA_PROTO_DC_LONGCTS_RTW_PKT :
				EFA_PROTO_LONGCTS_RTW_PKT;
	} else {
		EFA_INFO(FI_LOG_EP_CTRL,
			 "Sender fallback to long CTS %s "
			 "protocol because memory registration limit "
			 "was reached on the receiver\n",
			 (txe->op == ofi_op_tagged) ? "tagged" : "untagged");
		proto = &efa_proto_longcts;
		req_pkt_type = (delivery_complete_requested ?
					proto->req_pkt_type_dc :
					proto->req_pkt_type) +
			       efa_proto_get_tagged(txe);
	}

	txe = efa_proto_txe_switch_protocol(txe, proto, req_pkt_type);
	assert(txe->op != ofi_op_write || (!bytes_sent && !bytes_acked));
	if (txe->op != ofi_op_write)
		efa_proto_longcts_set_sent(txe, bytes_sent, bytes_acked);
	err = efa_proto_ope_post_send_or_queue(txe, txe->req_pkt_type);
	if (OFI_UNLIKELY(err)) {
		if (txe->op == ofi_op_write)
			EFA_WARN(FI_LOG_EP_CTRL,
				 "READ_NACK fallback: posting pkt type %u failed, op %u, ope id %u: %s\n",
				 txe->req_pkt_type, txe->op,
				 efa_proto_ope_get_ope_id(txe), fi_strerror(-err));
		else
			EFA_WARN(FI_LOG_EP_CTRL,
				 "READ_NACK fallback: posting pkt type %u failed, msg_id %u: %s\n",
				 txe->req_pkt_type, txe->msg_id, fi_strerror(-err));
		if (!efa_proto_txe_handle_error(txe, -err, FI_EFA_ERR_PKT_POST))
			efa_proto_txe_release_error_if_drained(txe);
	}
}

/**
 * @brief Release the efa specific resources in efa_proto_rxe
 *
 * @param rxe efa_proto_ope
 */
void efa_proto_rxe_release_internal(struct efa_proto_ope *rxe)
{
	struct efa_proto_rxe_msg *msg_rxe;
	struct efa_proto_pke *pkt_entry;
	struct dlist_entry *tmp;
	uint8_t gen;

#if ENABLE_DEBUG
	efa_proto_ope_remove_pending_recv(rxe);
#endif

	if (rxe->peer)
		dlist_remove(&rxe->peer_entry);

	efa_proto_domain_ope_list_lock(efa_proto_ep_proto_domain(rxe->ep));
	dlist_remove(&rxe->ep_entry);
	efa_proto_domain_ope_list_unlock(efa_proto_ep_proto_domain(rxe->ep));

	/**
	 * Make sure the entry is removed
	 * from ope_longcts_list when the ope
	 * is released for whatever reasons.
	 */
	if (rxe->state == EFA_PROTO_OPE_SEND)
		dlist_remove(&rxe->entry);

	if (efa_proto_rxe_is_msg(rxe)) {
		msg_rxe = efa_proto_rxe_msg(rxe);
		if (msg_rxe->rxe_map)
			efa_proto_rxe_map_remove(msg_rxe->rxe_map,
						 rxe->msg_id, rxe);
	}

	assert(rxe->proto);
	if (rxe->proto->release_rxe)
		rxe->proto->release_rxe(rxe);

	/*
	 * Drop any deferred blocking copies that still reference this rxe. The
	 * per-endpoint copy batch outlives a single transfer, so an rxe torn
	 * down early (e.g. peer-aborted) can leave held packets pointing at it;
	 * purging here keeps a later flush from touching the freed rxe.
	 */
	if (efa_proto_rxe_has_receiver(rxe))
		efa_proto_ep_purge_queued_blocking_copy(
			rxe, efa_proto_rxe_recv_progress(rxe));

	efa_proto_ope_close_mrs(rxe);

	dlist_foreach_container_safe(&rxe->queued_pkts,
				     struct efa_proto_pke,
				     pkt_entry, entry, tmp)
		efa_proto_pke_release_tx(pkt_entry);

	if (rxe->internal_flags & EFA_PROTO_OPE_QUEUED_FLAGS) {
		dlist_remove(&rxe->queued_entry);
		rxe->internal_flags &= ~EFA_PROTO_OPE_QUEUED_FLAGS;
	}

	/* carried across the poisoning for the same reason as a txe's */
	gen = rxe->gen + 1;
#ifdef ENABLE_EFA_POISONING
	efa_proto_poison_mem_region(rxe, sizeof(union efa_proto_rxe_slot));
#endif
	rxe->gen = gen;
	ofi_buf_free(rxe);
}

void efa_proto_rxe_release(struct efa_proto_ope *rxe)
{
	struct efa_proto_rxe_msg *msg_rxe;
	struct fid_peer_srx *peer_srx;

	/* release the resource created by util srx */
	if (efa_proto_rxe_is_msg(rxe)) {
		msg_rxe = efa_proto_rxe_msg(rxe);
		if (msg_rxe->peer_rxe) {
			peer_srx = efa_proto_ep_get_peer_srx(rxe->ep);
			peer_srx->owner_ops->free_entry(msg_rxe->peer_rxe);
			msg_rxe->peer_rxe = NULL;
		}
	}

	/* release efa specific resources in rxe */
	efa_proto_rxe_release_internal(rxe);
}

void efa_proto_rxe_release_control_error_if_drained(struct efa_proto_ope *rxe, int pkt_type){
	assert(rxe->type == EFA_PROTO_RXE);

	if (rxe->state != EFA_PROTO_OPE_ERR)
		return;

	switch (pkt_type) {
	case EFA_PROTO_EOR_PKT:
	case EFA_PROTO_RECEIPT_PKT:
		rxe->internal_flags &= ~EFA_PROTO_RXE_ACK_IN_FLIGHT;
		break;
	case EFA_PROTO_READ_NACK_PKT:
	case EFA_PROTO_CTS_PKT:
		break;
	default:
		return;
	}

	if ((rxe->internal_flags & (EFA_PROTO_OPE_PEER_ABORT_PENDING | EFA_PROTO_OPE_QUEUED_FLAGS)) ||
	    rxe->efa_outstanding_tx_ops || !dlist_empty(&rxe->queued_pkts))
		return;

	efa_proto_rxe_release(rxe);
}

/**
 * @brief try to fill the desc field of an ope by memory registration
 *
 * The desc field of ope contains the memory descriptors of
 * the user's data buffer.
 *
 * For EFA provider, a data buffer's memory descriptor is a pointer to an
 * efa_mr object, which contains the memory registration information
 * of the data buffer.
 *
 * EFA provider does not require user to provide a descriptor when
 * user's data buffer is on host memory (Though user can register
 * its buffer, and provide its descriptor as an optimization).
 *
 * However, there are a few occations that EFA device
 * require memory to be register with them:
 *
 * When EFA device is used to send data:
 *
 *   If a non-read based protocol (such as eager, meidum, longcts)
 *   is used, the send buffer must be registered with EFA device.
 *
 *   If a read based protocol is used, both send buffer
 *   and receive buffer must be registered with EFA device.
 *
 * Therefore, when user did not provide descriptors for the buffer(s),
 * EFA provider need to bridge the gap.
 *
 * On sender side:
 *
 * First, EFA provider can copy the user data to a pre-registered bounce
 * buffer, then send data from bounce buffer. (this happens when
 * EFA device is used, and eager protocol is used)
 *
 * Second, EFA provider can register the user's buffer and fill desc
 * (by calling this function). then send directly from send buffer.
 * Because of the high cost of memory registration, this happens
 * only when MR cache is available, which is checked by the caller
 * of this function on sender side. (this happens when
 * EFA device is used with non-eager protocols and
 *
 * This function is not guaranteed to fill all descriptors (which
 * is why the function name has try). When memory registration fail due
 * to limited resources, EFA provider may either fallback to
 * to use bounce buffer, or return -FI_EAGAIN to user and let
 * user run progress engine, which will release memory from
 * MR cache.
 *
 * On receiver side:
 *
 * The only occasion receiver buffer need to be registered is
 * when EFA device is used with a read base message protocol,
 * in which case this function is called for the registration.
 *
 * If the function did not fill desc due to temporarily out
 * of resource. EFA provider need to run progress engine to release
 * memory registration then retry.
 *
 * @param[in,out]	ope		contains the inforation of a TX/RX operation
 * @param[in]		mr_iov_start	the IOV index to start generating descriptors
 * @param[in]		access			the access flag for the memory registation.
 *
 */
void efa_proto_ope_try_fill_desc(struct efa_proto_ope *ope, int mr_iov_start, uint64_t access)
{
	struct efa_domain *domain;
	int i, err;

	for (i = mr_iov_start; i < ope->iov_count; ++i) {
		if (ope->desc[i])
			continue;

		if (OFI_UNLIKELY(ope->ep->base_ep.domain->mr_local))
			EFA_WARN(FI_LOG_EP_CTRL,
				 "No valid desc is provided, not compliant with FI_MR_LOCAL. "
				 "buf: %p len: %ld access: %#lx\n",
				 ope->iov[i].iov_base, ope->iov[i].iov_len, access);

		domain = efa_proto_ep_domain(ope->ep);
		err = efa_proto_mr_cache_regv(
			&domain->util_domain.domain_fid, ope->iov + i, 1,
			access, 0, 0, 0, &ope->mr[i], NULL);

		if (err) {
			EFA_WARN(FI_LOG_EP_CTRL,
				 "Failed to register internal buffer! buf: %p "
				 "len: %ld access: %#lx\n",
				 ope->iov[i].iov_base, ope->iov[i].iov_len,
				 access);

			ope->mr[i] = NULL;
		} else {
			ope->desc[i] = fi_mr_desc(ope->mr[i]);
		}
	}
	efa_proto_mr_gen_capture_in_ope_desc(ope);
}

int efa_proto_txe_prepare_to_be_read(struct efa_proto_ope *txe, struct fi_rma_iov *read_iov)
{
	int i;

	efa_proto_ope_try_fill_desc(txe, 0, FI_REMOTE_READ);

	for (i = 0; i < txe->iov_count; ++i) {
		read_iov[i].addr = (uint64_t)txe->iov[i].iov_base;
		read_iov[i].len = txe->iov[i].iov_len;

		if (!txe->desc[i]) {
			/* efa_proto_ope_try_fill_desc() did not register the memory */
			return -FI_ENOMR;
		}

		read_iov[i].key = fi_mr_key(txe->desc[i]);
	}

	return 0;
}

/**
 * @brief total data size that will be sent/received via the multiple REQ packets
 *
 * Multi-req protocols send/receive data via multiple REQ packets. Different
 * protocols have different behavior:
 *
 *     Medium protocols send/receive all data via REQ packets
 *
 *     Runting read protocols send/receive part of the data via REQ packets.
 *     The reminder of the data is sent via other type of packets or via RDMA operations.
 *
 * which is why this function is needed.
 *
 * @param[in]          ope             contains operation information
 * @param[in]          pkt_type                REQ packet type
 * @return                     size of total data transfered by REQ packets
 */
size_t efa_proto_ope_mulreq_total_data_size(struct efa_proto_ope *ope, int pkt_type)
{
	assert(efa_proto_pkt_type_is_mulreq(pkt_type));

	if (efa_proto_pkt_type_is_medium(pkt_type)) {
		return ope->total_len;
	}

	assert(efa_proto_pkt_type_is_runt(pkt_type));
	return efa_proto_rxe_msg(ope)->bytes_runt;
}

static void efa_proto_rxe_report_error(struct efa_proto_ope *rxe, int err,
				    int prov_errno, bool was_unexpected);

/**
 * @brief handle the situation that an error has happened to an RX (receive) operation
 *
 * This function does the following to handle error:
 *
 * 1. write an error cq entry to notify application the rx
 *    operation failed. If write failed, it will write an eq entry.
 *
 * 2. increase error counter.
 *
 * 3. print warning message about the error with self and peer's
 *    raw address.
 *
 * 4. release resources owned by the rxe, such as unexpected
 *    packet entry, because the RX operation is aborted.
 *
 * 5. remove the rxe from queued rxe list for the same reason.
 *
 * Note, It will NOT release the rxe because it is still possible to receive
 * packet for this rxe.
 *
 * @param[in]	rxe	rxe encountered error
 * @param[in]	err			positive libfabric error code
 * @param[in]	prov_errno	positive provider specific error code
 */
void efa_proto_rxe_handle_error(struct efa_proto_ope *rxe, int err, int prov_errno)
{
	struct efa_proto_rxe_msg *msg_rxe;
	struct dlist_entry *tmp;
	struct efa_proto_pke *pkt_entry;
	enum efa_proto_ope_state prev_state;

	assert(rxe->type == EFA_PROTO_RXE);

	switch ((enum efa_proto_ope_state) rxe->state) {
	case EFA_PROTO_RXE_INIT:
	case EFA_PROTO_RXE_UNEXP:
	case EFA_PROTO_RXE_MATCHED:
		break;
	case EFA_PROTO_OPE_SEND:
		dlist_remove(&rxe->entry);
		break;
	case EFA_PROTO_RXE_RECV:
#if ENABLE_DEBUG
		efa_proto_ope_remove_pending_recv(rxe);
#endif
		break;
	case EFA_PROTO_OPE_ERR:
		/* Already progressed, no-op */
		return;
	default:
		EFA_WARN(FI_LOG_CQ, "rxe unknown state %d\n",
			rxe->state);
		assert(0 && "rxe unknown state");
	}

	prev_state = rxe->state;
	rxe->state = EFA_PROTO_OPE_ERR;

	dlist_foreach_container_safe(&rxe->queued_pkts,
				     struct efa_proto_pke,
				     pkt_entry, entry, tmp)
		efa_proto_pke_release_tx(pkt_entry);

	if (rxe->internal_flags & EFA_PROTO_OPE_QUEUED_FLAGS) {
		dlist_remove(&rxe->queued_entry);
		rxe->internal_flags &= ~EFA_PROTO_OPE_QUEUED_FLAGS;
	}

	if (efa_proto_rxe_is_msg(rxe)) {
		msg_rxe = efa_proto_rxe_msg(rxe);
		if (msg_rxe->unexp_pkt) {
			efa_proto_pke_release_rx_list(msg_rxe->unexp_pkt);
			msg_rxe->unexp_pkt = NULL;
		}
	}

	if (!efa_proto_rxe_cts_post_err(rxe))
		efa_proto_rxe_report_error(rxe, err, prov_errno, prev_state == EFA_PROTO_RXE_UNEXP);
}

static void efa_proto_rxe_report_error(struct efa_proto_ope *rxe, int err, int prov_errno, bool was_unexpected) {
	struct efa_proto_ep *ep = rxe->ep;
	struct util_cq *util_cq = ep->base_ep.util_ep.rx_cq;
	struct fi_cq_err_entry err_entry = {
		.err = err,
		.prov_errno = prov_errno,
		.flags = rxe->cq_entry.flags,
		.op_context = was_unexpected ? NULL : rxe->cq_entry.op_context,
		.buf = rxe->cq_entry.buf,
		.data = rxe->cq_entry.data,
		.tag = rxe->cq_entry.tag,
	};
	char err_msg[EFA_ERROR_MSG_BUFFER_LENGTH] = {0};

	if (OFI_UNLIKELY(efa_proto_write_error_msg(ep, rxe->peer, prov_errno,
	                                         err_msg, &err_entry.err_data_size))) {
		err_entry.err_data_size = 0;
	} else {
		err_entry.err_data = err_msg;
	}

	EFA_INFO(FI_LOG_CQ, "err: %d, message: %s (%d)\n",
		err_entry.err,
		err_entry.err_data
			? (const char *) err_entry.err_data
			: efa_strerror(err_entry.prov_errno),
		 err_entry.prov_errno);
	efa_show_help(err_entry.prov_errno);

	/*
	 * TODO: We can't free the rxe as we may receive additional
	 * packets for this entry. Add ref counting so the rxe can safely
	 * be freed once all packets are accounted for.
	 */
	//efa_proto_rxe_release(rxe);

	if (rxe->internal_flags & EFA_PROTO_OPE_INTERNAL) {
		EFA_WARN(FI_LOG_CQ, "EFA provider internal rxe failure err: %d, message: %s (%d)\n",
			err_entry.err,
			err_entry.err_data
				? (const char *) err_entry.err_data
				: efa_strerror(err_entry.prov_errno),
		 	err_entry.prov_errno);

		EFA_WARN(FI_LOG_CQ,
			"Writing eq error for rxe from internal operations\n");
		efa_base_ep_write_eq_error(&ep->base_ep, err, prov_errno);
		return;
	}

	efa_cntr_report_error(&ep->base_ep.util_ep, err_entry.flags);
	efa_proto_cq_write_error(&ep->base_ep, util_cq, &err_entry, "RXE");
}

void efa_proto_rxe_finish_cts_post_error(struct efa_proto_ope *rxe) {
	assert(efa_proto_rxe(rxe)->cts_post_err);
	if (rxe->efa_outstanding_tx_ops)
		return;

	efa_proto_rxe_report_error(rxe, efa_proto_rxe(rxe)->cts_post_err,
				  FI_EFA_ERR_PKT_POST, false);
	efa_proto_rxe_release(rxe);
}

void efa_proto_rxe_handle_cts_post_error(struct efa_proto_ope *rxe, int err) {
	struct efa_proto_recv_progress *receiver =
		efa_proto_rxe_recv_progress(rxe);

	/* The previous grant is exhausted and the next one never posted. */
	assert(!receiver->window);
	if (rxe->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING) {
		efa_proto_rxe_release_peer_abort_if_drained(rxe);
		return;
	}

	if (rxe->state == EFA_PROTO_OPE_ERR)
		return;

	/* The error completion lets the app reuse its receive buffer. */
	efa_proto_rxe(rxe)->cts_post_err = err;
	efa_proto_rxe_handle_error(rxe, err, FI_EFA_ERR_PKT_POST);
	efa_proto_ep_purge_queued_blocking_copy(rxe, receiver);
	efa_proto_rxe_finish_cts_post_error(rxe);
}

/**
 * @brief Mark a receiver-side rxe as peer-aborted
 *
 * The rxe's in-protocol device op failed because the peer withdrew
 * (sender MR closed / EP gone), detected locally (failed RDMA READ) or
 * via an inbound PEER_ERROR_PKT. Does NO user-visible work: sibling WRs
 * may still be DMAing into the recv buffer or referencing the rxe, so
 * the completion and release are deferred to
 * efa_proto_rxe_release_peer_abort_if_drained() at WR drain.
 *
 * This is the receiver's single decision point for entering the abort path,
 * the mirror of efa_proto_txe_mark_peer_abort_if_needed(). Callers must honor
 * the return value: emit and drain both require the mark.
 *
 * @param[in,out] rxe        failing user-posted recv rxe
 * @param[in]     prov_errno underlying device prov_errno (for logging)
 * @return true if the rxe is peer-aborting (marked here or already marked);
 *         false if it is out of scope, in which case nothing was modified
 */
bool efa_proto_rxe_mark_peer_aborted_if_needed(struct efa_proto_ope *rxe, int prov_errno)
{
	assert(rxe);
	assert(rxe->type == EFA_PROTO_RXE);

	/* Emulated RMA/atomic ops are not supported on the PEER_ERROR path */
	if (!efa_proto_ope_is_peer_abort_capable(rxe)) {
		EFA_INFO(FI_LOG_CQ,
			 "Peer abort of rxe %p declined: op=%u is not a "
			 "two-sided recv; using the ordinary error path.\n",
			 rxe, rxe->op);
		return false;
	}

	if (rxe->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING)
		return true;

	EFA_INFO(FI_LOG_CQ,
		 "Peer-abort marked on rxe %p (op=%u, device prov_errno=%d %s); "
		 "deferring user error completion to WR drain\n",
		 rxe, rxe->op, prov_errno, efa_strerror(prov_errno));

	/* The drain helper owns this rxe's completion + release once every
	 * WR using it as wr_id has drained. */
	rxe->internal_flags |= EFA_PROTO_OPE_PEER_ABORT_PENDING;

	return true;
}

/**
 * @brief Write the deferred RX error completion and reap
 *        a peer-aborted rxe.
 *
 * Deferred to here because the rxe is the wr_id for every READ/control
 * WR a long-read or LONGCTS recv posts, and those READ WRs may still be
 * DMAing into the recv buffer, and the RX completion is what authorizes
 * the app to reuse it, and freeing the rxe with a WR outstanding is a
 * use-after-free. It then writes the clean FI_ECANCELED /
 * FI_EFA_ERR_PEER_ABORTED completion, returns peer_rxe to the SRX (firing
 * the FI_MULTI_RECV release entry for a multi-recv child), and frees the rxe.
 *
 * Idempotent; called from every site that can retire the RXE's last WR.
 */
void efa_proto_rxe_release_peer_abort_if_drained(struct efa_proto_ope *rxe)
{
	/*
	 * Precondition: callers only invoke this on an rxe already marked
	 * peer-aborting -- either behind an explicit PENDING gate or right
	 * after efa_proto_rxe_mark_peer_aborted_if_needed(). The idempotent "no-op until
	 * the WRs drain" behavior is provided by the checks below.
	 */
	assert(rxe->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING);
	/* Do not send PEER_ERROR or write completion if there are outstanding packets */
	if (rxe->efa_outstanding_tx_ops != 0)
		return;
	/* Do not send PEER_ERROR or write completion if there are queue'd packets */
	if (rxe->internal_flags & EFA_PROTO_OPE_QUEUED_FLAGS)
		return;

	efa_proto_rxe_handle_error(rxe, FI_ECANCELED, FI_EFA_ERR_PEER_ABORTED);
	efa_proto_rxe_release(rxe);
}

/**
 * @brief Notify the sender of a peer abort by posting a PEER_ERROR_PKT.
 *
 * Emit only for REMOTE_ERROR_BAD_ADDRESS (sender MR canceled, peer EP
 * still alive) and when the peer supports the feature (standard gate:
 * ep->homogeneous_peers || peer->is_self ||
 * efa_proto_peer_support_peer_error(peer)). For REMOTE_ERROR_ABORT the
 * peer is gone, so emission is skipped (the sender's txe then leaks).
 *
 * Called once per rxe: the caller asserts PEER_ABORT_PENDING is unset
 * before mark+emit and routes later sibling failures to the drain-only
 * path, so this never posts a duplicate.
 *
 * @param[in,out] rxe        the marked rxe
 * @param[in]     prov_errno underlying prov_errno
 */
void efa_proto_rxe_emit_peer_error(struct efa_proto_ope *rxe, int prov_errno)
{
	struct efa_proto_ep *ep = rxe->ep;
	bool errno_valid, peer_supports_err_pkt, should_emit;
	ssize_t err;

	assert(rxe->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING);

	errno_valid = prov_errno == EFA_IO_COMP_STATUS_REMOTE_ERROR_BAD_ADDRESS;
	peer_supports_err_pkt = (ep->homogeneous_peers ||
			rxe->peer->is_self ||
			efa_proto_peer_support_peer_error(rxe->peer));
	should_emit = errno_valid && peer_supports_err_pkt;

	if (!should_emit) {
		if (prov_errno != EFA_IO_COMP_STATUS_REMOTE_ERROR_BAD_ADDRESS) {
			EFA_INFO(FI_LOG_CQ,
				 "Peer-abort prov_errno=%d (%s) is not the "
				 "MR-cancel case; skipping PEER_ERROR_PKT emission.\n",
				 prov_errno, efa_strerror(prov_errno));
		} else {
			EFA_INFO(FI_LOG_CQ,
				 "Peer does not advertise EFA_PROTO_EXTRA_FEATURE_PEER_ERROR "
				 "(or its handshake has not arrived yet, and "
				 "FI_OPT_EFA_HOMOGENEOUS_PEERS is not set); "
				 "skipping PEER_ERROR_PKT emission. Sender's txe "
				 "will leak.\n");
		}
		return;
	}

	/* Only a message rxe that posted reads gets here, and only a long read
	 * or runt read message rxe posts reads. */
	efa_proto_rxe_read_msg(rxe)->peer_error_prov_errno = prov_errno;
	err = efa_proto_ope_post_send_or_queue(rxe, EFA_PROTO_PEER_ERROR_PKT);
	if (OFI_UNLIKELY(err)) {
		EFA_WARN(FI_LOG_CQ,
			 "Failed to post PEER_ERROR_PKT err=%zd; falling back "
			 "to local cleanup. Sender's txe will leak.\n", err);
		/* EFA_PROTO_OPE_PEER_ABORT_PENDING stays set so the drain helper
		 * still releases the rxe once sibling READ WRs drain. */
	}
}

/**
 * @brief Write the single withheld TX completion for a peer-aborted txe.
 *
 * Surfaced as the dedicated FI_ECANCELED / FI_EFA_ERR_PEER_ABORTED pair (same
 * as the RX side), not the raw device errno -- that raw errno only rides the
 * wire to the peer in the PEER_ERROR_PKT. All cq_entry fields are stable across
 * the abort window, so nothing needs snapshotting.
 */
static void efa_proto_txe_write_deferred_peer_abort_completion(struct efa_proto_ope *txe)
{
	struct efa_proto_ep *ep = txe->ep;
	struct fi_cq_err_entry err_entry;
	char err_msg[EFA_ERROR_MSG_BUFFER_LENGTH] = {0};

	memset(&err_entry, 0, sizeof(err_entry));
	err_entry.err = FI_ECANCELED;
	err_entry.prov_errno = FI_EFA_ERR_PEER_ABORTED;
	err_entry.flags = txe->cq_entry.flags;
	err_entry.op_context = txe->cq_entry.op_context;
	err_entry.buf = txe->cq_entry.buf;
	err_entry.data = txe->cq_entry.data;
	err_entry.tag = txe->cq_entry.tag;

	/* A peer-aborted txe is always a two-sided send (never an emulated RMA
	 * op), which required a valid peer; a NULL-peer local read never enters
	 * the abort path. (Two-sided here: EAGER/MEDIUM/RUNTREAD/LONGCTS/
	 * LONGREAD RTMs.) */
	assert(txe->op == ofi_op_msg || txe->op == ofi_op_tagged);
	assert(txe->peer);
	if (OFI_UNLIKELY(efa_proto_write_error_msg(ep, txe->peer, err_entry.prov_errno,
						 err_msg, &err_entry.err_data_size)))
		err_entry.err_data_size = 0;
	else
		err_entry.err_data = err_msg;

	efa_cntr_report_error(&ep->base_ep.util_ep, txe->cq_entry.flags);
	efa_proto_cq_write_error(&ep->base_ep, ep->base_ep.util_ep.tx_cq,
			       &err_entry, "TXE");
}

/**
 * @brief Release a sender-side errored txe once its PEER_ERROR_PKT
 *        cleanup has drained.
 *
 * No-op until the txe is marked EFA_PROTO_OPE_PEER_ABORT_PENDING and every
 * WR using it as wr_id has drained (efa_outstanding_tx_ops == 0, nothing
 * queued). Called from every send-completion / tx-error site that can
 * retire the last such WR. The two phases key on EFA_PROTO_PEER_ERROR_EMITTED_OR_SKIPPED:
 * already emitted means the PEER_ERROR_PKT has drained, so write the withheld
 * completion and free the txe; not yet emitted means emit the PEER_ERROR_PKT
 * (only safe now that no data WR can race it) and keep the txe alive until
 * that packet's own completion frees it.
 *
 * If the peer's handshake has not arrived yet, PEER_ERROR support is
 * unknown and the emit decision is DEFERRED: the txe parks (alive on
 * peer->txe_list, EMITTED unset) and efa_proto_pke_handle_handshake_recv()
 * re-drives this helper when the handshake lands.
 */
void efa_proto_txe_progress_peer_abort_if_drained(struct efa_proto_ope *txe)
{
	ssize_t err;
	bool peer_support_err_pkt;

	/*
	 * Precondition: callers only invoke this on a txe already marked
	 * peer-aborting -- either behind an explicit PENDING gate or right
	 * after the txe was marked. The idempotent "no-op until the WRs
	 * drain" behavior is provided by the checks below.
	 */
	assert(txe->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING);
	/* Only two-sided sends abort, and they always have a peer. */
	assert(txe->peer);
	/* Do not send PEER_ERROR or write completion if there are outstanding packets */
	if (txe->efa_outstanding_tx_ops != 0)
		return;
	/* Do not send PEER_ERROR or write completion if there are queue'd packets */
	if (txe->internal_flags & EFA_PROTO_OPE_QUEUED_FLAGS)
		return;

	if (txe->internal_flags & EFA_PROTO_PEER_ERROR_EMITTED_OR_SKIPPED) {
		/* The PEER_ERROR_PKT (if sent) has completed, write completion and free txe. */
		efa_proto_txe_write_deferred_peer_abort_completion(txe);
		efa_proto_txe_release(txe);
		return;
	}

	/*
	 * Stage-2 emit decision (every data WR has drained). Notify the peer
	 * only if it can parse a PEER_ERROR_PKT (feature negotiated, self, or
	 * homogeneous_peers); otherwise there is no one to tell, so surface the
	 * completion and free now. When we emit, keep the txe alive -- the
	 * packet's own completion re-runs this helper (EMITTED branch) to free
	 * it. The wire identifiers (msg_id, and an optional op_id hint) are
	 * derived from the txe in efa_proto_pke_init_peer_error_for_ope().
	 */
	peer_support_err_pkt = txe->ep->homogeneous_peers || txe->peer->is_self ||
			       efa_proto_peer_support_peer_error(txe->peer);
	if (peer_support_err_pkt) {
		txe->internal_flags |= EFA_PROTO_PEER_ERROR_EMITTED_OR_SKIPPED;
		/* The PEER_ERROR_PKT carries no user payload, and from here on
		 * this txe only ever (re)posts that packet. Drop its source-MR
		 * association so the requeue-path MR gen check cannot cancel the
		 * very notification that tells the peer to recover. Release
		 * only closes the MRs of the iovs it still sees, so close them
		 * now; every local data WR has drained. */
		efa_proto_ope_close_mrs(txe);
		txe->iov_count = 0;
		err = efa_proto_ope_post_send_or_queue(txe, EFA_PROTO_PEER_ERROR_PKT);
		if (OFI_UNLIKELY(err)) {
			EFA_WARN(FI_LOG_CQ,
				 "Sender-side abort: failed to post PEER_ERROR_PKT "
				 "err=%zd. Receiver's rxe/reorder window may stall.\n",
				 err);
			/* No PEER_ERROR_PKT completion will arrive to run the
			 * EMITTED branch, so surface the completion and free now. */
			efa_proto_txe_write_deferred_peer_abort_completion(txe);
			efa_proto_txe_release(txe);
		}
		return;
	}

	/*
	 * Before the peer's HANDSHAKE arrives, support is UNKNOWN, not
	 * absent: resolving it pessimistically would discard the one
	 * notification that keeps the receiver's reorder window from parking
	 * forever on this msg_id. Park the txe (alive on peer->txe_list,
	 * EMITTED unset); the handshake handler re-drives this helper once
	 * the peer's feature flags are known, and peer teardown reclaims the
	 * txe if the handshake never arrives.
	 */
	if (!(txe->peer->flags & EFA_PROTO_PEER_HANDSHAKE_RECEIVED)) {
		EFA_WARN(FI_LOG_CQ,
			 "Sender-side abort of msg_id %u decided before the "
			 "peer's handshake; deferring PEER_ERROR emit until "
			 "the handshake arrives.\n", txe->msg_id);
		/*
		 * RTMs that do not wait for the handshake are never
		 * guaranteed to reach the peer, so the peer may never send
		 * its handshake. Send ours unless one was already sent or
		 * queued; the peer answers any packet with its handshake.
		 */
		efa_proto_ep_post_handshake_or_queue(txe->ep, txe->peer);
		return;
	}

	/* Handshake received and the peer does not advertise PEER_ERROR
	 * support: there is genuinely no one to tell. Surface the single
	 * completion now and free the txe. */
	EFA_WARN(FI_LOG_CQ,
		 "Peer does not support PEER_ERROR_PKT; dropping the abort "
		 "notification for msg_id %u.\n", txe->msg_id);
	efa_proto_txe_write_deferred_peer_abort_completion(txe);
	efa_proto_txe_release(txe);
}

/* Release this txe's num_read_msg_in_flight slot, if it holds one; see
 * the declaration in efa_proto_ope.h for the exactly-once semantics. */
void efa_proto_txe_release_read_msg_slot(struct efa_proto_ope *txe)
{
	struct efa_proto_domain *domain;
	int64_t num_read_msg_in_flight;

	if (!(txe->internal_flags & EFA_PROTO_TXE_READ_MSG_COUNTED))
		return;
	txe->internal_flags &= ~EFA_PROTO_TXE_READ_MSG_COUNTED;

	domain = efa_proto_ep_proto_domain(txe->ep);
	num_read_msg_in_flight = ofi_atomic_dec64(&domain->num_read_msg_in_flight);
	assert(num_read_msg_in_flight >= 0);
	(void) num_read_msg_in_flight;
}

/**
 * @brief Mark a txe as peer-aborting if its TX error is a source-MR-cancel
 *        peer abort: a TX error on a two-sided (send/tagged) RTM whose
 *        source MR the application closed, detected by the MR generation
 *        check. Marking stashes prov_errno, sets
 *        EFA_PROTO_OPE_PEER_ABORT_PENDING so the drain helper will notify
 *        the peer, and, when applicable, releases the txe's
 *        num_read_msg_in_flight slot, which the receiver's terminal
 *        packet would otherwise have released.
 *
 * @param[in]	txe		txe that encountered the error
 * @param[in]	prov_errno	positive EFA provider error code
 * @return	true if this is a peer abort whose normal error CQ is withheld
 *		(the drain delivers FI_ECANCELED / FI_EFA_ERR_PEER_ABORTED);
 *		false for an ordinary error the caller should report.
 */
static bool efa_proto_txe_mark_peer_abort_if_needed(struct efa_proto_ope *txe,
						  int prov_errno)
{
	/*
	 * This check must come first in order to properly handle txe errors
	 * on READ based protocols.
	 */
	if (OFI_UNLIKELY(txe->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING))
		return true;

	/* Definitive MR-cancel signal: if the source MR's gen still matches what
	 * was captured at dispatch, the MR is intact and this is an ordinary
	 * error the caller should report -- not a peer abort. */
	if (OFI_LIKELY(efa_proto_mr_gen_check_ope(txe)))
		return false;

	/* Emulated 1-sided operations are not supported by MR Abort */
	if (!efa_proto_ope_is_peer_abort_capable(txe))
		return false;

	/*
	 * Any posted two-sided RTM: its msg_id was consumed before posting, so the
	 * receiver's reorder window is (or will be) waiting on it. That
	 * includes a LONGREAD RTM, which carries no MR-backed payload of
	 * its own; abandoning a canceled one without notifying the peer
	 * parks the peer's reorder window on that msg_id forever.
	 */
	if (!efa_proto_pkt_type_is_rtm(txe->req_pkt_type))
		return false;

	efa_proto_txe_msg(txe)->peer_error_prov_errno = prov_errno;
	txe->internal_flags |= EFA_PROTO_OPE_PEER_ABORT_PENDING;

	/*
	 * A posted LONGREAD RTM or tail-read RUNTREAD first segment bumped
	 * num_read_msg_in_flight; the EOR / READ_NACK / PEER_ERROR that
	 * would normally release the slot never arrives for a self-aborted
	 * send the receiver never saw, so release it here. The helper is a
	 * no-op if a racing receiver notification already consumed it.
	 */
	efa_proto_txe_release_read_msg_slot(txe);

	return true;
}

/**
 * @brief handle the situation that a TX operation encountered error
 *
 * This function does the follow to handle error:
 *
 * 1. write an error cq entry for the TX operation, if writing
 *    CQ error entry failed, it will write eq entry.
 *
 * 2. increase error counter.
 *
 * 3. remove the txe from ep->tx_queued_list and ep->tx_pending_list
 *    if the txe is on it.
 *
 * 4. print warning message with self and peer's raw address
 *
 * For an ordinary error, this function does not release the txe because it is
 * still possible to receive a send completion for it. Peer-abort handling is
 * the exception and may retain, park, or synchronously release the txe.
 *
 * @param[in]	txe	txe that encountered error
 * @param[in]	err			positive libfabric error code
 * @param[in]	prov_errno	positive EFA provider specific error code
 * @param[in]	rtm_was_posted	whether an RTM carrying this txe's msg_id may have reached the peer
 * @return	true if peer-abort handling owns the txe lifetime
 */
static bool efa_proto_txe_handle_error_impl(struct efa_proto_ope *txe, int err, int prov_errno,
										bool rtm_was_posted)
{
	struct efa_proto_ep *ep;
	struct fi_cq_err_entry err_entry;
	struct util_cq *util_cq;
	struct dlist_entry *tmp;
	struct efa_proto_pke *pkt_entry;
	char err_msg[EFA_ERROR_MSG_BUFFER_LENGTH] = {0};

	ep = txe->ep;
	memset(&err_entry, 0, sizeof(err_entry));

	util_cq = ep->base_ep.util_ep.tx_cq;

	err_entry.err = err;
	err_entry.prov_errno = prov_errno;

	switch ((enum efa_proto_ope_state) txe->state) {
	case EFA_PROTO_TXE_REQ:
		break;
	case EFA_PROTO_OPE_SEND:
		if (!(txe->internal_flags & EFA_PROTO_TXE_REMOTE_ACK_RECEIVED))
			dlist_remove(&txe->entry);
		break;
	case EFA_PROTO_OPE_ERR:
		/* Already errored. Drive the drain only for a peer abort, so its
		 * withheld completion + release happen once the WRs drain; an
		 * ordinary errored txe needs nothing here. Nothing touches txe
		 * after this. */
		if (txe->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING) {
			efa_proto_txe_progress_peer_abort_if_drained(txe);
			return true;
		}
		return false;
	default:
		EFA_WARN(FI_LOG_CQ, "txe unknown state %d\n",
			txe->state);
		assert(0 && "txe unknown state");
	}

	txe->state = EFA_PROTO_OPE_ERR;

	if (txe->internal_flags & EFA_PROTO_OPE_QUEUED_FLAGS) {
		dlist_remove(&txe->queued_entry);
		txe->internal_flags &= ~EFA_PROTO_OPE_QUEUED_FLAGS;
	}

	dlist_foreach_container_safe(&txe->queued_pkts,
				     struct efa_proto_pke,
				     pkt_entry, entry, tmp)
		efa_proto_pke_release_tx(pkt_entry);

	if (efa_proto_txe_is_emulated_read(txe))
		efa_proto_ep_purge_queued_blocking_copy(
			txe, efa_proto_ope_recv_progress(txe));
	err_entry.flags = txe->cq_entry.flags;
	err_entry.op_context = txe->cq_entry.op_context;
	err_entry.buf = txe->cq_entry.buf;
	err_entry.data = txe->cq_entry.data;
	err_entry.tag = txe->cq_entry.tag;
	if (OFI_UNLIKELY(efa_proto_write_error_msg(ep, txe->peer, prov_errno,
	                                         err_msg, &err_entry.err_data_size))) {
		err_entry.err_data_size = 0;
	} else {
		err_entry.err_data = err_msg;
	}

	EFA_INFO(FI_LOG_CQ, "err: %d, message: %s (%d)\n",
		err_entry.err,
		err_entry.err_data
			? (const char *) err_entry.err_data
			: efa_strerror(err_entry.prov_errno),
		err_entry.prov_errno);
	efa_show_help(err_entry.prov_errno);

	/*
	 * TODO: We can't free the txe as we may receive a control packet
	 * for this entry. Add ref counting so the txe can safely
	 * be freed once all packets are accounted for.
	 */
	//efa_proto_txe_release(txe);

	if (txe->internal_flags & EFA_PROTO_OPE_INTERNAL) {
		EFA_WARN(FI_LOG_CQ, "EFA provider internal txe failure err: %d, message: %s (%d)\n",
			err_entry.err,
			err_entry.err_data
				? (const char *) err_entry.err_data
				: efa_strerror(err_entry.prov_errno),
			err_entry.prov_errno);

		EFA_WARN(FI_LOG_CQ,
			"Writing eq error for txe from internal operations\n");
		efa_base_ep_write_eq_error(&ep->base_ep, err, prov_errno);
		return false;
	}

	/*
	 * EFA_PROTO_TXE_NO_COMPLETION and EFA_PROTO_TXE_NO_COUNTER are both set
	 * when either:
	 *  - the op was reported as failed to the caller synchronously
	 * (via the return value of fi_write/fi_read after a partial
	 * multi-segment post failure)
	 *  - the op has already reported outcome appropriately, and future
	 * attempts should be suppressed
	 *
	 * inject ops (fi_inject/fi_tinject/fi_inject_write/fi_inject_writedata/
	 * fi_inject_atomic) set only EFA_PROTO_TXE_NO_COMPLETION (success
	 * CQ is suppressed per inject semantics, but the op still counts),
	 * so an inject op that fails asynchronously still writes the error
	 * CQ entry required by the fi_msg(3)/fi_rma(3) man pages.
	 *
	 * The only other txe that carries both flags is the handshake
	 * trigger txe, which is EFA_PROTO_OPE_INTERNAL and was already
	 * handled by the internal-op early return above. Any new op that
	 * sets both flags has already reported outcome, or must be an op whose
	 * error is reported to the app synchronously.
	 */
	if ((txe->internal_flags & EFA_PROTO_TXE_NO_COMPLETION) &&
	    (txe->internal_flags & EFA_PROTO_TXE_NO_COUNTER))
		return false;

	if (rtm_was_posted &&
	    efa_proto_txe_mark_peer_abort_if_needed(txe, prov_errno)) {
		efa_proto_txe_progress_peer_abort_if_drained(txe);
		return true;
	}

	efa_cntr_report_error(&ep->base_ep.util_ep, txe->cq_entry.flags);
	efa_proto_cq_write_error(&ep->base_ep, util_cq, &err_entry, "TXE");
	return false;
}

bool efa_proto_txe_handle_error(struct efa_proto_ope *txe, int err, int prov_errno)
{
	return efa_proto_txe_handle_error_impl(txe, err, prov_errno, true);
}

/**
 * @brief report (to user) that an RX operation has completed
 *
 * An RX operation can be recevie, write response, read response
 * and atomic response.
 * This function will do the following:
 *
 * 1. write an CQ entry. If the message is truncated, (receiving
 *    buffer is too small to hold incming message), the CQ entry
 *    will be an error CQ entry, otherwise the CQ entry will be
 *    normal CQ entry. User will get the CQ entry will it call
 *    fi_cq_read()
 *
 * 2. increase counter. User will get the updated counter when
 *    it call fi_cntr_read()
 *
 * @param[in]		rxe	information of the completed RX operation
 */
void efa_proto_rxe_report_completion(struct efa_proto_ope *rxe)
{
	struct efa_proto_ep *ep = rxe->ep;
	struct util_cq *rx_cq = ep->base_ep.util_ep.rx_cq;
	int ret = 0;
	uint64_t cq_flags;

	cq_flags = (ep->base_ep.util_ep.rx_msg_flags == FI_COMPLETION) ? 0 : FI_SELECTIVE_COMPLETION;
	if (OFI_UNLIKELY(rxe->cq_entry.len < rxe->total_len)) {
		EFA_WARN(FI_LOG_CQ,
			 "Message truncated! from peer %" PRIu64
			 " implicit fi_addr: %" PRIu64 " rx_id: %" PRIu32 " msg_id: %" PRIu32 " tag: %" PRIu64
			 " incoming message size: %" PRIu64
			 " receiving buffer size: %zu\n",
			 efa_proto_peer_av_index(rxe->peer),
			 efa_proto_peer_implicit_fi_addr(rxe->peer),
			 rxe->local_ope_id, rxe->msg_id, rxe->cq_entry.tag,
			 rxe->total_len, rxe->cq_entry.len);

		ret = ofi_cq_write_error_trunc(ep->base_ep.util_ep.rx_cq,
					       rxe->cq_entry.op_context,
					       rxe->cq_entry.flags,
					       rxe->total_len,
					       rxe->cq_entry.buf,
					       rxe->cq_entry.data,
					       rxe->cq_entry.tag,
					       rxe->total_len -
					       rxe->cq_entry.len);

		if (OFI_UNLIKELY(ret)) {
			EFA_WARN(FI_LOG_CQ,
				"Unable to write recv error cq: %s\n",
				fi_strerror(-ret));
			return;
		}

		rxe->internal_flags |= EFA_PROTO_TXE_NO_COMPLETION;
		efa_cntr_report_error(&ep->base_ep.util_ep, rxe->cq_entry.flags);
		return;
	}

	if (!(rxe->internal_flags & EFA_PROTO_RXE_RECV_CANCEL) &&
	    (ofi_need_completion(cq_flags, rxe->fi_flags) ||
	     (rxe->cq_entry.flags & FI_MULTI_RECV))) {
		EFA_DBG(FI_LOG_CQ,
			"Writing recv completion for rxe from peer: %" PRIu64
			" implicit fi_addr: %" PRIu64 " rx_id: %" PRIu32
			" msg_id: %" PRIu32 " tag: %lx total_len: %" PRIu64
			"\n",
			efa_proto_peer_av_index(rxe->peer),
			efa_proto_peer_implicit_fi_addr(rxe->peer),
			rxe->local_ope_id,
			rxe->msg_id, rxe->cq_entry.tag, rxe->total_len);

		efa_proto_tracepoint(recv_end,
			    rxe->msg_id, (size_t) rxe->cq_entry.op_context,
			    rxe->total_len, rxe->cq_entry.tag, efa_proto_peer_av_index(rxe->peer));


		if (ep->base_ep.util_ep.caps & FI_SOURCE)
			ret = ofi_cq_write_src(rx_cq,
					       rxe->cq_entry.op_context,
					       rxe->cq_entry.flags,
					       rxe->cq_entry.len,
					       rxe->cq_entry.buf,
					       rxe->cq_entry.data,
					       rxe->cq_entry.tag,
					       efa_proto_peer_av_index(rxe->peer));
		else
			ret = ofi_cq_write(rx_cq,
					   rxe->cq_entry.op_context,
					   rxe->cq_entry.flags,
					   rxe->cq_entry.len,
					   rxe->cq_entry.buf,
					   rxe->cq_entry.data,
					   rxe->cq_entry.tag);

		if (OFI_UNLIKELY(ret)) {
			EFA_WARN(FI_LOG_CQ,
				"Unable to write recv completion: %s\n",
				fi_strerror(-ret));
			efa_proto_rxe_handle_error(rxe, -ret, FI_EFA_ERR_WRITE_RECV_COMP);
			return;
		}

		rxe->internal_flags |= EFA_PROTO_TXE_NO_COMPLETION;
	}

	efa_cntr_report_rx_completion(&ep->base_ep.util_ep, rxe->cq_entry.flags);
}

/**
 * @brief whether txe should write CQ entry when completed
 *
 * There are two situations that txe should not write CQ entry:
 *
 * 1. there are EFA_PROTO_OPE_NO_COMPLETEION flag in txe->fi_flags, which
 *    is because this txe is for an emulated inject operation
 *
 * 2. user does not want CQ entry for this operation, this behavior
 *    is controled by the FI_SELECTIVE_COMPLETE flag when creating
 *    endpoint. However, this flag is override by the per message
 *    FI_COMPLETION flag.
 *
 * @param[in] 	txe 	information of the TX operation
 * @return 		a boolean
 */
static inline
bool efa_proto_txe_should_update_cq(struct efa_proto_ope *txe)

{
	if (txe->internal_flags & EFA_PROTO_TXE_NO_COMPLETION)
		return false;

	/*
	 * ep->util_ep.tx_msg_flags is either 0 or FI_COMPLETION, depend on
	 * whether app specfied FI_SELECTIVE_COMPLETION when binding CQ.
	 * (ep->util_ep.tx_msg_flags was set in ofi_ep_bind_cq())
	 *
	 * If tx_msg_flags is 0, we only write completion when app specify
	 * FI_COMPLETION in flags.
	 */
	return txe->ep->base_ep.util_ep.tx_msg_flags == FI_COMPLETION ||
	       txe->fi_flags & FI_COMPLETION;
}

/**
 * @brief report (to user) that a TX operation has completed
 *
 * This function does the following to report completion:
 *
 * 1. write a cq entry for the TX operation when necessary
 *    Sometimes it is not necessary to to write CQ entry
 *    See #efa_proto_ope_should_update_cq
 *
 * 2. update counter if necessary.
 *
 *
 * @param[in]	txe	information of the completed TX operation
 */
void efa_proto_txe_report_completion(struct efa_proto_ope *txe)
{
	struct util_cq *tx_cq = txe->ep->base_ep.util_ep.tx_cq;
	int ret;

	assert(txe->type == EFA_PROTO_TXE);
	if (efa_proto_txe_should_update_cq(txe)) {
		EFA_DBG(FI_LOG_CQ,
		       "Writing send completion for txe to peer: %" PRIu64
		       " tx_id: %" PRIu32 " msg_id: %" PRIu32 " tag: %lx len: %"
		       PRIu64 "\n",
		       efa_proto_peer_av_index(txe->peer), txe->local_ope_id,
		       txe->msg_id, txe->cq_entry.tag, txe->total_len);

	efa_proto_tracepoint(send_end,
		    txe->msg_id, (size_t) txe->cq_entry.op_context,
		    txe->total_len, txe->cq_entry.tag, efa_proto_peer_av_index(txe->peer));

		/* TX completions should not send peer address to util_cq */
		if (txe->ep->base_ep.util_ep.caps & FI_SOURCE)
			ret = ofi_cq_write_src(tx_cq,
					       txe->cq_entry.op_context,
					       txe->cq_entry.flags,
					       txe->cq_entry.len,
					       txe->cq_entry.buf,
					       txe->cq_entry.data,
					       txe->cq_entry.tag,
					       FI_ADDR_NOTAVAIL);
		else
			ret = ofi_cq_write(tx_cq,
					   txe->cq_entry.op_context,
					   txe->cq_entry.flags,
					   txe->cq_entry.len,
					   txe->cq_entry.buf,
					   txe->cq_entry.data,
					   txe->cq_entry.tag);

		if (OFI_UNLIKELY(ret)) {
			EFA_WARN(FI_LOG_CQ,
				"Unable to write send completion: %s\n",
				fi_strerror(-ret));
			efa_proto_txe_handle_error(txe, -ret, FI_EFA_ERR_WRITE_SEND_COMP);
			return;
		}
	}

	if (!(txe->internal_flags & EFA_PROTO_TXE_NO_COUNTER))
		efa_cntr_report_tx_completion(&txe->ep->base_ep.util_ep, txe->cq_entry.flags);
	txe->internal_flags |= EFA_PROTO_TXE_NO_COMPLETION | EFA_PROTO_TXE_NO_COUNTER;
	return;
}

/**
 * @brief handle the event that an ope has "sent all the data".
 *
 * Note that both txe and rxe can send data:
 *
 * txe will send data when operation type is send/write. In this case, the
 * exact timing of "all the data has been sent" event is:
 *
 * 	If the txe requested delivery complete, "all the data has been sent"
 *      happens when txe received a RECEIPT packet from receiver/write responder
 *
 * 	If the txe requested transmit complete, "all the data has been sent"
 *      happens when the send completion of all packets that contains data has been
 *      received.
 *
 * rxe will send data when operation type is read and emulated read is used.
 * In this case, "all data has been sent" happens when txe received the completion
 * of all the packets that contains data.
 *
 * In both cases, the "all data has been send" event mark the end of the operation,
 * therefore this function will call efa_proto_txe/ope_report_completion(), and
 * release the ope
 *
 * @param[in]	ope	inforatminon of op entry that sends data
 */
void efa_proto_ope_handle_send_completed(struct efa_proto_ope *ope)
{
	struct efa_proto_ep *ep;
	struct efa_proto_ope *rxe;

	ep = ope->ep;

	/* Aborting opes are completed exactly once by the peer-abort drain
	 * helper; callers must route them there, never into this success path. */
	assert(!(ope->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING));

	if (ope->cq_entry.flags & FI_READ) {
		/*
		 * This is on responder side of an emulated read operation.
		 * In this case, we do not write any completion.
		 * The entry is allocated for emulated read, so no need to write tx completion.
		 * EFA does not support FI_RMA_EVENT, so no need to write rx completion.
		 */
		assert(ope->type == EFA_PROTO_RXE);
		rxe = ope;
		efa_proto_rxe_release(rxe);
		return;
	} else if (ope->cq_entry.flags & FI_WRITE) {
		if (ope->fi_flags & FI_COMPLETION) {
			efa_proto_txe_report_completion(ope);
		} else {
			if (!(ope->internal_flags & EFA_PROTO_TXE_NO_COUNTER))
				efa_cntr_report_tx_completion(&ep->base_ep.util_ep, ope->cq_entry.flags);
		}

	} else {
		assert(ope->cq_entry.flags & FI_SEND);
		efa_proto_txe_report_completion(ope);
	}

	assert(ope->type == EFA_PROTO_TXE);
	efa_proto_txe_release(ope);
}

/**
 * @brief handle the event "all data has been received" for an ope
 *
 * Both txe and rxe can receive data.
 *
 * txe can receive data when the operation is read and emulated
 * read is used.
 *
 * rxe can receiver data when the operation is receive or write response.
 *
 * To complete a RX operation, this function does 3 things:
 *
 * 1. If necessary, write completion to application. (Not all
 *    completed RX action will cause a completion to be written).
 *
 * 2. If delievery complete is requested send a receipt packet back to the peer.
 *
 * 3. Release the ope unless the ope is rxe, and an RECEIPT/EOR
 *    packet has been sent. This is because rxe is needed to handle the
 *    send completion event of RECEIPT/EOR
 *
 * @param[in,out]	ope	ope that contains information of a data receive operation
 */
void efa_proto_ope_handle_recv_completed(struct efa_proto_ope *ope)
{
	struct efa_proto_ope *txe = NULL;
	struct efa_proto_ope *rxe = NULL;
	int err;

	/* A completing recv is never peer-aborted: an abort leaves data undelivered. */
	assert(!(ope->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING));

	/* It is important to write completion before sending ctrl packet, because the
	 * action of sending ctrl packet may cause the release of rxe (when inject
	 * was used on lower device).
	 */
	if (ope->cq_entry.flags & FI_REMOTE_WRITE) {
		/*
		 * For write, only write RX completion when REMOTE_CQ_DATA is on
		 */
		if (ope->cq_entry.flags & FI_REMOTE_CQ_DATA)
			efa_proto_rxe_report_completion(ope);
	} else if (ope->cq_entry.flags & FI_READ) {
		/* This ope is part of the for emulated read protocol,
		 * created on the read requester side.
		 * The following shows the sequence of events in an emulated
		 * read protocol.
		 *
		 * Requester                      Responder
		 * create txe
		 * send rtr
		 *                                receive rtr
		 *                                create rxe
		 *                                rxe sending data
		 * txe receiving data
		 * receive completed              send completed
		 * call this function             call #efa_proto_ope_handle_send_completed()
		 *
		 * As can be seen, in the emulated read protocol, this function is called only
		 * on the requester side, so we need to find the corresponding txe and
		 * complete it.
		 */
		assert(ope->type == EFA_PROTO_TXE);
		txe = ope; /* Intentionally assigned for easier understanding */

		assert(txe->state == EFA_PROTO_TXE_REQ);
		if (txe->fi_flags & FI_COMPLETION) {
			efa_proto_txe_report_completion(txe);
		} else {
			efa_cntr_report_tx_completion(&txe->ep->base_ep.util_ep, txe->cq_entry.flags);
		}
	} else {
		assert(ope->type == EFA_PROTO_RXE);
		rxe = ope; /* Intentionally assigned for easier understanding */

		assert(rxe->op == ofi_op_msg || rxe->op == ofi_op_tagged);

		efa_proto_rxe_report_completion(rxe);
	}

	/*
	 * Mark recv completed before any release attempts below.
	 * This flag is checked by send completion handlers
	 * (efa_proto_pke_handle_cts_send_completion for CTS,
	 *  efa_proto_pke_handle_send_completion for SHORT_RTR/LONGCTS_RTR)
	 * to decide whether a deferred release should proceed.
	 */
	ope->internal_flags |= EFA_PROTO_OPE_RECV_COMPLETED;

	/* As can be seen, this function does not release rxe when
	 * efa_proto_ope_post_send_or_queue() was successful.
	 *
	 * This is because that efa_proto_ope_post_send_or_queue() might have
	 * queued the ctrl packet (due to out of resource), and progress
	 * engine will resend the packet. In that case, progress engine
	 * needs the rxe to construct the ctrl packet.
	 *
	 * Hence, the rxe can be safely released only when we got
	 * the send completion of the ctrl packet.
	 */
	if (ope->internal_flags & EFA_PROTO_TXE_DELIVERY_COMPLETE_REQUESTED) {
		assert(ope->type == EFA_PROTO_RXE);
		rxe = ope; /* Intentionally assigned for easier understanding */
		/*
		 * Set ACK_IN_FLIGHT before posting RECEIPT. This must
		 * be done before efa_proto_ope_post_send_or_queue() because
		 * the RECEIPT may be queued (not immediately posted), in
		 * which case efa_outstanding_tx_ops is NOT incremented
		 * yet. Without this flag, a pending CTS send completion
		 * could see ops == 0 and release the rxe while the
		 * RECEIPT is still queued, causing a hang.
		 * Cleared in efa_proto_pke_handle_receipt_send_completion.
		 */
		rxe->internal_flags |=  EFA_PROTO_RXE_ACK_IN_FLIGHT;
		err = efa_proto_ope_post_send_or_queue(rxe, EFA_PROTO_RECEIPT_PKT);
		if (OFI_UNLIKELY(err)) {
			EFA_WARN(FI_LOG_CQ,
				 "Posting of ctrl packet failed when complete rx! err=%s(%d)\n",
				 fi_strerror(-err), -err);
			efa_proto_rxe_handle_error(rxe, -err, FI_EFA_ERR_PKT_POST);
			efa_proto_rxe_release_control_error_if_drained(rxe, EFA_PROTO_RECEIPT_PKT);
		}

		return;
	}

	/* An EOR (End Of Read) packet is sent when RDMA read operation has completed
	 * for read data. EOR was sent before "all data has been received". Therefore
	 * it is possible that when this function is called, EOR is still inflight
	 * (EOR has been sent, and the send completion has NOT been received).
	 *
	 * Similarly, a RECEIPT packet may have been posted or queued above
	 * for DC protocols, setting RXE_ACK_IN_FLIGHT.
	 *
	 * In either case, the rxe cannot be released here because it is
	 * needed to handle the send completion of the EOR or RECEIPT.
	 */
	if (ope->internal_flags & EFA_PROTO_RXE_ACK_IN_FLIGHT) {
		/*
		 * An EOR or RECEIPT is in flight / queued. The rxe
		 * cannot be released until its send completion arrives.
		 * The send completion handler will release the rxe.
		 *
		 * see #efa_proto_pke_handle_eor_send_completion
		 * see #efa_proto_pke_handle_receipt_send_completion
		 */
		return;
	}

	/*
	 * Release the ope only if all outstanding TX ops (e.g. CTS,
	 * RTR send completions) have arrived. If not, the release is
	 * deferred to the corresponding send completion handler:
	 *
	 * - txe (emulated read): RTR or CTS send completion handler
	 *   see #efa_proto_pke_handle_cts_send_completion
	 *
	 * - rxe (longcts msg/write): CTS send completion handler
	 *   see #efa_proto_pke_handle_cts_send_completion
	 */
	if (ope->efa_outstanding_tx_ops == 0) {
		if (ope->type == EFA_PROTO_TXE) {
			efa_proto_txe_release(ope);
		} else {
			assert(ope->type == EFA_PROTO_RXE);
			efa_proto_rxe_release(ope);
		}
	}
}

/**
 * @brief prepare an ope such that it is ready to post read request(s)
 *
 * An ope can post read request(s) for two reasons:
 *
 * First, it can be because user directly initiated a read requst
 * (by calling fi_readxxx() API). In this case the ope argument
 * will be a txe (ope->type == EFA_PROTO_TXE)
 *
 * Second, it can be part of a read-base message protocol, such as
 * the longread message protocol. In this case, the ope argument
 * will be a rxe (ope->type == EFA_PROTO_RXE)
 *
 * @param[in,out]		ope	information of the operation the needs to post a read
 * @param[in]		rma	the remote memory the ope reads
 * @param[out]		read	the read progress of the ope
 * @param[in]		offset	bytes of the data the ope does not read, which
 *				a runt read message receives in its REQs
 * @return		0 if the read request is posted successfully.
 * 			negative libfabric error code on failure.
 */
int efa_proto_ope_prepare_to_post_read(struct efa_proto_ope *ope,
				       struct efa_proto_rma_target *rma,
				       struct efa_proto_read_progress *read,
				       uint64_t offset)
{
	int err;
	size_t total_iov_len, total_rma_iov_len, iov_count;

	if (ope->type == EFA_PROTO_RXE) {
		/* Often times, application will provide a receiving buffer that is larger
		 * then the incoming message size. For read based message transfer, the
		 * receiving buffer need to be registered. Thus truncating rxe->iov to
		 * extact message size to save memory registration pages.
		 */
		iov_count = ope->iov_count;
		err = ofi_truncate_iov(ope->iov, &iov_count,
				       ope->total_len + ope->ep->msg_prefix_size);
		ope->iov_count = iov_count;
		if (err) {
			EFA_WARN(FI_LOG_CQ,
				 "ofi_truncated_iov failed. new_size: %ld\n",
				 ope->total_len + ope->ep->msg_prefix_size);
			return err;
		}
	}

	total_iov_len = ofi_total_iov_len(ope->iov, ope->iov_count);
	total_rma_iov_len = ofi_total_rma_iov_len(rma->rma_iov,
						  rma->rma_iov_count);

	read->bytes_read_offset = offset;
	read->bytes_read_total_len = MIN(total_iov_len, total_rma_iov_len) -
				     read->bytes_read_offset;
	read->bytes_read_submitted = 0;
	read->bytes_read_completed = 0;
	return 0;
}

/**
 * @brief Prepare the local read pkt entry used by txe.
 *
 * This function is applied on the txe's local_read_pkt_entry.
 * In the following 2 situations, this function will clone
 * a new pkt entry from readcopy packet pool, release the
 * original packet and update the txe accordingly.
 *
 * 1. If the memory of the packet entry is not registered (this can happen when the
 * packet is from OOO or unexp packet pool), we need to clone this pkt entry to one
 * from read copy pool which is registered.
 * 2. If application requests sendrecv_in_order_aligned_128_bytes, which requires
 * the staging data in the txe's rma_iov to be 128 byte aligned. To achive that,
 * we need to clone this pkt entry to one from read-copy pool, which is 128 byte
 * aligned, and stores application data at the beginning of
 * pkt_entry->wiredata, which is also 128 byte aligned.
 *
 * Return value:
 *
 *     On success, return 0
 *     On pack entry allocation failure, return -FI_EAGAIN
 */
ssize_t efa_proto_txe_prepare_local_read_pkt_entry(struct efa_proto_ope *txe)
{
	struct efa_proto_txe_device_read *device_read =
		efa_proto_device_read_txe(txe);
	struct efa_proto_rma_target *rma = &device_read->rma_txe.rma;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_pke *pkt_entry_copy;

	assert(rma->rma_iov_count > 0);
	assert(rma->rma_iov_count <=
	       efa_proto_ep_domain(txe->ep)->info->tx_attr->rma_iov_limit);

	pkt_entry = device_read->local_read_pkt_entry;
	if (pkt_entry->mr && !(txe->ep->sendrecv_in_order_aligned_128_bytes))
		return 0;

	assert(pkt_entry->alloc_type == EFA_PROTO_PKE_FROM_OOO_POOL   ||
	       pkt_entry->alloc_type == EFA_PROTO_PKE_FROM_UNEXP_POOL ||
	       pkt_entry->alloc_type == EFA_PROTO_PKE_FROM_EFA_RX_POOL);

	pkt_entry_copy = efa_proto_pke_clone(pkt_entry,
					   txe->ep->rx_readcopy_pkt_pool,
					   EFA_PROTO_PKE_FROM_READ_COPY_POOL);
	if (!pkt_entry_copy) {
		EFA_WARN(FI_LOG_CQ,
			"readcopy pkt pool exhausted! Set FI_EFA_READCOPY_POOL_SIZE to a higher value!\n");
		return -FI_EAGAIN;
	}

#if ENABLE_DEBUG
	/* readcopy pkt is also rx pkt, insert it to rx pkt list so we can track it and clean up during ep close */
	dlist_insert_tail(&pkt_entry_copy->dbg_entry, &pkt_entry_copy->ep->rx_pkt_list);
#endif

	efa_proto_pke_release_rx(pkt_entry);

	assert(pkt_entry_copy->mr);
	device_read->local_read_pkt_entry = pkt_entry_copy;
	/* pkt from read-copy pool only stores actual application data in wiredata */
	assert(ofi_is_addr_aligned((void *)pkt_entry_copy->wiredata, EFA_PROTO_EP_IN_ORDER_ALIGNMENT));
	rma->rma_iov[0].addr = (uint64_t)pkt_entry_copy->wiredata;
	rma->rma_iov[0].key = fi_mr_key(pkt_entry_copy->mr);
	return 0;
}

/**
 * @brief prepare an ope such that it is ready to post write request(s)
 *
 * An ope will post write request(s) after a user directly initiated a
 * write request (by calling fi_writexxx() API).  The ope->type will be
 * EFA_PROTO_TXE
 *
 * @param[in,out]	device_write	the device write txe, whose write
 *					progress this sets
 */
void efa_proto_ope_prepare_to_post_write(
	struct efa_proto_txe_device_write *device_write)
{
	struct efa_proto_ope *ope = &device_write->rma_txe.base;
	struct efa_proto_write_progress *write = &device_write->write;
	size_t local_iov_len;

	assert(ope->type == EFA_PROTO_TXE);

	local_iov_len = ofi_total_iov_len(ope->iov, ope->iov_count);
#ifndef NDEBUG
	{
		size_t remote_iov_len;
		remote_iov_len = ofi_total_rma_iov_len(
			device_write->rma_txe.rma.rma_iov,
			device_write->rma_txe.rma.rma_iov_count);
		assert(local_iov_len == 0 || local_iov_len == remote_iov_len);
	}
#endif

	write->bytes_write_total_len = local_iov_len;
	write->bytes_write_submitted = 0;
	write->bytes_write_completed = 0;
}

/**
 * @brief Whether every local iov that the rest of a read lands in has a
 * descriptor.
 *
 * @param[in]	ope		ope that has information of the read request
 * @param[in]	read		the read progress of the ope
 * @param[in]	iov_idx		local iov the next read segment lands in
 * @param[in]	iov_offset	offset of the next read segment in that iov
 */
static bool
efa_proto_ope_read_iovs_have_desc(struct efa_proto_ope *ope,
				  const struct efa_proto_read_progress *read,
				  int iov_idx, size_t iov_offset)
{
	size_t remaining = read->bytes_read_total_len -
			   read->bytes_read_submitted;

	for (; remaining > 0; iov_idx++, iov_offset = 0) {
		assert(iov_idx < ope->iov_count);
		if (!ope->desc[iov_idx])
			return false;
		remaining -= MIN(remaining, ope->iov[iov_idx].iov_len - iov_offset);
	}

	return true;
}

/**
 * @brief post read request(s)
 *
 * This function posts read request(s) according to information in ope.
 * Depend on bytes_read_total_len and max read size of device. This function
 * might issue multiple read requdsts.
 *
 * @param[in,out]	ope	ope that has information of the read request.
 * @param[in]		rma	the remote memory the ope reads
 * @param[in,out]	read	the read progress of the ope. If read request
 *				is successfully submitted, bytes_read_submitted
 *				will be updated.
 * @return	On success, return 0
 * 		On failure, return a negative error code.
 */
int efa_proto_ope_post_read(struct efa_proto_ope *ope,
			    struct efa_proto_rma_target *rma,
			    struct efa_proto_read_progress *read)
{
	int err;
	int iov_idx = 0, rma_iov_idx = 0;
	size_t iov_offset = 0, rma_iov_offset = 0;
	size_t read_once_len, max_read_once_len;
	struct efa_proto_ep *ep;
	struct efa_proto_pke *pkt_entry;

	ep = ope->ep;

	/*
	 * Allow local iov count to be equal to 0 b/c bounce buffer's pre-registered buff/desc
	 * will be passed to rdma-core. Each read below targets a single local
	 * iov and a single remote iov, so the device's SGE limits do not apply:
	 * both counts are bounded by what the protocol accepts from the
	 * application, EFA_PROTO_IOV_LIMIT. The remote iovs of the long and
	 * runting read protocols are the sender's buffers.
	 */
	assert((ope->iov_count == 0 && read->bytes_read_total_len == 0) ||
	       ope->iov_count <= EFA_PROTO_IOV_LIMIT);
	assert(rma->rma_iov_count > 0 && rma->rma_iov_count <= EFA_PROTO_IOV_LIMIT);

	if (read->bytes_read_total_len == 0) {

		/* According to libfabric document
		 *     https://ofiwg.github.io/libfabric/main/man/fi_rma.3.html
		 * read with 0 byte is allowed.
		 *
		 * Note that because send operation used a pkt_entry as wr_id,
		 * we had to use a pkt_entry as context for read too.
		 */
		pkt_entry = efa_proto_pke_alloc(ep, ep->efa_tx_pkt_pool, EFA_PROTO_PKE_FROM_EFA_TX_POOL);

		if (OFI_UNLIKELY(!pkt_entry))
			return -FI_EAGAIN;

		efa_proto_pke_init_read_context(pkt_entry, ope, 0);
		err = efa_proto_pke_read(pkt_entry,
					 pkt_entry->wiredata,
					 0,
					 fi_mr_desc(pkt_entry->mr),
					 rma->rma_iov[0].addr,
					 rma->rma_iov[0].key);
		if (err)
			efa_proto_pke_release_tx(pkt_entry);
		return err;
	}

	assert(read->bytes_read_submitted < read->bytes_read_total_len);

	if (ope->type == EFA_PROTO_TXE &&
	    ope->op == ofi_op_read_req &&
	    ope->peer == NULL) {
		err = efa_proto_txe_prepare_local_read_pkt_entry(ope);
		if (err)
			return err;
	}

	efa_proto_ope_try_fill_desc(ope, 0, FI_RECV);

	max_read_once_len = MIN(efa_env.efa_read_segment_size, efa_proto_ep_domain(ep)->device->max_rdma_size);
	assert(max_read_once_len > 0);

	err = ofi_iov_locate(ope->iov, ope->iov_count,
			     read->bytes_read_offset +
				     read->bytes_read_submitted +
				     ep->msg_prefix_size,
			     &iov_idx, &iov_offset);
	if (OFI_UNLIKELY(err)) {
		EFA_WARN(FI_LOG_CQ, "ofi_iov_locate failed! err: %d\n", err);
		return err;
	}

	err = ofi_rma_iov_locate(rma->rma_iov, rma->rma_iov_count,
				 read->bytes_read_offset +
					 read->bytes_read_submitted,
				 &rma_iov_idx, &rma_iov_offset);
	if (err) {
		EFA_WARN(FI_LOG_CQ, "ofi_rma_iov_locate failed! err: %d\n", err);
		return err;
	}

	/* Check every descriptor first, so -FI_ENOMR leaves no read in flight. */
	if (!efa_proto_ope_read_iovs_have_desc(ope, read, iov_idx, iov_offset))
		return -FI_ENOMR;

	while (read->bytes_read_submitted < read->bytes_read_total_len) {

		assert(iov_idx < ope->iov_count);
		assert(iov_offset < ope->iov[iov_idx].iov_len);
		assert(rma_iov_idx < rma->rma_iov_count);
		assert(rma_iov_offset < rma->rma_iov[rma_iov_idx].len);

		assert(ope->desc[iov_idx]);

		if (ep->efa_outstanding_tx_ops == ep->efa_max_outstanding_tx_ops)
			return -FI_EAGAIN;

		pkt_entry = efa_proto_pke_alloc(ep, ep->efa_tx_pkt_pool, EFA_PROTO_PKE_FROM_EFA_TX_POOL);

		if (OFI_UNLIKELY(!pkt_entry))
			return -FI_EAGAIN;

		read_once_len = MIN(ope->iov[iov_idx].iov_len - iov_offset,
				    rma->rma_iov[rma_iov_idx].len -
					    rma_iov_offset);
		read_once_len = MIN(read_once_len, max_read_once_len);

		efa_proto_pke_init_read_context(pkt_entry, ope, read_once_len);
		err = efa_proto_pke_read(pkt_entry,
					 (char *)ope->iov[iov_idx].iov_base + iov_offset,
					 read_once_len,
					 ope->desc[iov_idx],
					 rma->rma_iov[rma_iov_idx].addr +
						 rma_iov_offset,
					 rma->rma_iov[rma_iov_idx].key);
		if (err) {
			EFA_WARN(FI_LOG_CQ, "efa_proto_pke_read failed! err: %d\n", err);
			efa_proto_pke_release_tx(pkt_entry);
			return err;
		}

		read->bytes_read_submitted += read_once_len;

		iov_offset += read_once_len;
		assert(iov_offset <= ope->iov[iov_idx].iov_len);
		if (iov_offset == ope->iov[iov_idx].iov_len) {
			iov_idx += 1;
			iov_offset = 0;
		}

		rma_iov_offset += read_once_len;
		assert(rma_iov_offset <= rma->rma_iov[rma_iov_idx].len);
		if (rma_iov_offset == rma->rma_iov[rma_iov_idx].len) {
			rma_iov_idx += 1;
			rma_iov_offset = 0;
		}
	}

	return 0;
}

/**
 * @brief post RDMA write request(s)
 *
 * This function posts write request(s) according to information in ope.
 * Depending on bytes_write_total_len and max write size of device,
 * this function might issue multiple write requests.
 *
 * @param[in,out]	device_write	device write txe. If write request is
 *					successfully submitted, its
 *					bytes_write_submitted will be updated.
 * @return	On success, return 0
 * 		On failure, return a negative error code.
 */
int efa_proto_ope_post_remote_write(
	struct efa_proto_txe_device_write *device_write)
{
	struct efa_proto_ope *ope = &device_write->rma_txe.base;
	struct efa_proto_rma_target *rma = &device_write->rma_txe.rma;
	struct efa_proto_write_progress *write = &device_write->write;
	int err;
	int iov_idx = 0, rma_iov_idx = 0;
	ssize_t copied;
	size_t iov_offset = 0, rma_iov_offset = 0;
	size_t write_once_len, max_write_once_len;
	struct efa_proto_ep *ep;
	struct efa_proto_pke *pkt_entry;

	ep = ope->ep;

	/*
	 * Allow local iov count to be equal to 0 b/c bounce buffer's pre-registered buff/desc
	 * will be passed to rdma-core. As for a read, each write below takes a
	 * single local iov and a single remote iov, so both counts are bounded by
	 * EFA_PROTO_IOV_LIMIT rather than the device's SGE limits.
	 */
	assert((ope->iov_count == 0 && write->bytes_write_total_len == 0) ||
	       ope->iov_count <= EFA_PROTO_IOV_LIMIT);
	assert(rma->rma_iov_count > 0 && rma->rma_iov_count <= EFA_PROTO_IOV_LIMIT);

	if (write->bytes_write_total_len == 0) {
		/* According to libfabric document
		 *     https://ofiwg.github.io/libfabric/main/man/fi_rma.3.html
		 * write with 0 byte is allowed.
		 *
		 * Note that because send operation used a pkt_entry as wr_id,
		 * we had to use a pkt_entry as context for write too.
		 */
		pkt_entry = efa_proto_pke_alloc(ep, ep->efa_tx_pkt_pool, EFA_PROTO_PKE_FROM_EFA_TX_POOL);

		if (OFI_UNLIKELY(!pkt_entry))
			return -FI_EAGAIN;

		/* Provide the registered bounce buffer and its desc to rdma-core.
		 * The user provided buffer/desc will not be used for 0 byte writes.
		 * This allows the user to pass NULL for buff/desc.
		 */
		efa_proto_pke_init_write_context(
			pkt_entry, ope, pkt_entry->wiredata, 0, fi_mr_desc(pkt_entry->mr),
			rma->rma_iov[0].addr, rma->rma_iov[0].key);
		err = efa_proto_pke_write(pkt_entry);
		if (err)
			efa_proto_pke_release_tx(pkt_entry);
		return err;
	}

	if (!(ope->fi_flags & FI_INJECT))
		efa_proto_ope_try_fill_desc(ope, 0, FI_WRITE);

	assert(write->bytes_write_submitted < write->bytes_write_total_len);
	max_write_once_len = MIN(efa_env.efa_write_segment_size, efa_proto_ep_domain(ep)->device->max_rdma_size);

	assert(max_write_once_len > 0);

	err = ofi_iov_locate(ope->iov, ope->iov_count,
				 write->bytes_write_submitted,
				 &iov_idx, &iov_offset);
	if (OFI_UNLIKELY(err)) {
		EFA_WARN(FI_LOG_CQ, "ofi_iov_locate failed! err: %d\n", err);
		return err;
	}

	err = ofi_rma_iov_locate(rma->rma_iov, rma->rma_iov_count,
				 write->bytes_write_submitted,
				 &rma_iov_idx, &rma_iov_offset);
	if (OFI_UNLIKELY(err)) {
		EFA_WARN(FI_LOG_CQ, "ofi_rma_iov_locate failed! err: %d\n", err);
		return err;
	}

	while (write->bytes_write_submitted < write->bytes_write_total_len) {

		assert(iov_idx < ope->iov_count);
		assert(iov_offset < ope->iov[iov_idx].iov_len);
		assert(rma_iov_idx < rma->rma_iov_count);
		assert(rma_iov_offset < rma->rma_iov[rma_iov_idx].len);

		if (ep->efa_outstanding_tx_ops == ep->efa_max_outstanding_tx_ops)
			return -FI_EAGAIN;

		if (!ope->desc[iov_idx] && !(ope->fi_flags & FI_INJECT)) {
			/* efa_proto_ope_try_fill_desc() did not fill the desc,
			 * which means memory registration failed.
			 * return -FI_EAGAIN here will cause user to run progress
			 * engine, which will cause some memory registration
			 * in MR cache to be released.
			 */
			return -FI_EAGAIN;
		}
		pkt_entry = efa_proto_pke_alloc(ep, ep->efa_tx_pkt_pool, EFA_PROTO_PKE_FROM_EFA_TX_POOL);

		if (OFI_UNLIKELY(!pkt_entry))
			return -FI_EAGAIN;

		if (ope->fi_flags & FI_INJECT) {
			assert(ope->iov_count == 1);
			assert(ope->total_len <= ep->base_ep.inject_rma_size);
			copied = efa_proto_pke_copy_from_hmem_iov(
				ope->desc[iov_idx], pkt_entry, ope,
				sizeof(struct efa_proto_rma_context_pkt), 0,
				ope->total_len);
			if (OFI_UNLIKELY(copied < 0)) {
				EFA_WARN(FI_LOG_CQ, "copy from user buffer failed! err: %zd\n",
					 copied);
				efa_proto_pke_release_tx(pkt_entry);
				return copied;
			}
			ope->desc[0] = fi_mr_desc(pkt_entry->mr);
			efa_proto_mr_gen_capture_in_ope_desc(ope);
			ope->iov[0].iov_base = pkt_entry->wiredata + sizeof(struct efa_proto_rma_context_pkt);
		}

		write_once_len = MIN(ope->iov[iov_idx].iov_len - iov_offset,
				    rma->rma_iov[rma_iov_idx].len -
					    rma_iov_offset);
		write_once_len = MIN(write_once_len, max_write_once_len);

		efa_proto_pke_init_write_context(
			pkt_entry, ope,
			(char *) ope->iov[iov_idx].iov_base + iov_offset,
			write_once_len, ope->desc[iov_idx],
			rma->rma_iov[rma_iov_idx].addr + rma_iov_offset,
			rma->rma_iov[rma_iov_idx].key);
		err = efa_proto_pke_write(pkt_entry);
		if (err) {
			EFA_WARN(FI_LOG_CQ, "efa_proto_pke_write failed! err: %d\n", err);
			efa_proto_pke_release_tx(pkt_entry);
			return err;
		}

		write->bytes_write_submitted += write_once_len;

		iov_offset += write_once_len;
		assert(iov_offset <= ope->iov[iov_idx].iov_len);
		if (iov_offset == ope->iov[iov_idx].iov_len) {
			iov_idx += 1;
			iov_offset = 0;
		}

		rma_iov_offset += write_once_len;
		assert(rma_iov_offset <= rma->rma_iov[rma_iov_idx].len);
		if (rma_iov_offset == rma->rma_iov[rma_iov_idx].len) {
			rma_iov_idx += 1;
			rma_iov_offset = 0;
		}
	}

	return 0;
}

int efa_proto_ope_post_remote_read_or_queue(
	struct efa_proto_ope *ope, struct efa_proto_rma_target *rma,
	struct efa_proto_read_progress *read, uint64_t offset)
{
	int err;

	err = efa_proto_ope_prepare_to_post_read(ope, rma, read, offset);
	if (err) {
		EFA_WARN(FI_LOG_CQ, "Prepare to post read failed. err=%d\n", err);
		return err;
	}

	err = efa_proto_ope_post_read(ope, rma, read);
	switch (err) {
	case -FI_EAGAIN:
		dlist_insert_tail(&ope->queued_entry,
				  &ope->ep->ope_queued_list);
		efa_proto_ep_enqueue_progress_list(ope->ep);
		ope->internal_flags |= EFA_PROTO_OPE_QUEUED_READ;
		err = 0;
		break;
	case -FI_ENOMR:
		/* We want to fallback to long CTS, so just return FI_ENOMR
		 * without printing warning
		 */
	case 0:
		break;
	default:
		EFA_WARN(FI_LOG_CQ, "RDMA post read failed. errno=%d.\n", err);
		break;
	}
	return err;
}

/**
 * @brief Repost the reads of an ope whose reads were queued
 *
 * The ope is a device read txe, or an rxe that reads its data from the sender.
 * This is generic code that picks the txe or rxe layout by the ope's type, as
 * a queued read can be either. efa_proto_ope_recv_progress() does the same.
 */
static int efa_proto_ope_post_queued_read(struct efa_proto_ope *ope)
{
	struct efa_proto_txe_device_read *device_read;
	struct efa_proto_rxe_reader *reader;

	if (ope->type == EFA_PROTO_RXE) {
		reader = efa_proto_rxe_reader(ope);
		return efa_proto_ope_post_read(ope, &reader->rma, &reader->read);
	}

	device_read = efa_proto_device_read_txe(ope);
	return efa_proto_ope_post_read(ope, &device_read->rma_txe.rma,
				       &device_read->read);
}

/**
 * @brief post a local read request, queue it if necessary
 *
 * a local read request is posted to copy data from a packet
 * entry to user posted receive buffer on device.
 *
 * @param[in]		rxe	which has the receive buffer information
 * @param[in]		rx_data_offset	offset of data in the receive buffer
 * @param[in]		pkt_entry	which has the data
 * @param[in]		pkt_data	pointer to the data in the packet entry
 * @param[in]		data_size	size of the data
 * @return		0 on success, negative error code on failure
 */
int efa_proto_rxe_post_local_read_or_queue(struct efa_proto_ope *rxe,
					  size_t rx_data_offset,
					  struct efa_proto_pke *pkt_entry,
					  char *pkt_data, size_t data_size)
{
	int err;
	struct iovec iov[EFA_PROTO_IOV_LIMIT];
	void *desc[EFA_PROTO_IOV_LIMIT];
	size_t iov_count;
	struct fi_rma_iov rma_iov;
	struct efa_proto_txe_device_read *device_read;
	struct fi_msg_rma msg_rma;
	struct efa_proto_ope *txe;

	efa_proto_tracepoint(rx_pke_local_read_copy_payload_begin, (size_t) pkt_entry, pkt_entry->payload_size, rxe->msg_id, (size_t) rxe->cq_entry.op_context, rxe->total_len);
	/* setup rma_iov, which is pointing to buffer in the packet entry */
	rma_iov.addr = (uint64_t)pkt_data;
	rma_iov.len = data_size;
	/* if pkt_entry memory is not registered, efa_proto_ope_prepare_local_read_pkt_entry_mr()
	 * will clone a packet entry from read_copy pkt pool, whose memory is registered.
	 * The clone can fail due to temporary out of resource, therefore cannot be called
	 * from inside efa_proto_ope_post_read().
	 */
	rma_iov.key = (pkt_entry->mr) ? fi_mr_key(pkt_entry->mr) : 0;

	/* setup iov */
	assert(pkt_entry->ope == rxe);
	assert(efa_mr_is_hmem(rxe->desc[0]));
	iov_count = rxe->iov_count;
	memcpy(iov, rxe->iov, rxe->iov_count * sizeof(struct iovec));
	memcpy(desc, rxe->desc, rxe->iov_count * sizeof(void *));
	ofi_consume_iov_desc(iov, desc, &iov_count, rx_data_offset);
	if (iov_count == 0) {
		EFA_WARN(FI_LOG_CQ,
			"data_offset %ld out of range\n",
			rx_data_offset);
		efa_proto_pke_release_rx(pkt_entry);
		return -FI_ETRUNC;
	}

	assert(efa_mr_is_hmem(rxe->desc[0]));
	err = ofi_truncate_iov(iov, &iov_count, data_size);
	if (err) {
		EFA_WARN(FI_LOG_CQ,
			"data_offset %ld data_size %ld out of range\n",
			rx_data_offset, data_size);
		efa_proto_pke_release_rx(pkt_entry);
		return -FI_ETRUNC;
	}

	msg_rma.msg_iov = iov;
	msg_rma.desc = desc;
	msg_rma.iov_count = iov_count;
	msg_rma.addr = FI_ADDR_NOTAVAIL;
	msg_rma.rma_iov = &rma_iov;
	msg_rma.rma_iov_count = 1;
	msg_rma.context = NULL;
	msg_rma.data = 0;

	txe = efa_proto_rma_alloc_txe(rxe->ep, NULL, &msg_rma, ofi_op_read_req,
				    0 /* flags */, 0 /* internal_flags */);
	if (!txe) {
		efa_proto_pke_release_rx(pkt_entry);
		return -FI_ENOBUFS;
	}

	device_read = efa_proto_device_read_txe(txe);
	device_read->local_read_pkt_entry = pkt_entry;
	txe->internal_flags |= EFA_PROTO_OPE_INTERNAL;
	/* Clear FI_MORE inherited from tx_op_flags so the local read rings the doorbell */
	txe->fi_flags &= ~FI_MORE;
	err = efa_proto_ope_post_remote_read_or_queue(txe,
						      &device_read->rma_txe.rma,
						      &device_read->read, 0);
	/* The rx pkts are held until the local read completes */
	if (err) {
		efa_proto_pke_release_rx(device_read->local_read_pkt_entry);
		device_read->local_read_pkt_entry = NULL;
		efa_proto_txe_release(txe);
	} else {
		/*Local RDMA read posted*/
		efa_proto_pke_mark_held(device_read->local_read_pkt_entry);
		/*
		 * TODO: post the copy read on the rxe instead of an internal
		 * txe, so the rxe's own WR accounting covers it and this
		 * explicit reference is unnecessary.
		 */
		/* Keep the rxe alive until this copy lands in its buffer. */
		rxe->efa_outstanding_tx_ops++;
	}
	return err;
}

/**
 * @brief post a single non-REQ ctrl packet.
 *
 * Builds the packet by calling the init function for its type. CTSDATA is also
 * non-REQ but is not handled here: it is multiple packets and is posted by the
 * progress engine.
 *
 * @param[in]   ope             pointer to efa_proto_ope. (either a txe or an rxe)
 * @param[in]   pkt_type        non-REQ packet type.
 * @return      On success return 0, otherwise return a negative libfabric error
 *              code. -FI_EAGAIN when no TX packet is available.
 */
static ssize_t efa_proto_ope_post_nonreq_ctrl(struct efa_proto_ope *ope, int pkt_type)
{
	struct efa_proto_ep *ep = ope->ep;
	struct efa_proto_pke *pkt_entry;
	/* Set alongside the init call so the type is switched on only once. */
	void (*pke_handle_sent)(struct efa_proto_pke *pkt_entry) = NULL;
	ssize_t err;

	assert(!efa_proto_pkt_type_is_req(pkt_type));
	assert(ep->efa_max_outstanding_tx_ops >=
	       ep->efa_outstanding_tx_ops + ep->efa_rnr_queued_pkt_cnt);

	if (efa_proto_ep_get_available_tx_pkts(ep) == 0)
		return -FI_EAGAIN;

	pkt_entry = efa_proto_pke_alloc(ep, ep->efa_tx_pkt_pool,
				      EFA_PROTO_PKE_FROM_EFA_TX_POOL);
	if (OFI_UNLIKELY(!pkt_entry))
		return -FI_EAGAIN;

	/* Staged here, not in a local, because callers read back slot 0. */
	ep->send_pkt_entry_vec[0] = pkt_entry;
	ep->send_pkt_entry_vec_size = 1;

	switch (pkt_type) {
	case EFA_PROTO_CTS_PKT:
		err = efa_proto_pke_init_cts(pkt_entry, ope);
		pke_handle_sent = &efa_proto_pke_handle_cts_sent;
		break;
	case EFA_PROTO_READRSP_PKT:
		/* READRSP carries data from the start of the buffer. */
		assert(efa_proto_rxe_read_rsp_send_progress(ope)->bytes_sent ==
		       0);
		err = efa_proto_pke_init_readrsp(pkt_entry, ope);
		pke_handle_sent = &efa_proto_pke_handle_readrsp_sent;
		break;
	case EFA_PROTO_EOR_PKT:
		err = efa_proto_pke_init_eor(pkt_entry, ope);
		break;
	case EFA_PROTO_ATOMRSP_PKT:
		err = efa_proto_pke_init_atomrsp(pkt_entry, ope);
		break;
	case EFA_PROTO_RECEIPT_PKT:
		err = efa_proto_pke_init_receipt(pkt_entry, ope);
		break;
	case EFA_PROTO_READ_NACK_PKT:
		err = efa_proto_pke_init_read_nack(pkt_entry, ope);
		break;
	case EFA_PROTO_PEER_ERROR_PKT:
		err = efa_proto_pke_init_peer_error_for_ope(pkt_entry, ope);
		break;
	default:
		EFA_WARN(FI_LOG_EP_CTRL,
			 "Cannot post unknown non-REQ ctrl pkt type %d for ope type %d, ope id %u\n",
			 pkt_type, ope->type, efa_proto_ope_get_ope_id(ope));
		assert(0 && "unknown non-REQ ctrl packet type to post");
		err = -FI_EINVAL;
		break;
	}

	if (OFI_UNLIKELY(err))
		goto release;

	/* No non-REQ packet type is eager, so FI_MORE never applies here. */
	err = efa_proto_pke_sendv(ep->send_pkt_entry_vec, 1, 0);
	if (OFI_UNLIKELY(err))
		goto release;

	/* TODO: a non-REQ packet setting REQ_SENT looks wrong. Revisit
	 * separately. */
	ope->peer->flags |= EFA_PROTO_PEER_REQ_SENT;
	/* Only CTS and READRSP have anything to do once the device takes the WR. */
	if (pke_handle_sent)
		pke_handle_sent(pkt_entry);

	return FI_SUCCESS;

release:
	efa_proto_pke_release_tx(pkt_entry);
	return err;
}

/**
 * @brief post ctrl packet(s) according to packet type.
 *
 * Routes by packet type: a non-REQ ctrl packet is built here, a REQ packet goes
 * to the protocol that owns it. Each arm checks TX packet availability itself.
 *
 * @param[in]   ope             pointer to efa_proto_ope. (either a txe or an rxe)
 * @param[in]   pkt_type        packet type.
 * @return      On success return 0, otherwise return a negative libfabric error code.
 */
static ssize_t efa_proto_ope_post_ctrl(struct efa_proto_ope *ope, int pkt_type)
{
	if (!efa_proto_pkt_type_is_req(pkt_type))
		return efa_proto_ope_post_nonreq_ctrl(ope, pkt_type);

	if (ope->type == EFA_PROTO_TXE && ope->proto->construct_tx_pkes) {
		/* The proto post functions read txe->req_pkt_type, not pkt_type. */
		assert(pkt_type == ope->req_pkt_type);
		/* construct_tx_pkes() only asserts there is room, and unlike
		 * the other callers we have no earlier check to lean on. */
		if (efa_proto_ep_get_available_tx_pkts(ope->ep) == 0)
			return -FI_EAGAIN;
		if (efa_proto_pkt_type_is_rtm(pkt_type))
			return efa_proto_msg_post_rtm_proto(ope->ep, ope, ope->proto);
		return efa_proto_rma_post_write_proto(ope->ep, ope, ope->proto);
	}

	EFA_WARN(FI_LOG_EP_CTRL,
		 "Cannot post REQ packet type %d: its protocol %s does "
		 "not construct REQ packets\n",
		 pkt_type, ope->proto->name);
	return -FI_EINVAL;
}

/**
 * @brief post packet(s) according to packet type. Queue the post if -FI_EAGAIN is encountered.
 *
 * This function will call efa_proto_ope_post_ctrl() to post packet(s) according to packet type.
 * If efa_proto_ope_post_ctrl() returned -FI_EAGAIN, this function will put the txe in efa_domain's
 * queued_list. The progress engine will try to post the packet later.
 *
 * This function is mainly used by packet handler to post responsive ctrl packet (such as EOR and CTS).
 *
 * @param[in]   ope             pointer to efa_proto_ope. (either a txe or an rxe)
 * @param[in]   pkt_type        packet type.
 * @return      On success return 0, otherwise return a negative libfabric error code.
 */
ssize_t efa_proto_ope_post_send_or_queue(struct efa_proto_ope *ope, int pkt_type)
{
	ssize_t err;

	err = efa_proto_ope_post_ctrl(ope, pkt_type);
	if (err == -FI_EAGAIN) {
		assert(!(ope->internal_flags & EFA_PROTO_OPE_QUEUED_RNR));
		ope->internal_flags |= EFA_PROTO_OPE_QUEUED_CTRL;
		ope->queued_ctrl_type = pkt_type;
		dlist_insert_tail(&ope->queued_entry,
				  &ope->ep->ope_queued_list);
		efa_proto_ep_enqueue_progress_list(ope->ep);
		err = 0;
	}

	return err;
}

bool efa_proto_ope_is_internal_atomic_response(const struct efa_proto_ope *ope, int pkt_type){
	if (ope->type != EFA_PROTO_RXE)
		return false;

	if (!(ope->internal_flags & EFA_PROTO_OPE_INTERNAL))
		return false;

	if (pkt_type == EFA_PROTO_RECEIPT_PKT)
		return ope->op == ofi_op_atomic;

	if (pkt_type == EFA_PROTO_ATOMRSP_PKT)
		return ope->op == ofi_op_atomic_fetch ||
		       ope->op == ofi_op_atomic_compare;

	return false;
}

/**
 * @brief Repost the ope that was queued before a handshake is made with peer
 *
 * @param ope efa proto ope
 * @return ssize_t 0 on success, negative integer on failure.
 */
ssize_t efa_proto_ope_repost_ope_queued_before_handshake(struct efa_proto_ope *ope)
{
	ssize_t err;

	assert(ope->internal_flags & EFA_PROTO_OPE_QUEUED_BEFORE_HANDSHAKE);

	if (!(ope->peer->flags & EFA_PROTO_PEER_HANDSHAKE_RECEIVED))
		return -FI_EAGAIN;

	switch (ope->op) {
	case ofi_op_msg: /* fall through */
	case ofi_op_tagged:
		if (ope->proto->construct_tx_pkes)
			return efa_proto_msg_repost_rtm_proto(ope->ep, ope);
		EFA_WARN(FI_LOG_EP_DATA,
			 "Cannot repost op %u msg_id %u queued before "
			 "handshake: its protocol %s does not construct "
			 "REQ packets\n",
			 ope->op, ope->msg_id, ope->proto->name);
		return -FI_EINVAL;
	/* An RMA chooses its protocol now that the peer's handshake arrived */
	case ofi_op_write:
		err = efa_proto_rma_choose_write_protocol(ope->ep, ope);
		return err ? err : efa_proto_rma_post_write(ope->ep, ope);
	case ofi_op_read_req:
		err = efa_proto_rma_choose_read_protocol(ope->ep, ope);
		return err ? err : efa_proto_rma_post_read(ope->ep, ope);
	case ofi_op_atomic: /* fall through */
	case ofi_op_atomic_fetch: /* fall through */
	case ofi_op_atomic_compare:
		return efa_proto_atomic_post(ope);
	default:
		EFA_WARN(FI_LOG_EP_DATA, "Unknown operation type: %d\n", ope->op);
		return -FI_EINVAL;
	}
}

int efa_proto_ope_process_queued_ope(struct efa_proto_ope *ope)
{
	int ret = 0;
	bool peer_abort_owns_txe = false;
	bool release_atomic_response = false;
	bool release_atomic_txe = false;
	struct efa_proto_ep *ep = ope->ep;
	struct dlist_entry *tmp;
	struct efa_proto_pke *pkt_entry;
	/*
	 * Default reason for the error path: a packet-post failure. Overridden
	 * to FI_EFA_ERR_PEER_ABORTED below only when the MR gen check fails.
	 */
	int prov_errno = FI_EFA_ERR_PKT_POST;
	uint32_t flag = ope->internal_flags & EFA_PROTO_OPE_QUEUED_FLAGS;
	int queued_response_pkt_type = -1;

	if (!flag)
		return 0;

	/*
	 * The queued flags are mutually exclusive: an ope is linked onto
	 * ope_queued_list through a single queued_entry node, so at most one
	 * EFA_PROTO_OPE_QUEUED_* bit can be set at a time.
	 */
	assert((flag & (flag - 1)) == 0);

	if (flag == EFA_PROTO_OPE_QUEUED_READ && ope->type == EFA_PROTO_TXE &&
	    efa_proto_pke_drain_failed_cts_read(ope))
		return 0;

	/*
	 * Strip stale FI_MORE: the flushing (non-FI_MORE) operation that followed
	 * this ope may have already been posted while it sat in the queue. Replaying
	 * FI_MORE now could leave WQEs staged with no later post to ring the doorbell.
	 */
	ope->fi_flags &= ~FI_MORE;

	/* Capture the type even if MR validation skips dispatch, and before
	 * reposting can remove the packet from the queue.
	 */
	if (flag == EFA_PROTO_OPE_QUEUED_RNR) {
		assert(!dlist_empty(&ope->queued_pkts));
		pkt_entry = container_of(ope->queued_pkts.next, struct efa_proto_pke, entry);
		queued_response_pkt_type = efa_proto_pkt_type_of(pkt_entry);
	} else if (flag == EFA_PROTO_OPE_QUEUED_CTRL) {
		queued_response_pkt_type = ope->queued_ctrl_type;
	}

	if (efa_proto_mr_gen_check_ope(ope)) {
		switch (flag) {
		case EFA_PROTO_OPE_QUEUED_BEFORE_HANDSHAKE:
			ret = efa_proto_ope_repost_ope_queued_before_handshake(ope);
			break;
		case EFA_PROTO_OPE_QUEUED_RNR:
			ret = efa_proto_ep_post_queued_pkts(ope->ep, &ope->queued_pkts);
			break;
		case EFA_PROTO_OPE_QUEUED_CTRL:
			ret = efa_proto_ope_post_ctrl(ope, ope->queued_ctrl_type);
			break;
		case EFA_PROTO_OPE_QUEUED_READ:
			ret = efa_proto_ope_post_queued_read(ope);
			break;
		default:
			break;
		}
	} else {
		/*
		 * The source MR was closed since dispatch (gen check failed).
		 * This is a peer/MR abort, not a packet-post failure, so report
		 * the dedicated peer-abort reason code -- matching
		 * efa_proto_ep_progress_peers_and_queues().
		 */
		ret = -FI_ECANCELED;
		prov_errno = FI_EFA_ERR_PEER_ABORTED;
	}

	if (OFI_UNLIKELY(ret)) {
		if (ret == -FI_EAGAIN)
			return ret;

		assert(ope->type == EFA_PROTO_TXE || ope->type == EFA_PROTO_RXE);

		/* Terminal retry failures must leave no queued work; error handlers may
		 * return early for operations already in the error state.
		 */
		dlist_foreach_container_safe(&ope->queued_pkts, struct efa_proto_pke,
									pkt_entry, entry, tmp)
			efa_proto_pke_release_tx(pkt_entry);
		dlist_remove(&ope->queued_entry);
		ope->internal_flags &= ~flag;

		if (queued_response_pkt_type == EFA_PROTO_PEER_ERROR_PKT &&
		    (ope->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING)) {
			if (ope->type == EFA_PROTO_TXE)
				efa_proto_txe_progress_peer_abort_if_drained(ope);
			else
				efa_proto_rxe_release_peer_abort_if_drained(ope);
			return ret;
		}

		/* Release terminal atomic responses after queue bookkeeping. */
		release_atomic_txe = (ope->type == EFA_PROTO_TXE &&
				      ope->proto == &efa_proto_atomic);
		release_atomic_response =
			efa_proto_ope_is_internal_atomic_response(ope, queued_response_pkt_type);
		if (ope->type == EFA_PROTO_TXE)
			peer_abort_owns_txe = efa_proto_txe_handle_error_impl(
				ope, -ret, prov_errno, flag != EFA_PROTO_OPE_QUEUED_BEFORE_HANDSHAKE);
		else
			efa_proto_rxe_handle_error(ope, -ret, prov_errno);

	} else {
		ope->internal_flags &= ~flag;
		dlist_remove(&ope->queued_entry);
	}

	if (flag == EFA_PROTO_OPE_QUEUED_BEFORE_HANDSHAKE)
		--ep->ope_queued_before_handshake_cnt;

	if (peer_abort_owns_txe)
		return ret;

	if (release_atomic_txe) {
		assert(ope->efa_outstanding_tx_ops == 0);
		efa_proto_txe_release(ope);
	} else if (ope->type == EFA_PROTO_TXE) {
		efa_proto_txe_release_error_if_drained(ope);
	} else if (release_atomic_response) {
		assert(ope->efa_outstanding_tx_ops == 0);
		efa_proto_rxe_release(ope);
	} else if (ope->type == EFA_PROTO_RXE) {
		efa_proto_rxe_release_control_error_if_drained(ope, queued_response_pkt_type);
	}

	return ret;
}
