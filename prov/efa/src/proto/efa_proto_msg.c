/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include <stdlib.h>
#include <string.h>
#include "ofi.h"
#include <ofi_util.h>
#include <ofi_iov.h>

#include "efa.h"
#include "efa_proto_fabric.h"

#include "efa_proto_msg.h"
#include "efa_proto_srx.h"
#include "efa_proto_rxe_map.h"
#include "efa_proto_pke_cmd.h"
#include "efa_proto_pke_rtm.h"
#include "efa_proto_pke_utils.h"
#include "efa_proto_pke_req.h"

#include "efa_mr.h"
#include "efa_proto_proto.h"
#include "protocols/efa_proto_proto_eager.h"
#include "protocols/efa_proto_proto_zero_copy.h"
#include "efa_proto_tracepoint.h"

/**
 * This file define the msg ops functions.
 * It is consisted of the following sections:
 *     send functions,
 *     receive functions and
 *     ops structure
 */

/**
 *  Send function
 */

/**
 * @brief Send the packet entries a protocol's construct_tx_pkes() just built.
 *
 * Shared by fresh send (#efa_proto_msg_post_rtm_proto) and repost
 * (#efa_proto_msg_repost_rtm_proto) paths. This function assumes that
 * ep->send_pkt_entry_vec and ep->send_pkt_entry_vec_size are set.
 * It posts the pkes to the device and rolls back the packet entries
 * if the post failed.
 *
 * @param[in,out]	ep		endpoint
 * @param[in,out]	txe		send operation whose packets were
 *					constructed
 * @param[in]		proto		protocol that constructed them
 * @param[in]		pke_send_flags	flags construct_tx_pkes() asked for when
 *					posting, currently either 0 or FI_MORE
 * @return 0 on success, negative errno on failure. On failure the packet
 *	   entries have been released and the caller still owns only the txe.
 */
static inline ssize_t efa_proto_msg_send_constructed_pkes(
	struct efa_proto_ep *ep, struct efa_proto_ope *txe,
	struct efa_proto_protocol *proto, uint64_t pke_send_flags)
{
	ssize_t err;
	int i;

	assert(efa_proto_pkt_type_is_rtm(txe->req_pkt_type));

	/* There has to be at least one packet to post */
	assert(ep->send_pkt_entry_vec_size > 0);

	err = efa_proto_pke_sendv(ep->send_pkt_entry_vec,
				ep->send_pkt_entry_vec_size,
				pke_send_flags);
	if (err) {
		if (err != -FI_EAGAIN)
			EFA_WARN(FI_LOG_EP_DATA,
				 "%s protocol: posting %zu pkts of pkt type %u failed, msg_id %u, total_len %" PRIu64 ": %s\n",
				 proto->name, ep->send_pkt_entry_vec_size,
				 txe->req_pkt_type, txe->msg_id, txe->total_len,
				 fi_strerror(-err));
		for (i = 0; i < ep->send_pkt_entry_vec_size; ++i)
			efa_proto_pke_release_tx(ep->send_pkt_entry_vec[i]);
		return err;
	}

	txe->peer->flags |= EFA_PROTO_PEER_REQ_SENT;

	proto->handle_tx_pkes_posted(ep, txe);
	return FI_SUCCESS;
}

/**
 * @brief Post a send on the protocol path.
 *
 * Called from efa_proto_msg_generic_send() for a fresh send, and from
 * efa_proto_ope_post_ctrl() for a REQ ctrl packet. The repost after a
 * pre-handshake queue is a separate entry point,
 * #efa_proto_msg_repost_rtm_proto, because its contract differs.
 *
 * @param[in,out]	ep	endpoint
 * @param[in,out]	txe	send operation, filled by efa_proto_proto_txe_fill
 * @param[in]		proto	protocol selected for this operation
 * @return 0 on success, negative errno on failure. On failure the caller
 *	   releases the txe and rolls back peer->next_msg_id.
 */
ssize_t efa_proto_msg_post_rtm_proto(struct efa_proto_ep *ep,
				    struct efa_proto_ope *txe,
				    struct efa_proto_protocol *proto)
{
	uint64_t pke_send_flags = 0;
	ssize_t err;

	assert(txe->proto == proto);

	err = proto->construct_tx_pkes(ep, txe, &pke_send_flags);
	if (err)
		return err;

	return efa_proto_msg_send_constructed_pkes(ep, txe, proto,
						 pke_send_flags);
}

/**
 * @brief Repost a send that was queued before the handshake completed.
 *
 * Called only from efa_proto_ope_repost_ope_queued_before_handshake(), once the
 * peer's handshake has arrived.
 *
 * The same rule binds what this function does before construct_tx_pkes(): the
 * available-TX-packet check below returns -FI_EAGAIN without reaching the
 * protocol at all, so the next attempt starts again from the top. That is why
 * the protocol reselect it runs first is a plain assignment.
 *
 * @param[in,out]	ep	endpoint
 * @param[in,out]	txe	queued send operation, whose txe->proto this
 *				function may replace
 * @return 0 on success, negative errno on failure. -FI_EAGAIN leaves the txe
 *	   queued for another attempt.
 */
ssize_t efa_proto_msg_repost_rtm_proto(struct efa_proto_ep *ep,
				     struct efa_proto_ope *txe)
{
	struct efa_proto_protocol *proto;
	uint64_t pke_send_flags = 0;
	ssize_t err;

	assert(txe->proto);
	assert(txe->internal_flags & EFA_PROTO_OPE_QUEUED_BEFORE_HANDSHAKE);
	assert(txe->peer->flags & EFA_PROTO_PEER_HANDSHAKE_RECEIVED);

	/*
	 * Now that we have the handshake from the peer, we know for sure if we
	 * are talking to an old peer that is in zero-copy receive mode.
	 * So we have to check again if we need to use the zero-copy protocol.
	 */
	efa_proto_proto_zero_copy_reselect_queued_before_handshake(txe);
	proto = txe->proto;

	if (efa_proto_ep_get_available_tx_pkts(ep) == 0)
		return -FI_EAGAIN;

	txe->msg_id = txe->peer->next_msg_id++;
	err = proto->construct_tx_pkes(ep, txe, &pke_send_flags);
	if (!err)
		err = efa_proto_msg_send_constructed_pkes(ep, txe, proto,
						       pke_send_flags);

	if (err) {
		txe->peer->next_msg_id--;
		return err;
	}

	efa_proto_tracepoint(send_begin, txe->msg_id,
			   (size_t) txe->cq_entry.op_context, txe->total_len);
	return FI_SUCCESS;
}

static inline
ssize_t efa_proto_msg_generic_send(struct efa_proto_ep *ep, const struct fi_msg *msg,
			     uint64_t tag, uint32_t op, uint64_t fi_flags,
			     uint32_t internal_flags)
{
	ssize_t err;
	struct efa_proto_ope *txe;
	struct efa_proto_peer *peer;
	size_t available_tx_pkts;
	struct efa_proto_protocol *proto;

	efa_proto_tracepoint(send_begin_msg_context,
		    (size_t) msg->context, (size_t) msg->addr);

	assert(msg->iov_count <= ep->base_ep.info->tx_attr->iov_limit);

	efa_perfset_start(ep, perf_efa_tx);
	EFA_GENLOCK_LOCK(&ep->srx_lock, efa_srx_lock_sym);
	peer = efa_proto_ep_get_peer_explicit(ep, msg->addr);
	if (OFI_UNLIKELY(!peer)) {
		EFA_WARN(FI_LOG_EP_DATA,
			 "fi_send to fi_addr %lu which has no peer. Was it "
			 "removed by fi_av_remove?\n", msg->addr);
		err = -FI_EINVAL;
		goto out;
	}
	if (peer->flags & EFA_PROTO_PEER_IN_BACKOFF) {
		err = -FI_EAGAIN;
		goto out;
	}

	// Handle case when there are no TX packets available
	available_tx_pkts = efa_proto_ep_get_available_tx_pkts(ep);
	if (OFI_UNLIKELY(available_tx_pkts == 0)) {
		err = -FI_EAGAIN;
		goto out;
	}

	txe = ofi_buf_alloc(ep->base_ep.txe_pool);
	if (OFI_UNLIKELY(!txe)) {
		err = -FI_EAGAIN;
		goto out;
	}

	/*
	 * A peer with zero-copy receive enabled rejects any packet that carries
	 * a protocol header, so the zero-copy protocol is its only option: go
	 * straight to it. Keeping it out of efa_proto_protocols[] spares every
	 * other send a walk past a protocol it can never use.
	 *
	 * If we're entering the zero-copy mode, then we are guaranteed that
	 * the application will not send tagged messages or messages larger
	 * than the MTU size (see efa_proto_ep->peer_may_have_zcpy_rx)
	 */
	if (efa_proto_peer_expects_zero_hdr_data_transfer(peer)) {
		proto = &efa_proto_protocol_zero_copy;
		txe->proto = proto;
		efa_proto_proto_txe_init_buffers(ep, msg, txe);
	} else {
		err = efa_proto_proto_select_send_protocol(ep, peer, msg, op,
							 fi_flags, txe, &proto);
		if (err) {
			/*
			 * Selection can fail before the txe is constructed, e.g.
			 * when p2p is required but unavailable for the source
			 * buffer. An unconstructed txe is on no list and owns no
			 * memory registration, so return it straight to the pool
			 * instead of through efa_proto_txe_release().
			 */
			ofi_buf_free(txe);
			goto out;
		}
	}

	assert(proto);

	efa_proto_proto_txe_fill(txe, ep, peer, msg, op, tag, fi_flags,
			       internal_flags, proto);

	/*
	 * For backwards compatibility: if the peer may have zero-copy receive
	 * enabled, we must complete handshake before sending so we can discover
	 * the peer's user_recv_qp and route packets accordingly. The protocol
	 * selected above assumed the peer accepts headers, so the repost after
	 * the handshake revisits that choice; see
	 * efa_proto_proto_zero_copy_reselect_queued_before_handshake().
	 *
	 * Other protos check for peer capabilities during proto selection
	 * via efa_proto_interop_rdma_read(), so no need to wait for a
	 * handshake
	 */
	if (ep->peer_may_have_zcpy_rx &&
	    !(peer->flags & EFA_PROTO_PEER_HANDSHAKE_RECEIVED)) {
		/*
		 * peer_may_have_zcpy_rx is false when FI_ORDER_SAS is requested, so
		 * this path does not require submission-order msg_ids. Defer allocation
		 * until repost so an RTM that never posts cannot leave a permanent hole
		 * in the receiver's reorder window.
		 */
		err = efa_proto_ep_enforce_handshake_for_txe(ep, txe);
		if (err)
			efa_proto_txe_release(txe);
		goto out;
	}

	txe->msg_id = peer->next_msg_id++;
	efa_proto_tracepoint(send_begin, txe->msg_id,
			   (size_t) txe->cq_entry.op_context, txe->total_len);

	err = efa_proto_msg_post_rtm_proto(ep, txe, proto);
	if (err) {
		efa_proto_txe_release(txe);
		peer->next_msg_id--;
	}

out:
	EFA_GENLOCK_UNLOCK(&ep->srx_lock, efa_srx_lock_sym);
	efa_perfset_end(ep, perf_efa_tx);
	return err;
}

/**
 *   Non-tagged send ops function
 */
static
ssize_t efa_proto_msg_sendmsg(struct fid_ep *ep, const struct fi_msg *msg,
			uint64_t flags)
{
	struct efa_proto_ep *efa_proto_ep;
	void *shm_desc[EFA_PROTO_IOV_LIMIT] = {NULL};
	struct fi_msg *shm_msg;
	void **efa_desc = NULL;
	fi_addr_t efa_addr;
	fi_addr_t shm_addr;
	int ret;

	efa_proto_ep = container_of(ep, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);

	ret = efa_proto_attempt_to_sync_memops_iov(efa_proto_ep, (struct iovec *)msg->msg_iov, msg->desc, msg->iov_count);
	if (ret)
		return ret;

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, msg->addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			shm_msg = (struct fi_msg *)msg;
			if (msg->desc) {
				efa_desc = msg->desc;
				efa_proto_get_desc_for_shm(msg->iov_count, msg->desc, shm_desc);
				shm_msg->desc = shm_desc;
			}
			efa_addr = msg->addr;
			shm_msg->addr = shm_addr;
			ret = fi_sendmsg(efa_proto_ep->shm_ep, shm_msg, flags);
			/* Recover the application msg */
			if (efa_desc)
				shm_msg->desc = efa_desc;
			shm_msg->addr = efa_addr;
			return ret;
		}
	}

	ret = efa_proto_msg_generic_send(efa_proto_ep, msg, 0, ofi_op_msg, flags, 0);
	return ret;
}

static
ssize_t efa_proto_msg_sendv(struct fid_ep *ep, const struct iovec *iov,
		      void **desc, size_t count, fi_addr_t dest_addr,
		      void *context)
{
	struct efa_proto_ep *efa_proto_ep;
	struct fi_msg msg = {0};
	void *shm_desc[EFA_PROTO_IOV_LIMIT] = {NULL};
	fi_addr_t shm_addr;
	int ret;

	efa_proto_ep = container_of(ep, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);

	ret = efa_proto_attempt_to_sync_memops_iov(efa_proto_ep, (struct iovec *)iov, desc, count);
	if (ret)
		return ret;

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, dest_addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			if (desc)
				efa_proto_get_desc_for_shm(count, desc, shm_desc);
			return fi_sendv(efa_proto_ep->shm_ep, iov, shm_desc, count, shm_addr, context);
		}
	}

	efa_proto_msg_construct(&msg, iov, desc, count, dest_addr, context, 0);

	ret = efa_proto_msg_generic_send(efa_proto_ep, &msg, 0, ofi_op_msg, efa_proto_tx_flags(efa_proto_ep), 0);
	return ret;
}

static
ssize_t efa_proto_msg_send(struct fid_ep *ep, const void *buf, size_t len,
		     void *desc, fi_addr_t dest_addr, void *context)
{
	struct iovec iov;
	struct efa_proto_ep *efa_proto_ep;
	void *shm_desc[EFA_PROTO_IOV_LIMIT] = {NULL};
	struct fi_msg msg = {0};
	fi_addr_t shm_addr;
	int ret;

	iov.iov_base = (void *)buf;
	iov.iov_len = len;
	efa_proto_ep = container_of(ep, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
	assert(len <= efa_proto_ep->base_ep.max_msg_size);

	ret = efa_proto_attempt_to_sync_memops_iov(efa_proto_ep, &iov, &desc, 1);
	if (ret)
		return ret;

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, dest_addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			if (desc)
				efa_proto_get_desc_for_shm(1, &desc, shm_desc);
			return fi_send(efa_proto_ep->shm_ep, buf, len, desc? shm_desc[0] : NULL, shm_addr, context);
		}
	}

	efa_proto_msg_construct(&msg, &iov, &desc, 1, dest_addr, context, 0);

	ret = efa_proto_msg_generic_send(efa_proto_ep, &msg, 0, ofi_op_msg, efa_proto_tx_flags(efa_proto_ep), 0);
	return ret;
}

static
ssize_t efa_proto_msg_senddata(struct fid_ep *ep, const void *buf, size_t len,
			 void *desc, uint64_t data, fi_addr_t dest_addr,
			 void *context)
{
	struct fi_msg msg = {0};
	struct iovec iov;
	struct efa_proto_ep *efa_proto_ep;
	void *shm_desc[EFA_PROTO_IOV_LIMIT] = {NULL};
	fi_addr_t shm_addr;
	int ret;

	efa_proto_ep = container_of(ep, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
	assert(len <= efa_proto_ep->base_ep.max_msg_size);

	iov.iov_base = (void *)buf;
	iov.iov_len = len;

	ret = efa_proto_attempt_to_sync_memops_iov(efa_proto_ep, &iov, &desc, 1);
	if (ret)
		return ret;

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, dest_addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			if (desc)
				efa_proto_get_desc_for_shm(1, &desc, shm_desc);
			return fi_senddata(efa_proto_ep->shm_ep, buf, len, desc? shm_desc[0] : NULL, data, shm_addr, context);
		}
	}

	efa_proto_msg_construct(&msg, &iov, &desc, 1, dest_addr, context, data);

	ret = efa_proto_msg_generic_send(efa_proto_ep, &msg, 0, ofi_op_msg,
				    efa_proto_tx_flags(efa_proto_ep) | FI_REMOTE_CQ_DATA, 0);
	return ret;
}

static
ssize_t efa_proto_msg_inject(struct fid_ep *ep, const void *buf, size_t len,
		       fi_addr_t dest_addr)
{
	struct efa_proto_ep *efa_proto_ep;
	struct fi_msg msg = {0};
	struct iovec iov;
	fi_addr_t shm_addr;
	int ret;

	efa_proto_ep = container_of(ep, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
	assert(len <= efa_proto_ep->base_ep.inject_msg_size);

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, dest_addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			return fi_inject(efa_proto_ep->shm_ep, buf, len, shm_addr);
		}
	}

	iov.iov_base = (void *)buf;
	iov.iov_len = len;

	efa_proto_msg_construct(&msg, &iov, NULL, 1, dest_addr, NULL, 0);
	
	ret = efa_proto_msg_generic_send(efa_proto_ep, &msg, 0, ofi_op_msg,
				    efa_proto_tx_flags(efa_proto_ep) | FI_INJECT,
				    EFA_PROTO_TXE_NO_COMPLETION);
	return ret;
}

static
ssize_t efa_proto_msg_injectdata(struct fid_ep *ep, const void *buf,
			   size_t len, uint64_t data,
			   fi_addr_t dest_addr)
{
	struct efa_proto_ep *efa_proto_ep;
	struct fi_msg msg;
	struct iovec iov;
	fi_addr_t shm_addr;
	int ret;

	efa_proto_ep = container_of(ep, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
	assert(len <= efa_proto_ep->base_ep.inject_msg_size);

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, dest_addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			return fi_injectdata(efa_proto_ep->shm_ep, buf, len, data, shm_addr);
		}
	}

	iov.iov_base = (void *)buf;
	iov.iov_len = len;

	efa_proto_msg_construct(&msg, &iov, NULL, 1, dest_addr, NULL, data);
	
	ret = efa_proto_msg_generic_send(efa_proto_ep, &msg, 0, ofi_op_msg,
				    efa_proto_tx_flags(efa_proto_ep) |
				    FI_REMOTE_CQ_DATA | FI_INJECT,
				    EFA_PROTO_TXE_NO_COMPLETION);
	return ret;
}

/**
 *   Tagged send op functions
 */
static
ssize_t efa_proto_msg_tsendmsg(struct fid_ep *ep_fid, const struct fi_msg_tagged *tmsg,
			 uint64_t flags)
{
	struct fi_msg msg = {0};
	struct efa_proto_ep *efa_proto_ep;
	void *shm_desc[EFA_PROTO_IOV_LIMIT] = {NULL};
	struct fi_msg_tagged *shm_tmsg;
	void **efa_desc = NULL;
	fi_addr_t efa_addr;
	fi_addr_t shm_addr;
	int ret;

	efa_proto_ep = container_of(ep_fid, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);

	ret = efa_proto_attempt_to_sync_memops_iov(efa_proto_ep, (struct iovec *)tmsg->msg_iov, tmsg->desc, tmsg->iov_count);
	if (ret)
		return ret;

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, tmsg->addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			shm_tmsg = (struct fi_msg_tagged *) tmsg;
			if (tmsg->desc) {
				efa_desc = tmsg->desc;
				efa_proto_get_desc_for_shm(tmsg->iov_count,
							 tmsg->desc, shm_desc);
				shm_tmsg->desc = shm_desc;
			}
			efa_addr = tmsg->addr;
			shm_tmsg->addr = shm_addr;
			ret = fi_tsendmsg(efa_proto_ep->shm_ep, shm_tmsg, flags);
			/* Recover the application msg */
			if (efa_desc)
				shm_tmsg->desc = efa_desc;
			shm_tmsg->addr = efa_addr;
			return ret;
		}
	}

	efa_proto_msg_construct(&msg, tmsg->msg_iov, tmsg->desc, tmsg->iov_count, tmsg->addr, tmsg->context, tmsg->data);
	
	ret = efa_proto_msg_generic_send(efa_proto_ep, &msg, tmsg->tag, ofi_op_tagged, flags, 0);
	return ret;
}

static
ssize_t efa_proto_msg_tsendv(struct fid_ep *ep_fid, const struct iovec *iov,
		       void **desc, size_t count, fi_addr_t dest_addr,
		       uint64_t tag, void *context)
{
	struct efa_proto_ep *efa_proto_ep;
	struct fi_msg msg = {0};
	void *shm_desc[EFA_PROTO_IOV_LIMIT] = {NULL};
	fi_addr_t shm_addr;
	int ret;

	efa_proto_ep = container_of(ep_fid, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);

	ret = efa_proto_attempt_to_sync_memops_iov(efa_proto_ep, (struct iovec *)iov, desc, count);
	if (ret)
		return ret;

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, dest_addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			if (desc)
				efa_proto_get_desc_for_shm(count, desc, shm_desc);
			return fi_tsendv(efa_proto_ep->shm_ep, iov, desc? shm_desc : NULL, count, shm_addr, tag, context);
		}
	}

	efa_proto_msg_construct(&msg, iov, desc, count, dest_addr, context, 0);
	
	ret = efa_proto_msg_generic_send(efa_proto_ep, &msg, tag, ofi_op_tagged, efa_proto_tx_flags(efa_proto_ep), 0);
	return ret;
}

static
ssize_t efa_proto_msg_tsend(struct fid_ep *ep_fid, const void *buf, size_t len,
		      void *desc, fi_addr_t dest_addr, uint64_t tag,
		      void *context)
{
	struct iovec msg_iov;
	struct fi_msg msg = {0};
	struct efa_proto_ep *efa_proto_ep;
	void *shm_desc[EFA_PROTO_IOV_LIMIT] = {NULL};
	fi_addr_t shm_addr;
	int ret;

	efa_proto_ep = container_of(ep_fid, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
	assert(len <= efa_proto_ep->base_ep.max_msg_size);

	msg_iov.iov_base = (void *)buf;
	msg_iov.iov_len = len;
	ret = efa_proto_attempt_to_sync_memops_iov(efa_proto_ep, &msg_iov, &desc, 1);
	if (ret)
		return ret;

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, dest_addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			if (desc)
				efa_proto_get_desc_for_shm(1, &desc, shm_desc);
			return fi_tsend(efa_proto_ep->shm_ep, buf, len, desc? shm_desc[0] : NULL, shm_addr, tag, context);
		}
	}

	efa_proto_msg_construct(&msg, &msg_iov, &desc, 1, dest_addr, context, 0);
	
	ret = efa_proto_msg_generic_send(efa_proto_ep, &msg, tag, ofi_op_tagged, efa_proto_tx_flags(efa_proto_ep), 0);
	return ret;
}

static
ssize_t efa_proto_msg_tsenddata(struct fid_ep *ep_fid, const void *buf, size_t len,
			  void *desc, uint64_t data, fi_addr_t dest_addr,
			  uint64_t tag, void *context)
{
	struct fi_msg msg = {0};
	struct iovec iov;
	struct efa_proto_ep *efa_proto_ep;
	void *shm_desc[EFA_PROTO_IOV_LIMIT] = {NULL};
	fi_addr_t shm_addr;
	int ret;

	efa_proto_ep = container_of(ep_fid, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
	assert(len <= efa_proto_ep->base_ep.max_msg_size);

	iov.iov_base = (void *)buf;
	iov.iov_len = len;
	ret = efa_proto_attempt_to_sync_memops_iov(efa_proto_ep, &iov, &desc, 1);
	if (ret)
		return ret;

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, dest_addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			if (desc)
				efa_proto_get_desc_for_shm(1, &desc, shm_desc);
			return fi_tsenddata(efa_proto_ep->shm_ep, buf, len, desc? shm_desc[0] : NULL, data, shm_addr, tag, context);
		}
	}

	efa_proto_msg_construct(&msg, &iov, &desc, 1, dest_addr, context, data);
	
	ret = efa_proto_msg_generic_send(efa_proto_ep, &msg, tag, ofi_op_tagged,
				    efa_proto_tx_flags(efa_proto_ep) | FI_REMOTE_CQ_DATA, 0);
	return ret;
}

static
ssize_t efa_proto_msg_tinject(struct fid_ep *ep_fid, const void *buf, size_t len,
			fi_addr_t dest_addr, uint64_t tag)
{
	struct efa_proto_ep *efa_proto_ep;
	struct fi_msg msg = {0};
	struct iovec iov;
	fi_addr_t shm_addr;
	int ret;

	efa_proto_ep = container_of(ep_fid, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
	assert(len <= efa_proto_ep->inject_tagged_size);

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, dest_addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			return fi_tinject(efa_proto_ep->shm_ep, buf, len, shm_addr, tag);
		}
	}

	iov.iov_base = (void *)buf;
	iov.iov_len = len;

	efa_proto_msg_construct(&msg, &iov, NULL, 1, dest_addr, NULL, 0);
	
	ret = efa_proto_msg_generic_send(efa_proto_ep, &msg, tag, ofi_op_tagged,
				    efa_proto_tx_flags(efa_proto_ep) | FI_INJECT,
				    EFA_PROTO_TXE_NO_COMPLETION);
	return ret;
}

static
ssize_t efa_proto_msg_tinjectdata(struct fid_ep *ep_fid, const void *buf, size_t len,
			    uint64_t data, fi_addr_t dest_addr, uint64_t tag)
{
	struct efa_proto_ep *efa_proto_ep;
	struct fi_msg msg = {0};
	struct iovec iov;
	fi_addr_t shm_addr;
	int ret;

	efa_proto_ep = container_of(ep_fid, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
	assert(len <= efa_proto_ep->inject_tagged_size);

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, dest_addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			return fi_tinjectdata(efa_proto_ep->shm_ep, buf, len, data, shm_addr, tag);
		}
	}

	iov.iov_base = (void *)buf;
	iov.iov_len = len;

	efa_proto_msg_construct(&msg, &iov, NULL, 1, dest_addr, NULL, data);
	
	ret = efa_proto_msg_generic_send(efa_proto_ep, &msg, tag, ofi_op_tagged,
				    efa_proto_tx_flags(efa_proto_ep) |
				    FI_REMOTE_CQ_DATA | FI_INJECT,
				    EFA_PROTO_TXE_NO_COMPLETION);
	return ret;
}

/**
 *  Receive functions
 */

/**
 * @brief allocate a RX entry for an unexpected RTM
 *
 * unexpected RTM is an RTM that was received before
 * the application (user) has called corresponding `fi_recv`
 * @param[in,out]	ep		endpoint
 * @param[in,out]	pkt_entry_ptr	pointer to the RTM pacekt
 * @param[in]		op		libfabric op type, can be either
 * 					ofi_op_msg or ofi_op_tagged
 * @returns
 * pointer to the allocated RX entry
 * IF endpoint's operation entry (ope) pool has been exhausted,
 * return NULL
 */
struct efa_proto_ope *efa_proto_msg_alloc_unexp_rxe_for_rtm(struct efa_proto_ep *ep,
							struct efa_proto_pke **pkt_entry_ptr,
							uint32_t op)
{
	struct efa_proto_ope *rxe;
	struct efa_proto_pke *unexp_pkt_entry;

	assert(op == ofi_op_msg || ofi_op_tagged);

	unexp_pkt_entry = efa_proto_pke_get_unexp(pkt_entry_ptr);
	if (OFI_UNLIKELY(!unexp_pkt_entry)) {
		EFA_WARN(FI_LOG_CQ, "packet entries exhausted.\n");
		return NULL;
	}

	rxe = efa_proto_ep_alloc_rxe(ep, unexp_pkt_entry->peer, op,
				   unexp_pkt_entry->proto);
	if (OFI_UNLIKELY(!rxe))
		return NULL;

	rxe->internal_flags = 0;
	rxe->state = EFA_PROTO_RXE_UNEXP;
	efa_proto_rxe_msg(rxe)->unexp_pkt = unexp_pkt_entry;
	efa_proto_pke_rtm_update_rxe(unexp_pkt_entry, rxe);
	return rxe;
}

/**
 * @brief allocate a RX entry for an RTM matched with a peer_rxe
 *
 * param[in,out]	ep		endpoint
 * param[in]		pkt_entry	RTM that has been matched with a peer rx entry
 * param[in]		peer_rxe	peer RX entry that match the RTM
 * param[in]		op		libfabric op type. Possible values are: ofi_op_msg, ofi_op_tagged
 *
 * @returns
 * pointer to the RX entry.
 * If endpoint's operation entry pool has been exhausted, return NULL
 */
struct efa_proto_ope *efa_proto_msg_alloc_matched_rxe_for_rtm(struct efa_proto_ep *ep,
							  struct efa_proto_pke *pkt_entry,
							  struct fi_peer_rx_entry *peer_rxe,
							  uint32_t op)
{
	struct efa_proto_ope *rxe;

	rxe = efa_proto_ep_alloc_rxe(ep, pkt_entry->peer, op, pkt_entry->proto);
	if (OFI_UNLIKELY(!rxe))
		return NULL;

	rxe->state = EFA_PROTO_RXE_MATCHED;

	efa_proto_srx_update_rxe(peer_rxe, rxe);
	efa_proto_pke_rtm_update_rxe(pkt_entry, rxe);
	return rxe;
}

/**
 * @brief allocate a RX entry for a non-tagged RTM
 *
 * Depend on the timing of the RTM (expected or unexpected),
 * this function will call either #efa_proto_msg_alloc_matched_rxe_for_rtm()
 * or #efa_proto_msg_unexp_rxe_for_rtm().
 *
 * @param[in]		ep		endpoint
 * @param[in]		pkt_entry	RTM packet entry
 *
 * @returns
 * Pointer to the allocated RX entry.
 * If endpoint's rx operation entry pool (rxe_pool) has been exhausted,
 * return NULL
 */
struct efa_proto_ope *
efa_proto_msg_alloc_rxe_for_msgrtm(struct efa_proto_ep *ep,
				 struct efa_proto_pke **pkt_entry_ptr)
{
	struct fid_peer_srx *peer_srx;
	struct fi_peer_match_attr attr;
	struct fi_peer_rx_entry *peer_rxe;
	struct efa_proto_peer *peer;
	struct efa_proto_ope *rxe;
	int ret;
	int pkt_type;
#if HAVE_LTTNG
	struct efa_proto_pke *orig_pke_ptr;
#endif

	peer_srx = util_get_peer_srx(ep->peer_srx_ep);

	peer = (*pkt_entry_ptr)->peer;
	attr.addr = efa_proto_peer_av_index(peer);
	attr.msg_size = efa_proto_pke_get_rtm_msg_length(*pkt_entry_ptr);
	attr.tag = 0;
	ret = peer_srx->owner_ops->get_msg(peer_srx, &attr, &peer_rxe);

	if (ret == FI_SUCCESS) { /* A matched rxe is found */
		rxe = efa_proto_msg_alloc_matched_rxe_for_rtm(ep, *pkt_entry_ptr, peer_rxe, ofi_op_msg);
		if (OFI_UNLIKELY(!rxe)) {
			/* This entry is ours to release: get_msg() handed it over
			 * and nothing else tracks it. It is marked matched, so
			 * free_entry() just returns it to the srx pool. */
			peer_srx->owner_ops->free_entry(peer_rxe);
			efa_base_ep_write_eq_error(&ep->base_ep, FI_ENOBUFS, FI_EFA_ERR_RXE_POOL_EXHAUSTED);
			return NULL;
		}
		efa_proto_tracepoint(
			msg_match_expected_nontagged, (uint64_t) *pkt_entry_ptr,
			(*pkt_entry_ptr)->pkt_size, rxe->msg_id,
			(size_t) rxe->cq_entry.op_context, rxe->total_len);
	} else if (ret == -FI_ENOENT) { /* No matched rxe is found */

#if HAVE_LTTNG
		orig_pke_ptr = *pkt_entry_ptr;
#endif

		/*
		 * efa_proto_msg_alloc_unexp_rxe_for_rtm() might release pkt_entry,
		 * thus we have to use pkt_entry_ptr here
		 */
		rxe = efa_proto_msg_alloc_unexp_rxe_for_rtm(ep, pkt_entry_ptr, ofi_op_msg);
		if (OFI_UNLIKELY(!rxe)) {
			/* This entry is ours to release: get_msg() handed it
			 * over and we never queued it. */
			peer_srx->owner_ops->free_entry(peer_rxe);
			efa_base_ep_write_eq_error(&ep->base_ep, FI_ENOBUFS, FI_EFA_ERR_RXE_POOL_EXHAUSTED);
			return NULL;
		}
		efa_proto_pke_set_ope(*pkt_entry_ptr, rxe);
		peer_rxe->peer_context = (*pkt_entry_ptr);
		efa_proto_rxe_msg(rxe)->peer_rxe = peer_rxe;

#if HAVE_LTTNG
		efa_proto_tracepoint(msg_recv_unexpected_nontagged, (uint64_t) orig_pke_ptr,
				   (*pkt_entry_ptr)->pkt_size, rxe->msg_id,
				   (size_t) rxe->cq_entry.op_context,
				   rxe->total_len, rxe->cq_entry.tag,
				   efa_proto_peer_av_index(rxe->peer));
#endif

	} else { /* Unexpected errors */
		EFA_WARN(FI_LOG_EP_CTRL,
			"get_msg failed, error: %d\n",
			ret);
		return NULL;
	}

	pkt_type = efa_proto_pke_get_base_hdr(*pkt_entry_ptr)->type;
	if (efa_proto_pkt_type_is_mulreq(pkt_type))
		efa_proto_rxe_map_insert(&peer->rxe_map, efa_proto_pke_get_rtm_msg_id(*pkt_entry_ptr), rxe);

	return rxe;
}

/**
 * @brief allocate a RX entry for a tagged RTM
 *
 * Depend on the timing of the RTM (expected or unexpected),
 * this function will call either #efa_proto_msg_alloc_matched_rxe_for_rtm()
 * or #efa_proto_msg_unexp_rxe_for_rtm().
 *
 * @param[in]		ep		endpoint
 * @param[in]		pkt_entry	RTM packet entry
 *
 * @returns
 * Pointer to the allocated RX entry.
 * If endpoint's rx operation entry pool (rxe_pool) has been exhausted,
 * return NULL
 */
struct efa_proto_ope *
efa_proto_msg_alloc_rxe_for_tagrtm(struct efa_proto_ep *ep,
				 struct efa_proto_pke **pkt_entry_ptr)
{
	struct fid_peer_srx *peer_srx;
	struct fi_peer_match_attr attr;
	struct fi_peer_rx_entry *peer_rxe;
	struct efa_proto_peer *peer;
	struct efa_proto_ope *rxe;
	int ret;
	int pkt_type;
#if HAVE_LTTNG
	struct efa_proto_pke *orig_pke_ptr;
#endif

	peer = (*pkt_entry_ptr)->peer;

	peer_srx = util_get_peer_srx(ep->peer_srx_ep);
	attr.addr = efa_proto_peer_av_index(peer);
	attr.msg_size = efa_proto_pke_get_rtm_msg_length(*pkt_entry_ptr);
	attr.tag = efa_proto_pke_get_rtm_tag(*pkt_entry_ptr);

	ret = peer_srx->owner_ops->get_tag(peer_srx, &attr, &peer_rxe);

	if (ret == FI_SUCCESS) { /* A matched rxe is found */
		rxe = efa_proto_msg_alloc_matched_rxe_for_rtm(ep, *pkt_entry_ptr, peer_rxe, ofi_op_tagged);
		if (OFI_UNLIKELY(!rxe)) {
			/* This entry is ours to release: get_tag() handed it over
			 * and nothing else tracks it. It is marked matched, so
			 * free_entry() just returns it to the srx pool. */
			peer_srx->owner_ops->free_entry(peer_rxe);
			efa_base_ep_write_eq_error(&ep->base_ep, FI_ENOBUFS, FI_EFA_ERR_RXE_POOL_EXHAUSTED);
			return NULL;
		}
		efa_proto_tracepoint(
			msg_match_expected_tagged, (uint64_t) *pkt_entry_ptr,
			(*pkt_entry_ptr)->pkt_size, rxe->msg_id,
			(size_t) rxe->cq_entry.op_context, rxe->total_len);
	} else if (ret == -FI_ENOENT) { /* No matched rxe is found */

#if HAVE_LTTNG
		orig_pke_ptr = *pkt_entry_ptr;
#endif
		/*
		 * efa_proto_msg_alloc_unexp_rxe_for_rtm() might release pkt_entry,
		 * thus we have to use pkt_entry_ptr here
		 */
		rxe = efa_proto_msg_alloc_unexp_rxe_for_rtm(ep, pkt_entry_ptr, ofi_op_tagged);
		if (OFI_UNLIKELY(!rxe)) {
			/* This entry is ours to release: get_tag() handed it
			 * over and we never queued it. */
			peer_srx->owner_ops->free_entry(peer_rxe);
			efa_base_ep_write_eq_error(&ep->base_ep, FI_ENOBUFS, FI_EFA_ERR_RXE_POOL_EXHAUSTED);
			return NULL;
		}
		efa_proto_pke_set_ope(*pkt_entry_ptr, rxe);

		if (efa_proto_pke_get_base_hdr(*pkt_entry_ptr)->flags &
		    EFA_PROTO_REQ_OPT_CQ_DATA_HDR) {
			peer_rxe->flags |= FI_REMOTE_CQ_DATA;
			peer_rxe->cq_data = efa_proto_pke_get_req_cq_data(*pkt_entry_ptr);
		}

		peer_rxe->peer_context = *pkt_entry_ptr;
		efa_proto_rxe_msg(rxe)->peer_rxe = peer_rxe;

#if HAVE_LTTNG
		efa_proto_tracepoint(msg_recv_unexpected_tagged, (uint64_t) orig_pke_ptr,
				   (*pkt_entry_ptr)->pkt_size, rxe->msg_id,
				   (size_t) rxe->cq_entry.op_context,
				   rxe->total_len, rxe->cq_entry.tag,
				   efa_proto_peer_av_index(rxe->peer));
#endif

	} else { /* Unexpected errors */
		EFA_WARN(FI_LOG_EP_CTRL,
			"get_tag failed, error: %d\n",
			ret);
		return NULL;
	}

	pkt_type = efa_proto_pke_get_base_hdr(*pkt_entry_ptr)->type;
	if (efa_proto_pkt_type_is_mulreq(pkt_type))
		efa_proto_rxe_map_insert(&peer->rxe_map, efa_proto_pke_get_rtm_msg_id(*pkt_entry_ptr), rxe);

	return rxe;
}

/*
 *     create a rxe and verify in unexpected message list
 *     else add to posted recv list
 */
static inline
ssize_t efa_proto_msg_generic_recv(struct efa_proto_ep *ep, const struct fi_msg *msg,
			     uint64_t tag, uint64_t ignore, uint32_t op,
			     uint64_t flags)
{
	ssize_t ret = 0;

	assert(msg->iov_count <= ep->base_ep.info->rx_attr->iov_limit);

	efa_perfset_start(ep, perf_efa_recv);

	EFA_DBG(FI_LOG_EP_DATA,
		"peer: %lu iov_len: %lu tag: %lx ignore: %lx op: %x flags: "
		"%lx\n",
		msg->addr, ofi_total_iov_len(msg->msg_iov, msg->iov_count), tag,
		ignore, op, flags);

	efa_proto_tracepoint(recv_begin_msg_context, (size_t) msg->context, (size_t) msg->addr);

	ret = efa_proto_attempt_to_sync_memops_iov(ep, (struct iovec *)msg->msg_iov, msg->desc, msg->iov_count);
	if (ret)
		return ret;

	if (op == ofi_op_tagged) {
		ret = util_srx_generic_trecv(ep->peer_srx_ep, msg->msg_iov, msg->desc,
					     msg->iov_count, msg->addr, msg->context,
					     tag, ignore, flags);
	} else {
		ret = util_srx_generic_recv(ep->peer_srx_ep, msg->msg_iov, msg->desc,
				            msg->iov_count, msg->addr, msg->context, flags);
	}

	efa_perfset_end(ep, perf_efa_recv);
	return ret;
}

/**
 *   Non-tagged receive ops
 */
static
ssize_t efa_proto_msg_recvmsg(struct fid_ep *ep_fid, const struct fi_msg *msg,
			uint64_t flags)
{
	struct efa_proto_ep *ep;

	ep = container_of(ep_fid, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);

	/*
	 * For efa_proto_msg_recvmsg (trecvmsg), it should pass application
	 * flags |= util_ep.rx_msg_flags, which will have NO FI_COMPLETION
	 * when application binds rx cq with FI_SELECTIVE_COMPLETION,
	 * and does not have FI_COMPLETION in the flags of fi_recvmsg.
	 */
	return efa_proto_msg_generic_recv(ep, msg, 0, 0, ofi_op_msg, flags | ep->base_ep.util_ep.rx_msg_flags);
}

static
ssize_t efa_proto_msg_recv(struct fid_ep *ep_fid, void *buf, size_t len,
		     void *desc, fi_addr_t src_addr, void *context)
{
	struct fi_msg msg;
	struct iovec iov;
	struct efa_proto_ep *ep;

	ep = container_of(ep_fid, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);

	iov.iov_base = buf;
	iov.iov_len = len;

	efa_proto_msg_construct(&msg, &iov, &desc, 1, src_addr, context, 0);
	return efa_proto_msg_generic_recv(ep, &msg, 0, 0, ofi_op_msg, efa_proto_rx_flags(ep));
}

static
ssize_t efa_proto_msg_recvv(struct fid_ep *ep_fid, const struct iovec *iov,
		      void **desc, size_t count, fi_addr_t src_addr,
		      void *context)
{
	struct fi_msg msg;
	struct efa_proto_ep *ep;

	ep = container_of(ep_fid, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);

	efa_proto_msg_construct(&msg, iov, desc, count, src_addr, context, 0);
	return efa_proto_msg_generic_recv(ep, &msg, 0, 0, ofi_op_msg, efa_proto_rx_flags(ep));
}

/**
 *   Tagged receive ops functions
 */
static
ssize_t efa_proto_msg_trecv(struct fid_ep *ep_fid, void *buf, size_t len, void *desc,
		      fi_addr_t src_addr, uint64_t tag, uint64_t ignore,
		      void *context)
{
	struct fi_msg msg;
	struct iovec iov;
	struct efa_proto_ep *ep;

	ep = container_of(ep_fid, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);

	iov.iov_base = (void *)buf;
	iov.iov_len = len;

	efa_proto_msg_construct(&msg, &iov, &desc, 1, src_addr, context, 0);
	return efa_proto_msg_generic_recv(ep, &msg, tag, ignore, ofi_op_tagged, efa_proto_rx_flags(ep));
}

static
ssize_t efa_proto_msg_trecvv(struct fid_ep *ep_fid, const struct iovec *iov,
		       void **desc, size_t count, fi_addr_t src_addr,
		       uint64_t tag, uint64_t ignore, void *context)
{
	struct fi_msg msg;
	struct efa_proto_ep *ep;

	ep = container_of(ep_fid, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);

	efa_proto_msg_construct(&msg, iov, desc, count, src_addr, context, 0);
	return efa_proto_msg_generic_recv(ep, &msg, tag, ignore, ofi_op_tagged, efa_proto_rx_flags(ep));
}

static
ssize_t efa_proto_msg_trecvmsg(struct fid_ep *ep_fid, const struct fi_msg_tagged *tmsg,
			 uint64_t flags)
{
	struct fi_msg msg;
	struct efa_proto_ep *ep;

	ep = container_of(ep_fid, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);

	/*
	 * For efa_proto_msg_recvmsg (trecvmsg), it should pass application
	 * flags |= util_ep.rx_msg_flags, which will have NO FI_COMPLETION
	 * when application binds rx cq with FI_SELECTIVE_COMPLETION,
	 * and does not have FI_COMPLETION in the flags of fi_recvmsg.
	 */

	efa_proto_msg_construct(&msg, tmsg->msg_iov, tmsg->desc, tmsg->iov_count, tmsg->addr, tmsg->context, tmsg->data);
	return efa_proto_msg_generic_recv(ep, &msg, tmsg->tag, tmsg->ignore,
				   ofi_op_tagged, flags | ep->base_ep.util_ep.rx_msg_flags);
}

/**
 * Ops structures used by #efa_proto_ep_open()
 */
struct fi_ops_msg efa_proto_msg_ops = {
	.size = sizeof(struct fi_ops_msg),
	.send = efa_proto_msg_send,
	.sendv = efa_proto_msg_sendv,
	.sendmsg = efa_proto_msg_sendmsg,
	.senddata = efa_proto_msg_senddata,
	.inject = efa_proto_msg_inject,
	.injectdata = efa_proto_msg_injectdata,
	.recv = efa_proto_msg_recv,
	.recvv = efa_proto_msg_recvv,
	.recvmsg = efa_proto_msg_recvmsg,
};

struct fi_ops_tagged efa_proto_msg_tagged_ops = {
	.size = sizeof(struct fi_ops_tagged),
	.send = efa_proto_msg_tsend,
	.sendv = efa_proto_msg_tsendv,
	.sendmsg = efa_proto_msg_tsendmsg,
	.senddata = efa_proto_msg_tsenddata,
	.inject = efa_proto_msg_tinject,
	.injectdata = efa_proto_msg_tinjectdata,
	.recv = efa_proto_msg_trecv,
	.recvv = efa_proto_msg_trecvv,
	.recvmsg = efa_proto_msg_trecvmsg,
};
