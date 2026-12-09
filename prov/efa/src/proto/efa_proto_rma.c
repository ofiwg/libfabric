/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include <stdlib.h>
#include <string.h>
#include <ofi_mem.h>
#include <ofi_iov.h>
#include "efa.h"

#include "efa_proto_fabric.h"
#include "efa_proto_msg.h"
#include "efa_proto_rma.h"
#include "efa_proto_proto.h"
#include "efa_proto_pke_cmd.h"
#include "efa_cntr.h"
#include "efa_proto_tracepoint.h"
#include "protocols/efa_proto_proto_rma_pending.h"
#include "protocols/efa_proto_proto_device_read.h"
#include "protocols/efa_proto_proto_device_write.h"

int efa_proto_rma_verified_copy_iov(struct efa_proto_ep *ep, struct efa_rma_iov *rma,
			      size_t count, uint32_t flags,
			      struct iovec *iov, void **desc)
{
	void *context;
	struct efa_mr *efa_mr;
	int i, ret;

	ofi_genlock_lock(&efa_proto_ep_domain(ep)->util_domain.lock);
	for (i = 0; i < count; i++) {
		context = NULL;
		ret = ofi_mr_map_verify(&efa_proto_ep_domain(ep)->util_domain.mr_map,
					(uintptr_t *)(&rma[i].addr),
					rma[i].len, rma[i].key, flags,
					&context);

		if (ret) {
			ofi_genlock_unlock(&efa_proto_ep_domain(ep)->util_domain.lock);
			EFA_WARN(FI_LOG_EP_CTRL,
				"MR verification failed (%s), addr: %lx key: %ld\n",
				fi_strerror(-ret), rma[i].addr, rma[i].key);
			return ret;
		}

		efa_mr = context;
		desc[i] = fi_mr_desc(&efa_mr->mr_fid);

		iov[i].iov_base = (void *)rma[i].addr;
		iov[i].iov_len = rma[i].len;
	}

	ofi_genlock_unlock(&efa_proto_ep_domain(ep)->util_domain.lock);
	return 0;
}

/**
 * @brief The fi_msg of an RMA's local buffers
 */
static inline void efa_proto_rma_msg(const struct fi_msg_rma *msg_rma,
				     struct fi_msg *msg)
{
	msg->addr = msg_rma->addr;
	msg->msg_iov = msg_rma->msg_iov;
	msg->context = msg_rma->context;
	msg->iov_count = msg_rma->iov_count;
	msg->data = msg_rma->data;
	msg->desc = msg_rma->desc;
}

/**
 * @brief Fill the txe of an RMA that waits for the handshake, or that the
 * device does
 */
void efa_proto_rma_fill_txe(struct efa_proto_ope *txe,
			    struct efa_proto_ep *ep,
			    struct efa_proto_peer *peer,
			    const struct fi_msg *msg, uint32_t op,
			    uint64_t fi_flags,
			    uint32_t internal_flags)
{
	efa_proto_txe_construct_common(txe, ep, peer, msg, op, fi_flags,
				     internal_flags);
}

/**
 * @brief Fill in the txe fields that choosing an RMA's protocol reads
 *
 * The txe is not constructed yet. efa_proto_rma_txe_fill() constructs it
 * once the protocol is chosen.
 */
static void efa_proto_rma_txe_init(struct efa_proto_ep *ep,
				 struct efa_proto_peer *peer,
				 const struct fi_msg *msg,
				 const struct fi_msg_rma *msg_rma,
				 uint32_t op, uint64_t fi_flags,
				 struct efa_proto_ope *txe)
{
	struct efa_proto_ope_rma *rma;

	assert(msg_rma->rma_iov_count > 0);
	assert(msg_rma->rma_iov);

	efa_proto_proto_txe_init_buffers(ep, msg, txe);
	txe->type = EFA_PROTO_TXE;
	txe->peer = peer;
	txe->op = op;
	txe->fi_flags = efa_proto_msg_get_tx_flags(ep, fi_flags);
	txe->proto = &efa_proto_protocol_rma_pending;
	txe->req_pkt_type = 0;
	/* the protocol chosen later finds the remote iovs at the same offset */
	rma = &efa_proto_rma_pending_txe(txe)->rma;
	rma->rma_iov_count = msg_rma->rma_iov_count;
	memcpy(rma->rma_iov, msg_rma->rma_iov,
	       sizeof(struct fi_rma_iov) * msg_rma->rma_iov_count);
}

/**
 * @brief Construct the txe of an RMA whose protocol is chosen, or that waits
 * for the peer's handshake to choose it
 */
static void efa_proto_rma_txe_fill(struct efa_proto_ope *txe,
				 struct efa_proto_ep *ep,
				 struct efa_proto_peer *peer,
				 const struct fi_msg *msg,
				 uint32_t op, uint64_t fi_flags,
				 uint32_t internal_flags)
{
	txe->proto->fill_txe(txe, ep, peer, msg, op, fi_flags, internal_flags);
}

struct efa_proto_ope *
efa_proto_rma_alloc_txe(struct efa_proto_ep *efa_proto_ep,
		      struct efa_proto_peer *peer,
		      const struct fi_msg_rma *msg_rma,
		      uint32_t op,
		      uint64_t fi_flags,
		      uint32_t internal_flags)
{
	EFA_PROTO_DEVICE_READ_TXE *device_read;
	struct efa_proto_ope *txe;
	struct fi_msg msg;

	txe = ofi_buf_alloc(efa_proto_ep->base_ep.txe_pool);
	if (OFI_UNLIKELY(!txe)) {
		EFA_DBG(FI_LOG_EP_CTRL, "TX entries exhausted.\n");
		return NULL;
	}

	efa_proto_rma_msg(msg_rma, &msg);
	efa_proto_txe_construct(txe, efa_proto_ep, peer, &msg, op,
			      &efa_proto_protocol_device_read, fi_flags,
			      internal_flags);

	assert(msg_rma->rma_iov_count > 0);
	assert(msg_rma->rma_iov);
	device_read = efa_proto_txe_reader(txe);
	device_read->rma.rma_iov_count = msg_rma->rma_iov_count;
	memcpy(device_read->rma.rma_iov, msg_rma->rma_iov,
	       sizeof(struct fi_rma_iov) * msg_rma->rma_iov_count);
	device_read->local_read_pkt_entry = NULL;

	return txe;
}

/* rma_read functions */
/**
 * @brief Post an emulated read using a selected read protocol.
 *
 * Builds the selected protocol's RTR packet, sends it, and runs the protocol's
 * post-send bookkeeping. The read is not complete when the RTR send completes;
 * it completes when the response data is received, so the txe stays live. On
 * failure the packet entries are released here and the caller reports the
 * error.
 */
static ssize_t efa_proto_rma_post_read_proto(struct efa_proto_ep *ep,
					   struct efa_proto_ope *txe,
					   struct efa_proto_protocol *proto)
{
	uint64_t pke_send_flags = 0;
	ssize_t err;
	int i;

	if (efa_proto_ep_get_available_tx_pkts(ep) == 0)
		return -FI_EAGAIN;

	err = proto->construct_tx_pkes(ep, txe, &pke_send_flags);
	if (err)
		return err;

	assert(efa_proto_pkt_type_is_req(txe->req_pkt_type));

#if ENABLE_DEBUG
	dlist_insert_tail(&txe->pending_recv_entry, &ep->ope_recv_list);
	ep->pending_recv_counter++;
#endif

	err = efa_proto_pke_sendv(ep->send_pkt_entry_vec,
				ep->send_pkt_entry_vec_size, pke_send_flags);
	if (err) {
		if (err != -FI_EAGAIN)
			EFA_WARN(FI_LOG_EP_DATA,
				 "%s protocol: posting %zu pkts of pkt type %u failed, op %u, ope id %u, total_len %" PRIu64 ": %s\n",
				 proto->name, ep->send_pkt_entry_vec_size,
				 txe->req_pkt_type, txe->op,
				 efa_proto_ope_get_ope_id(txe), txe->total_len,
				 fi_strerror(-err));
#if ENABLE_DEBUG
		dlist_remove(&txe->pending_recv_entry);
		ep->pending_recv_counter--;
#endif
		for (i = 0; i < ep->send_pkt_entry_vec_size; ++i)
			efa_proto_pke_release_tx(ep->send_pkt_entry_vec[i]);
		return err;
	}

	txe->peer->flags |= EFA_PROTO_PEER_REQ_SENT;
	proto->handle_tx_pkes_posted(ep, txe);
	return FI_SUCCESS;
}

/*
 * A handshake is required to choose the correct protocol (whether to use device
 * read/write). For local read/write (to self ep), such handshake is not needed
 * because we only need to check the local ep's capabilities.
 */
static bool efa_proto_rma_needs_handshake(struct efa_proto_ep *ep,
					struct efa_proto_peer *peer)
{
	return !ep->homogeneous_peers && !peer->is_self &&
	       !(peer->flags & EFA_PROTO_PEER_HANDSHAKE_RECEIVED);
}

/**
 * @brief Choose an RMA read's protocol and set txe->proto to it. Call only
 * when efa_proto_rma_needs_handshake() is false.
 */
ssize_t efa_proto_rma_choose_read_protocol(struct efa_proto_ep *ep,
					 struct efa_proto_ope *txe)
{
	struct efa_proto_protocol *proto;
	int use_p2p;
	ssize_t err;

	/* Check p2p support. Cannot use device read when p2p is not available. */
	err = efa_proto_ep_use_p2p_for_mr(ep, txe->desc[0]);
	if (err < 0)
		return err;

	use_p2p = err;

	if (efa_proto_rma_should_read_using_rdma(ep, txe->peer, use_p2p)) {
		/* RDMA read interoperability check also checks domain.use_device_rdma,
		 * so we do not check it here
		 */
		txe->proto = &efa_proto_protocol_device_read;
		/* only a local read has a source packet */
		efa_proto_txe_reader(txe)->local_read_pkt_entry = NULL;
		return 0;
	} else if (efa_mr_is_neuron(txe->desc[0])) {
		EFA_WARN(FI_LOG_EP_CTRL, "rdma read is required to post read for AWS trainium memory\n");
		return -FI_EOPNOTSUPP;
	}

	/* SynapseAI only supports device read; it must never reach
	 * emulated protocol selection. If it did, protocol selection
	 * would fail to find a usable protocol. */
	assert((txe->desc[0] ? ((struct efa_mr *) txe->desc[0])->iface
			      : FI_HMEM_SYSTEM) != FI_HMEM_SYNAPSEAI);

	/* Use a registered read protocol if one applies. */
	efa_proto_proto_select_emulated_read_protocol(ep, txe->peer, txe, &proto);
	assert(proto && "No emulated read protocol was selected for the transfer");
	return 0;
}

/**
 * @brief Post an rma read request whose protocol is chosen
 *
 * @param ep efa proto ep
 * @param txe tx entry
 * @return int 0 on success, negative integer on failure.
 */
ssize_t efa_proto_rma_post_read(struct efa_proto_ep *ep, struct efa_proto_ope *txe)
{
	EFA_PROTO_DEVICE_READ_TXE *device_read;
	ssize_t ret;

	if (txe->proto != &efa_proto_protocol_device_read)
		return efa_proto_rma_post_read_proto(ep, txe, txe->proto);

	device_read = efa_proto_txe_reader(txe);
	ret = efa_proto_ope_prepare_to_post_read(txe, &device_read->rma,
						 &device_read->read, 0);
	if (ret)
		return ret;

	ret = efa_proto_ope_post_read(txe, &device_read->rma,
				      &device_read->read);
	if (OFI_UNLIKELY(ret)) {
		if (ret == -FI_ENOBUFS)
			ret = -FI_EAGAIN;
	}
	return ret;
}

ssize_t efa_proto_rma_generic_readmsg(struct efa_proto_ep *efa_proto_ep,
				    const struct fi_msg_rma *msg, uint64_t fi_flags,
				    uint32_t internal_flags)
{
	ssize_t err;
	struct efa_proto_ope *txe = NULL;
	struct efa_proto_ope_read *read;
	struct efa_proto_peer *peer;
	struct fi_msg txe_msg;
	bool needs_handshake;

	efa_proto_tracepoint(read_begin_msg_context,
			   (size_t) msg->context, (size_t) msg->addr);

	EFA_DBG(FI_LOG_EP_DATA,
	       "read iov_len: %lu flags: %lx\n",
	       ofi_total_iov_len(msg->msg_iov, msg->iov_count),
	       fi_flags);

	efa_perfset_start(efa_proto_ep, perf_efa_tx);
	EFA_GENLOCK_LOCK(&efa_proto_ep->srx_lock, efa_srx_lock_sym);

	peer = efa_proto_ep_get_peer_explicit(efa_proto_ep, msg->addr);
	if (OFI_UNLIKELY(!peer)) {
		EFA_WARN(FI_LOG_EP_DATA,
			 "fi_read to fi_addr %lu which has no peer. Was it "
			 "removed by fi_av_remove?\n", msg->addr);
		err = -FI_EINVAL;
		goto out;
	}

	if (peer->flags & EFA_PROTO_PEER_IN_BACKOFF) {
		err = -FI_EAGAIN;
		goto out;
	}

	txe = ofi_buf_alloc(efa_proto_ep->base_ep.txe_pool);
	if (OFI_UNLIKELY(!txe)) {
		EFA_DBG(FI_LOG_EP_CTRL, "TX entries exhausted.\n");
		err = -FI_EAGAIN;
		goto out;
	}

	efa_proto_rma_msg(msg, &txe_msg);
	efa_proto_rma_txe_init(efa_proto_ep, peer, &txe_msg, msg,
			     ofi_op_read_req, fi_flags, txe);

	/* Without the peer's handshake the protocol is chosen on repost */
	needs_handshake = efa_proto_rma_needs_handshake(efa_proto_ep, peer);
	if (!needs_handshake) {
		err = efa_proto_rma_choose_read_protocol(efa_proto_ep, txe);
		if (OFI_UNLIKELY(err)) {
			/* the txe is not constructed, so it is on no list */
			efa_proto_proto_release_selection_mrs(txe);
			ofi_buf_free(txe);
			txe = NULL;
			goto out;
		}
	}

	efa_proto_rma_txe_fill(txe, efa_proto_ep, peer, &txe_msg,
			     ofi_op_read_req, fi_flags, internal_flags);

	if (OFI_UNLIKELY(needs_handshake))
		err = efa_proto_ep_enforce_handshake_for_txe(efa_proto_ep, txe);
	else
		err = efa_proto_rma_post_read(efa_proto_ep, txe);

out:
	if (OFI_UNLIKELY(err && txe)) {
		if (txe->efa_outstanding_tx_ops == 0) {
			efa_proto_txe_release(txe);
		} else {
			/*
			 * Some segments are in flight. Clamp the target length
			 * so the final in-flight completion releases the txe
			 * via efa_proto_pke_handle_rma_read_completion(). Suppress
			 * the application-visible completion: we are returning
			 * an error to the caller, so the completion handler must
			 * not write a CQ entry (NO_COMPLETION) nor bump the
			 * counter (NO_COUNTER) for this op.
			 */
			if (txe->proto == &efa_proto_protocol_device_read) {
				read = &efa_proto_txe_reader(txe)->read;
				read->bytes_read_total_len =
					read->bytes_read_submitted;
			}
			txe->internal_flags |= EFA_PROTO_TXE_NO_COMPLETION |
					       EFA_PROTO_TXE_NO_COUNTER;
		}
	}

	EFA_GENLOCK_UNLOCK(&efa_proto_ep->srx_lock, efa_srx_lock_sym);
	efa_perfset_end(efa_proto_ep, perf_efa_tx);
	return err;
}

ssize_t efa_proto_rma_readmsg(struct fid_ep *ep, const struct fi_msg_rma *msg, uint64_t flags)
{
	ssize_t err;
	struct efa_proto_ep *efa_proto_ep;
	fi_addr_t tmp_addr;
	struct fi_msg_rma *msg_clone;
	void *shm_desc[EFA_PROTO_IOV_LIMIT];
	void **tmp_desc;
	fi_addr_t shm_addr;

	efa_proto_ep = container_of(ep, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
	err = efa_proto_ep_cap_check_rma(efa_proto_ep);
	if (err)
		return err;

	err = efa_proto_attempt_to_sync_memops_iov(efa_proto_ep, (struct iovec *)msg->msg_iov, msg->desc, msg->iov_count);
	if (err)
		return err;

	assert(msg->iov_count <= efa_proto_ep->base_ep.info->tx_attr->iov_limit);

	assert(msg->rma_iov_count > 0);
	assert(msg->rma_iov_count <= efa_proto_ep->base_ep.info->tx_attr->rma_iov_limit);
	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, msg->addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			tmp_addr = msg->addr;
			tmp_desc = msg->desc;
			msg_clone = (struct fi_msg_rma *)msg;
			msg_clone->addr = shm_addr;
			if (msg->desc) {
				efa_proto_get_desc_for_shm(msg->iov_count, msg->desc, shm_desc);
				msg_clone->desc = shm_desc;
			} else {
				msg_clone->desc = NULL;
			}
			err = fi_readmsg(efa_proto_ep->shm_ep, msg_clone, flags);
			msg_clone->addr = tmp_addr;
			msg_clone->desc = tmp_desc;
			return err;
		}
	}
	
	err = efa_proto_rma_generic_readmsg(efa_proto_ep, msg, flags, 0);
	return err;
}

ssize_t efa_proto_rma_readv(struct fid_ep *ep, const struct iovec *iov, void **desc,
		      size_t iov_count, fi_addr_t src_addr, uint64_t addr,
		      uint64_t key, void *context)
{
	struct fi_rma_iov rma_iov;
	struct fi_msg_rma msg;
	struct efa_proto_ep *efa_proto_ep;
	void *shm_desc[EFA_PROTO_IOV_LIMIT] = {NULL};
	fi_addr_t shm_addr;
	int err;

	efa_proto_ep = container_of(ep, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
	err = efa_proto_ep_cap_check_rma(efa_proto_ep);
	if (err)
		return err;

	err = efa_proto_attempt_to_sync_memops_iov(efa_proto_ep, (struct iovec *)iov, desc, iov_count);
	if (err)
		return err;

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, src_addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			if (desc)
				efa_proto_get_desc_for_shm(iov_count, desc, shm_desc);

			return fi_readv(efa_proto_ep->shm_ep, iov, desc? shm_desc : NULL, iov_count, shm_addr, addr, key, context);
		}
	}

	EFA_SETUP_RMA_IOV(rma_iov, addr, ofi_total_iov_len(iov, iov_count), key);

	memset(&msg, 0, sizeof(msg));
	EFA_SETUP_MSG_RMA(msg, iov, desc, iov_count, src_addr, &rma_iov, 1, context, 0);
	
	err = efa_proto_rma_generic_readmsg(efa_proto_ep, &msg, efa_proto_tx_flags(efa_proto_ep), 0);
	return err;
}

ssize_t efa_proto_rma_read(struct fid_ep *ep, void *buf, size_t len, void *desc,
		     fi_addr_t src_addr, uint64_t addr, uint64_t key,
		     void *context)
{
	struct iovec iov;
	struct efa_proto_ep *efa_proto_ep;
	struct fi_msg_rma msg;
	struct fi_rma_iov rma_iov;
	void *shm_desc[EFA_PROTO_IOV_LIMIT] = {NULL};
	fi_addr_t shm_addr;
	int err;

	efa_proto_ep = container_of(ep, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
	assert(len <= efa_proto_ep->base_ep.max_rma_size);
	err = efa_proto_ep_cap_check_rma(efa_proto_ep);
	if (err)
		return err;

	iov.iov_base = (void *)buf;
	iov.iov_len = len;
	err = efa_proto_attempt_to_sync_memops_iov(efa_proto_ep, &iov, &desc, 1);
	if (err)
		return err;

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, src_addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			if (desc)
				efa_proto_get_desc_for_shm(1, &desc, shm_desc);

			return fi_read(efa_proto_ep->shm_ep, buf, len, desc? shm_desc[0] : NULL, shm_addr, addr, key, context);
		}
	}

	EFA_SETUP_RMA_IOV(rma_iov, addr, ofi_total_iov_len(&iov, 1), key);

	memset(&msg, 0, sizeof(msg));
	EFA_SETUP_MSG_RMA(msg, &iov, &desc, 1, src_addr, &rma_iov, 1, context, 0);
	
	err = efa_proto_rma_generic_readmsg(efa_proto_ep, &msg, efa_proto_tx_flags(efa_proto_ep), 0);
	return err;
}

/**
 * @brief Determine if an emulated write should use the read based protocol.
 *
 * The peer RDMA-reads the source buffer, so this requires local p2p, a read
 * capable peer, and a registrable source buffer. The write size is checked
 * against longread_write.MIN by efa_proto_proto_longread_write_can_use().
 */
bool efa_proto_rma_should_write_using_longread(struct efa_proto_ep *ep,
					     struct efa_proto_ope *txe,
					     struct efa_proto_peer *peer,
					     bool use_p2p)
{
	return use_p2p &&
	       efa_proto_interop_rdma_read(ep, peer) &&
	       (txe->desc[0] || efa_is_cache_available(efa_proto_ep_proto_domain(ep)));
}

/**
 * @brief Post an emulated write using a selected write protocol.
 *
 * Builds the selected protocol's packets, sends them, and runs the protocol's
 * post-send bookkeeping. On failure the packet entries are released here and
 * the caller reports the error.
 */
ssize_t efa_proto_rma_post_write_proto(struct efa_proto_ep *ep,
				     struct efa_proto_ope *txe,
				     struct efa_proto_protocol *proto)
{
	uint64_t pke_send_flags = 0;
	ssize_t err;
	int i;

	if (efa_proto_ep_get_available_tx_pkts(ep) == 0)
		return -FI_EAGAIN;

	err = proto->construct_tx_pkes(ep, txe, &pke_send_flags);
	if (err)
		return err;

	assert(efa_proto_pkt_type_is_req(txe->req_pkt_type));

	err = efa_proto_pke_sendv(ep->send_pkt_entry_vec,
				ep->send_pkt_entry_vec_size, pke_send_flags);
	if (err) {
		if (err != -FI_EAGAIN)
			EFA_WARN(FI_LOG_EP_DATA,
				 "%s protocol: posting %zu pkts of pkt type %u failed, op %u, ope id %u, total_len %" PRIu64 ": %s\n",
				 proto->name, ep->send_pkt_entry_vec_size,
				 txe->req_pkt_type, txe->op,
				 efa_proto_ope_get_ope_id(txe), txe->total_len,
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
 * @brief Choose an RMA write's protocol and set txe->proto to it. Call only
 * when efa_proto_rma_needs_handshake() is false.
 */
ssize_t efa_proto_rma_choose_write_protocol(struct efa_proto_ep *ep,
					  struct efa_proto_ope *txe)
{
	ssize_t err;
	int use_p2p;
	struct efa_proto_protocol *proto;

	err = efa_proto_ep_use_p2p_for_mr(ep, txe->desc[0]);
	if (err < 0)
		return err;

	use_p2p = err;

	if (efa_proto_rma_should_write_using_rdma(ep, txe, txe->peer,
						  use_p2p)) {
		txe->proto = &efa_proto_protocol_device_write;
		return 0;
	}

	/* Use a registered write protocol if one applies. */
	efa_proto_proto_select_emulated_write_protocol(ep, txe->peer, txe,
						     use_p2p, &proto);
	if (OFI_UNLIKELY(!proto)) {
		EFA_WARN(FI_LOG_EP_DATA,
			 "No emulated write protocol was selected for the transfer\n");
		return -FI_EOPNOTSUPP;
	}
	return 0;
}

/**
 * @brief Post an RMA write whose protocol is chosen
 *
 * @param ep		The endpoint.
 * @param txe	The ope context for this write.
 * @return On success return 0, otherwise return a negative libfabric error code.
 */
ssize_t efa_proto_rma_post_write(struct efa_proto_ep *ep, struct efa_proto_ope *txe)
{
	EFA_PROTO_DEVICE_WRITE_TXE *device_write;

	if (txe->proto != &efa_proto_protocol_device_write)
		return efa_proto_rma_post_write_proto(ep, txe, txe->proto);

	device_write = efa_proto_txe_writer(txe);
	efa_proto_ope_prepare_to_post_write(txe, &device_write->rma,
					    &device_write->write);
	return efa_proto_ope_post_remote_write(txe, &device_write->rma,
					       &device_write->write);
}

static inline ssize_t efa_proto_rma_generic_writemsg(struct efa_proto_ep *efa_proto_ep,
			 const struct fi_msg_rma *msg,
			 uint64_t fi_flags,
			 uint32_t internal_flags)
{
	ssize_t err;
	struct efa_proto_ope_write *write;
	struct efa_proto_ope *txe;
	struct efa_proto_peer *peer;
	struct fi_msg txe_msg;
	bool needs_handshake;

	efa_proto_tracepoint(write_begin_msg_context,
			   (size_t) msg->context, (size_t) msg->addr);

	efa_perfset_start(efa_proto_ep, perf_efa_tx);

	EFA_DBG(FI_LOG_EP_DATA,
	       "write iov_len %lu flags: %lx\n",
	       ofi_total_iov_len(msg->msg_iov, msg->iov_count),
	       fi_flags);

	EFA_GENLOCK_LOCK(&efa_proto_ep->srx_lock, efa_srx_lock_sym);

	peer = efa_proto_ep_get_peer_explicit(efa_proto_ep, msg->addr);
	if (OFI_UNLIKELY(!peer)) {
		EFA_WARN(FI_LOG_EP_DATA,
			 "fi_write to fi_addr %lu which has no peer. Was it "
			 "removed by fi_av_remove?\n", msg->addr);
		err = -FI_EINVAL;
		goto out;
	}
	if (peer->flags & EFA_PROTO_PEER_IN_BACKOFF) {
		err = -FI_EAGAIN;
		goto out;
	}

	txe = ofi_buf_alloc(efa_proto_ep->base_ep.txe_pool);
	if (OFI_UNLIKELY(!txe)) {
		EFA_DBG(FI_LOG_EP_CTRL, "TX entries exhausted.\n");
		err = -FI_EAGAIN;
		goto out;
	}

	efa_proto_rma_msg(msg, &txe_msg);
	efa_proto_rma_txe_init(efa_proto_ep, peer, &txe_msg, msg, ofi_op_write,
			     fi_flags, txe);

	/* Without the peer's handshake the protocol is chosen on repost */
	needs_handshake = efa_proto_rma_needs_handshake(efa_proto_ep, peer);
	if (!needs_handshake) {
		err = efa_proto_rma_choose_write_protocol(efa_proto_ep, txe);
		if (OFI_UNLIKELY(err)) {
			/* the txe is not constructed, so it is on no list */
			efa_proto_proto_release_selection_mrs(txe);
			ofi_buf_free(txe);
			goto out;
		}
	}

	efa_proto_rma_txe_fill(txe, efa_proto_ep, peer, &txe_msg,
			     ofi_op_write, fi_flags, internal_flags);

	if (OFI_UNLIKELY(needs_handshake))
		err = efa_proto_ep_enforce_handshake_for_txe(efa_proto_ep, txe);
	else
		err = efa_proto_rma_post_write(efa_proto_ep, txe);
	if (OFI_UNLIKELY(err)) {
		if (txe->efa_outstanding_tx_ops == 0) {
			efa_proto_txe_release(txe);
		} else {
			/*
			 * Some segments are in flight. Clamp the target length
			 * so the final in-flight completion releases the txe
			 * via efa_proto_pke_handle_rma_completion(). Suppress the
			 * application-visible completion: we are returning an
			 * error to the caller, so the completion handler must
			 * not write a CQ entry (NO_COMPLETION) nor bump the
			 * counter (NO_COUNTER) for this op.
			 */
			if (txe->proto == &efa_proto_protocol_device_write) {
				write = &efa_proto_txe_writer(txe)->write;
				write->bytes_write_total_len =
					write->bytes_write_submitted;
			}
			txe->internal_flags |= EFA_PROTO_TXE_NO_COMPLETION |
					       EFA_PROTO_TXE_NO_COUNTER;
		}
	}
out:
	EFA_GENLOCK_UNLOCK(&efa_proto_ep->srx_lock, efa_srx_lock_sym);
	efa_perfset_end(efa_proto_ep, perf_efa_tx);
	return err;
}

ssize_t efa_proto_rma_writemsg(struct fid_ep *ep,
			 const struct fi_msg_rma *msg,
			 uint64_t flags)
{
	struct efa_proto_ep *efa_proto_ep;
	fi_addr_t tmp_addr;
	struct fi_msg_rma *msg_clone;
	void *shm_desc[EFA_PROTO_IOV_LIMIT];
	void **tmp_desc;
	fi_addr_t shm_addr;
	int err;

	efa_proto_ep = container_of(ep, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
	err = efa_proto_ep_cap_check_rma(efa_proto_ep);
	if (err)
		return err;

	assert(msg->iov_count <= efa_proto_ep->base_ep.info->tx_attr->iov_limit);
	assert(msg->rma_iov_count > 0);
	assert(msg->rma_iov_count <= efa_proto_ep->base_ep.info->tx_attr->rma_iov_limit);

	err = efa_proto_attempt_to_sync_memops_iov(efa_proto_ep, (struct iovec *)msg->msg_iov, msg->desc, msg->iov_count);
	if (err)
		return err;

	assert(msg->iov_count <= efa_proto_ep->base_ep.info->tx_attr->iov_limit);

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, msg->addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			tmp_addr = msg->addr;
			tmp_desc = msg->desc;
			msg_clone = (struct fi_msg_rma *)msg;
			msg_clone->addr = shm_addr;
			if (msg->desc) {
				efa_proto_get_desc_for_shm(msg->iov_count, msg->desc, shm_desc);
				msg_clone->desc = shm_desc;
			} else {
				msg_clone->desc = NULL;
			}
			err = fi_writemsg(efa_proto_ep->shm_ep, msg, flags);
			msg_clone->addr = tmp_addr;
			msg_clone->desc = tmp_desc;
			return err;
		}
	}
	
	err = efa_proto_rma_generic_writemsg(efa_proto_ep, msg, flags, 0);
	return err;
}

ssize_t efa_proto_rma_writev(struct fid_ep *ep, const struct iovec *iov, void **desc,
		       size_t iov_count, fi_addr_t dest_addr, uint64_t addr,
		       uint64_t key, void *context)
{
	struct fi_rma_iov rma_iov;
	struct fi_msg_rma msg;
	struct efa_proto_ep *efa_proto_ep;
	void *shm_desc[EFA_PROTO_IOV_LIMIT] = {NULL};
	fi_addr_t shm_addr;
	int err;

	efa_proto_ep = container_of(ep, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
	err = efa_proto_ep_cap_check_rma(efa_proto_ep);
	if (err)
		return err;

	err = efa_proto_attempt_to_sync_memops_iov(efa_proto_ep, (struct iovec *)iov, desc, iov_count);
	if (err)
		return err;

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, dest_addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			if (desc)
				efa_proto_get_desc_for_shm(iov_count, desc, shm_desc);
			return fi_writev(efa_proto_ep->shm_ep, iov, desc? shm_desc : NULL, iov_count, shm_addr, addr, key, context);
		}
	}

	EFA_SETUP_RMA_IOV(rma_iov, addr, ofi_total_iov_len(iov, iov_count), key);

	memset(&msg, 0, sizeof(msg));
	EFA_SETUP_MSG_RMA(msg, iov, desc, iov_count, dest_addr, &rma_iov, 1, context, 0);
	
	err = efa_proto_rma_generic_writemsg(efa_proto_ep, &msg, efa_proto_tx_flags(efa_proto_ep), 0);
	return err;
}

ssize_t efa_proto_rma_write(struct fid_ep *ep, const void *buf, size_t len, void *desc,
		      fi_addr_t dest_addr, uint64_t addr, uint64_t key,
		      void *context)
{
	struct iovec iov;
	struct fi_rma_iov rma_iov;
	struct fi_msg_rma msg;
	struct efa_proto_ep *efa_proto_ep;
	void *shm_desc[EFA_PROTO_IOV_LIMIT] = {NULL};
	fi_addr_t shm_addr;
	int err;

	efa_proto_ep = container_of(ep, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
	assert(len <= efa_proto_ep->base_ep.max_rma_size);
	err = efa_proto_ep_cap_check_rma(efa_proto_ep);
	if (err)
		return err;

	iov.iov_base = (void *)buf;
	iov.iov_len = len;
	err = efa_proto_attempt_to_sync_memops_iov(efa_proto_ep, &iov, &desc, 1);
	if (err)
		return err;

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, dest_addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			if (desc)
				efa_proto_get_desc_for_shm(1, &desc, shm_desc);
			return fi_write(efa_proto_ep->shm_ep, buf, len, desc? shm_desc[0] : NULL, shm_addr, addr, key, context);
		}
	}

	EFA_SETUP_RMA_IOV(rma_iov, addr, ofi_total_iov_len(&iov, 1), key);

	memset(&msg, 0, sizeof(msg));
	EFA_SETUP_MSG_RMA(msg, &iov, &desc, 1, dest_addr, &rma_iov, 1, context, 0);
	
	err = efa_proto_rma_generic_writemsg(efa_proto_ep, &msg, efa_proto_tx_flags(efa_proto_ep), 0);
	return err;
}

ssize_t efa_proto_rma_writedata(struct fid_ep *ep, const void *buf, size_t len,
			  void *desc, uint64_t data, fi_addr_t dest_addr,
			  uint64_t addr, uint64_t key, void *context)
{
	struct iovec iov;
	struct fi_rma_iov rma_iov;
	struct fi_msg_rma msg;
	struct efa_proto_ep *efa_proto_ep;
	void *shm_desc[EFA_PROTO_IOV_LIMIT] = {NULL};
	fi_addr_t shm_addr;
	int err;

	efa_proto_ep = container_of(ep, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
	assert(len <= efa_proto_ep->base_ep.max_rma_size);
	err = efa_proto_ep_cap_check_rma(efa_proto_ep);
	if (err)
		return err;

	iov.iov_base = (void *)buf;
	iov.iov_len = len;
	err = efa_proto_attempt_to_sync_memops_iov(efa_proto_ep, &iov, &desc, 1);
	if (err)
		return err;

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, dest_addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			if (desc)
				efa_proto_get_desc_for_shm(1, &desc, shm_desc);
			return fi_writedata(efa_proto_ep->shm_ep, buf, len, desc? shm_desc[0] : NULL, data, shm_addr, addr, key, context);
		}
	}

	EFA_SETUP_RMA_IOV(rma_iov, addr, len, key);

	memset(&msg, 0, sizeof(msg));
	EFA_SETUP_MSG_RMA(msg, &iov, &desc, 1, dest_addr, &rma_iov, 1, context, data);
	
	err = efa_proto_rma_generic_writemsg(efa_proto_ep, &msg, FI_REMOTE_CQ_DATA | efa_proto_tx_flags(efa_proto_ep), 0);
	return err;
}

ssize_t efa_proto_rma_inject_write(struct fid_ep *ep, const void *buf, size_t len,
			     fi_addr_t dest_addr, uint64_t addr, uint64_t key)
{
	struct fi_msg_rma msg;
	struct iovec iov;
	struct fi_rma_iov rma_iov;
	struct efa_proto_ep *efa_proto_ep;
	fi_addr_t shm_addr;
	int err;

	efa_proto_ep = container_of(ep, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
	assert(len <= efa_proto_ep->base_ep.inject_rma_size);
	err = efa_proto_ep_cap_check_rma(efa_proto_ep);
	if (err)
		return err;

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, dest_addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			return fi_inject_write(efa_proto_ep->shm_ep, buf, len, shm_addr, addr, key);
		}
	}

	iov.iov_base = (void *)buf;
	iov.iov_len = len;

	EFA_SETUP_RMA_IOV(rma_iov, addr, len, key);

	memset(&msg, 0, sizeof(msg));
	EFA_SETUP_MSG_RMA(msg, &iov, NULL, 1, dest_addr, &rma_iov, 1, NULL, 0);
	
	err = efa_proto_rma_generic_writemsg(efa_proto_ep, &msg, FI_INJECT, EFA_PROTO_TXE_NO_COMPLETION);
	return err;
}

ssize_t efa_proto_rma_inject_writedata(struct fid_ep *ep, const void *buf, size_t len,
				 uint64_t data, fi_addr_t dest_addr, uint64_t addr,
				 uint64_t key)
{
	struct fi_msg_rma msg;
	struct iovec iov;
	struct fi_rma_iov rma_iov;
	struct efa_proto_ep *efa_proto_ep;
	fi_addr_t shm_addr;
	int err;

	efa_proto_ep = container_of(ep, struct efa_proto_ep, base_ep.util_ep.ep_fid.fid);
	assert(len <= efa_proto_ep->base_ep.inject_rma_size);
	err = efa_proto_ep_cap_check_rma(efa_proto_ep);
	if (err)
		return err;

	if (efa_proto_ep->shm_ep) {
		shm_addr = efa_proto_ep_get_explicit_shm_fi_addr(efa_proto_ep, dest_addr);
		if (shm_addr != FI_ADDR_NOTAVAIL) {
			return fi_inject_writedata(efa_proto_ep->shm_ep, buf, len, data, shm_addr, addr, key);
		}
	}

	iov.iov_base = (void *)buf;
	iov.iov_len = len;

	EFA_SETUP_RMA_IOV(rma_iov, addr, len, key);

	memset(&msg, 0, sizeof(msg));
	EFA_SETUP_MSG_RMA(msg, &iov, NULL, 1, dest_addr, &rma_iov, 1, NULL, data);
	
	err = efa_proto_rma_generic_writemsg(efa_proto_ep, &msg, FI_INJECT | FI_REMOTE_CQ_DATA,
					   EFA_PROTO_TXE_NO_COMPLETION);
	return err;
}

struct fi_ops_rma efa_proto_rma_ops = {
	.size = sizeof(struct fi_ops_rma),
	.read = efa_proto_rma_read,
	.readv = efa_proto_rma_readv,
	.readmsg = efa_proto_rma_readmsg,
	.write = efa_proto_rma_write,
	.writev = efa_proto_rma_writev,
	.writemsg = efa_proto_rma_writemsg,
	.inject = efa_proto_rma_inject_write,
	.writedata = efa_proto_rma_writedata,
	.injectdata = efa_proto_rma_inject_writedata,
};

