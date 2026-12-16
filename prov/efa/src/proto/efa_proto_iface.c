/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include "efa_proto_iface.h"
#include "efa.h"
#include "efa_proto_domain.h"
#include "efa_proto_ope.h"
#include "efa_proto_pke_nonreq.h"
#include "protocols/efa_proto_eager.h"
#include "protocols/efa_proto_eager_write.h"
#include "protocols/efa_proto_longcts.h"
#include "protocols/efa_proto_longread.h"
#include "protocols/efa_proto_longread_write.h"
#include "protocols/efa_proto_longcts_write.h"
#include "protocols/efa_proto_medium.h"
#include "protocols/efa_proto_runtread.h"
#include "protocols/efa_proto_longcts_rtr.h"
#include "protocols/efa_proto_short_rtr.h"
#include "efa_proto_msg_fiops.h"

// TODO double-check for ROCr
#if HAVE_CUDA || HAVE_NEURON || HAVE_ROCR
size_t efa_proto_max_eager_msg_size_with_largest_header(void){
	static bool computed = false;
	static size_t size = 0;

	if (!computed) {
		assert(g_efa_selected_device_list);
		size = g_efa_selected_device_list[0].ibv_port_attr.max_msg_sz - efa_proto_pkt_type_get_max_hdr_size();
		computed = true;
	}

	return size;
}
#else
size_t efa_proto_max_eager_msg_size_with_largest_header(void){
	return 0;
}
#endif


/* List of supported protocols.
 * The protocols listed here will be tried in the order they're listed.
 * The first protocol that can be used for the TX operation will be used.
 */
static struct efa_proto_iface *efa_proto_ifaces[] = {
	&efa_proto_eager,
	&efa_proto_medium,
	&efa_proto_runtread,
	&efa_proto_longread,
	/* Long CTS is the final fallback for messages within its size bounds. */
	&efa_proto_longcts,
};

static size_t efa_proto_send_protocol_count = ARRAY_SIZE(efa_proto_ifaces);

void efa_proto_configure_force_send(const char *proto_name){
	struct efa_proto_iface *selected_proto;
	size_t i, hmem_iface;

	efa_proto_send_protocol_count = proto_name ? 0 : ARRAY_SIZE(efa_proto_ifaces);

	if (!proto_name)
		return;

	for (i = 0; i < ARRAY_SIZE(efa_proto_ifaces); ++i) {
		if (!strcmp(proto_name, efa_proto_ifaces[i]->name))
			break;
	}

	if (i == ARRAY_SIZE(efa_proto_ifaces)) {
		EFA_WARN(FI_LOG_CORE,
			 "FI_EFA_RDM_FORCE_SEND_PROTO=%s does not name a "
			 "send protocol; send protocol selection will fail\n",
			 proto_name);
		return;
	}

	selected_proto = efa_proto_ifaces[i];
	efa_proto_ifaces[i] = efa_proto_ifaces[0];
	efa_proto_ifaces[0] = selected_proto;

	for (hmem_iface = 0; hmem_iface < OFI_HMEM_MAX; ++hmem_iface) {
		efa_proto_ifaces[0]->min_size[hmem_iface] = 0;
		efa_proto_ifaces[0]->max_size[hmem_iface] = SIZE_MAX;
	}

	efa_proto_send_protocol_count = 1;

	EFA_WARN(FI_LOG_CORE,
		 "FI_EFA_RDM_FORCE_SEND_PROTO=%s is for debugging only; "
		 "sends that cannot use this protocol will fail\n",
		 proto_name);
}

/*
 * Emulated write protocols, tried in order during selection.
 */
static struct efa_proto_iface * const efa_proto_emulated_write_protocols[] = {
	&efa_proto_eager_write,
	&efa_proto_longread_write,
	&efa_proto_longcts_write,
};

/*
 * Emulated read protocols, tried in order during selection.
 */
static struct efa_proto_iface * const efa_proto_emulated_read_protocols[] = {
	&efa_proto_short_rtr,
	&efa_proto_longcts_rtr,
};

static void efa_proto_define_bound_params_for_proto(struct efa_proto_iface *proto){
	if (proto->min_param_name)
		fi_param_define(&efa_prov, proto->min_param_name, FI_PARAM_SIZE_T,
				"The inclusive minimum message size eligible for the %s protocol.",
				proto->name);

	if (proto->max_param_name)
		fi_param_define(&efa_prov, proto->max_param_name, FI_PARAM_SIZE_T,
				"The inclusive maximum message size eligible for the %s protocol.",
				proto->name);
}

void efa_proto_define_bound_params(void){
	size_t i;

	for (i = 0; i < ARRAY_SIZE(efa_proto_ifaces); ++i)
		efa_proto_define_bound_params_for_proto(efa_proto_ifaces[i]);
	for (i = 0; i < ARRAY_SIZE(efa_proto_emulated_write_protocols); ++i)
		efa_proto_define_bound_params_for_proto(efa_proto_emulated_write_protocols[i]);
	for (i = 0; i < ARRAY_SIZE(efa_proto_emulated_read_protocols); ++i)
		efa_proto_define_bound_params_for_proto(efa_proto_emulated_read_protocols[i]);
}

static void efa_proto_init_bounds(struct efa_proto_iface *proto, enum fi_hmem_iface target_hmem_iface, enum fi_hmem_iface bounds_profile_hmem_iface){
	bool apply_param = true;

	proto->min_size[target_hmem_iface] = 0;
	proto->max_size[target_hmem_iface] = SIZE_MAX;
	if (proto->set_bounds)
		apply_param = proto->set_bounds(proto, target_hmem_iface, bounds_profile_hmem_iface);

	/* Keep defaults unless a set env override applies to this bounds profile. */
	if (!apply_param)
		return;

	if (proto->min_param_name)
		fi_param_get_size_t(&efa_prov, proto->min_param_name, &proto->min_size[target_hmem_iface]);
	if (proto->max_param_name)
		fi_param_get_size_t(&efa_prov, proto->max_param_name, &proto->max_size[target_hmem_iface]);
}

void efa_proto_init_bounds_for_hmem_iface(enum fi_hmem_iface target_hmem_iface, enum fi_hmem_iface bounds_profile_hmem_iface){
	size_t i;

	for (i = 0; i < ARRAY_SIZE(efa_proto_ifaces); ++i)
		efa_proto_init_bounds(efa_proto_ifaces[i], target_hmem_iface, bounds_profile_hmem_iface);
	for (i = 0; i < ARRAY_SIZE(efa_proto_emulated_write_protocols); ++i)
		efa_proto_init_bounds(efa_proto_emulated_write_protocols[i], target_hmem_iface, bounds_profile_hmem_iface);
	for (i = 0; i < ARRAY_SIZE(efa_proto_emulated_read_protocols); ++i)
		efa_proto_init_bounds(efa_proto_emulated_read_protocols[i], target_hmem_iface, bounds_profile_hmem_iface);
}

void efa_proto_handle_receipt_recv(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_receipt_hdr *receipt_hdr =
		efa_proto_pke_get_receipt_hdr(pkt_entry);
	struct efa_proto_ope *txe =
		efa_proto_ep_live_txe_from_id(pkt_entry->ep, receipt_hdr->tx_id);

	if (!txe) {
		EFA_PROTO_GET_PKE_PEER_ADDR_STR(pkt_entry, peer_addr_str);
		EFA_INFO(FI_LOG_CQ,
			 "RECEIPT tx_id %u msg_id %u from peer %s names a send that is no longer live, dropping it\n",
			 receipt_hdr->tx_id, receipt_hdr->msg_id, peer_addr_str);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	if (txe->state == EFA_PROTO_OPE_ERR) {
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	/* Write send completion immediately to preserve DC semantics. */
	efa_proto_txe_report_completion(txe);

	if (txe->state == EFA_PROTO_OPE_SEND)
		dlist_remove(&txe->entry);

	/*
	 * The TXE is released either here or when the request/CTSDATA packet's
	 * send completes, whichever happens last.
	 */
	txe->internal_flags |= EFA_PROTO_TXE_REMOTE_ACK_RECEIVED;
	if (efa_proto_txe_with_remote_ack_ready_for_release(txe))
		efa_proto_txe_release(txe);

	efa_proto_pke_release_rx(pkt_entry);
}

void efa_proto_handle_eor_recv(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_eor_hdr *eor_hdr =
		(struct efa_proto_eor_hdr *) pkt_entry->wiredata;
	struct efa_proto_ope *txe =
		efa_proto_ep_live_txe_from_id(pkt_entry->ep, eor_hdr->send_id);

	if (!txe) {
		EFA_PROTO_GET_PKE_PEER_ADDR_STR(pkt_entry, peer_addr_str);
		EFA_INFO(FI_LOG_CQ,
			 "EOR send_id %u recv_id %u from peer %s names a send that is no longer live, dropping it\n",
			 eor_hdr->send_id, eor_hdr->recv_id, peer_addr_str);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	if (txe->state == EFA_PROTO_OPE_ERR) {
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	efa_proto_handle_ope_pke(pkt_entry, txe);
}

/**
 * @brief Hand a received packet that names a live ope to the ope's protocol
 *
 * @param[in]	pkt_entry	the received packet
 * @param[in]	ope		the ope the packet names
 */
void efa_proto_handle_ope_pke(struct efa_proto_pke *pkt_entry,
			      struct efa_proto_ope *ope)
{
	efa_proto_pke_callback handler;

	if (ope->type == EFA_PROTO_TXE)
		handler = ope->proto->handle_txe_pke;
	else
		handler = ope->proto->handle_rxe_pke;

	if (OFI_UNLIKELY(!handler)) {
		efa_proto_report_unexpected_pke(pkt_entry, ope);
		return;
	}

	efa_proto_pke_set_ope(pkt_entry, ope);
	handler(pkt_entry);
}

/**
 * @brief Report a received packet that names an ope whose protocol does not
 * take it as an EQ error, and release the packet
 *
 * @param[in]	pkt_entry	the received packet
 * @param[in]	ope		the ope the packet names
 */
void efa_proto_report_unexpected_pke(struct efa_proto_pke *pkt_entry,
				     struct efa_proto_ope *ope)
{
	struct efa_proto_ep *ep = pkt_entry->ep;

	EFA_PROTO_GET_PKE_PEER_ADDR_STR(pkt_entry, peer_addr_str);
	EFA_WARN(FI_LOG_CQ,
		 "Packet type %d from peer %s names ope id %" PRIu32 " (type %d, protocol %s), which does not take it\n",
		 efa_proto_pke_get_base_hdr(pkt_entry)->type, peer_addr_str,
		 ope->local_ope_id, ope->type, ope->proto->name);
	efa_base_ep_write_eq_error(&ep->base_ep, FI_EIO,
				   FI_EFA_ERR_INVALID_PKT_TYPE);
	efa_proto_pke_release_rx(pkt_entry);
}

void efa_proto_txe_init_buffers(struct efa_proto_ep *ep,
						  const struct fi_msg *msg,
						  struct efa_proto_ope *txe)
{
	txe->ep = ep;
	txe->iov_count = msg->iov_count;
	memcpy(txe->iov, msg->msg_iov, sizeof(struct iovec) * msg->iov_count);
	memset(txe->mr, 0, sizeof(*txe->mr) * msg->iov_count);

	efa_proto_mr_gen_init_ope_desc(txe);
	if (msg->desc) {
		memcpy(txe->desc, msg->desc, sizeof(*msg->desc) * msg->iov_count);
		efa_proto_mr_gen_capture_in_ope_desc(txe);
	} else {
		memset(txe->desc, 0, sizeof(*txe->desc) * msg->iov_count);
	}
	txe->total_len = ofi_total_iov_len(msg->msg_iov, msg->iov_count);
}

/*
 * Whether a send or emulated write must use a long read protocol. A packet
 * protocol copies a packet whose payload spans iovs through a host bounce
 * buffer (efa_proto_pke_init_payload_from_ope()), and the host cannot copy
 * from Neuron or SynapseAI memory. Long read has the peer RDMA-read each iov
 * instead, without a copy, so it is the only protocol that can carry a
 * transfer from several iovs that include such memory. A zero-byte transfer
 * copies nothing, so a packet protocol carries it.
 */
bool efa_proto_txe_needs_longread(struct efa_proto_ope *txe)
{
	return txe->total_len && txe->iov_count >= 2 &&
	       !efa_proto_txe_host_can_copy(txe);
}

/* Whether the host can copy from every iov of @txe. */
bool efa_proto_txe_host_can_copy(struct efa_proto_ope *txe)
{
	size_t i;

	for (i = 0; i < txe->iov_count; i++)
		if (txe->desc[i] && !efa_mr_host_can_copy_from(txe->desc[i]))
			return false;

	return true;
}

/*
 * Whether every iov is registered, as a protocol whose REQ describes every iov
 * for the peer to read requires.
 */
bool efa_proto_txe_iovs_registered(struct efa_proto_ope *txe)
{
	size_t i;

	for (i = 0; i < txe->iov_count; i++)
		if (!txe->desc[i])
			return false;

	return true;
}

int efa_proto_select_send_protocol(struct efa_proto_ep *ep,
				       struct efa_proto_peer *peer,
				       const struct fi_msg *msg, uint32_t op,
				       uint64_t flags, struct efa_proto_ope *txe,
				       struct efa_proto_iface **proto)
{
	struct efa_proto_iface *selected_proto;
	int req_pkt_type, hmem_iface, err;
	size_t i;
	bool use_p2p, needs_longread, mr_attempted = false;
	uint16_t header_flags = 0;
	uint64_t effective_flags, mr_access_flags;

	/*
	 * efa_proto_msg_generic_send() sends a peer that only accepts headerless
	 * packets straight to the zero-copy protocol, so every protocol
	 * considered here writes a REQ header.
	 */
	assert(!efa_proto_peer_expects_zero_hdr_data_transfer(peer));

	/*
	 * Resolve the endpoint's tx_op_flags now: an endpoint-level
	 * FI_DELIVERY_COMPLETE must steer protocol selection just as a
	 * per-operation flag does.
	 */
	effective_flags = efa_proto_msg_get_tx_flags(ep, flags);

	efa_proto_txe_init_buffers(ep, msg, txe);

	/* can_use_protocol() reads the peer off the txe, before txe_fill runs. */
	txe->peer = peer;

	/*
	 * The predicates need the effective flags: the runt read protocol has no
	 * delivery complete REQ variant, so it has to rule out a
	 * FI_DELIVERY_COMPLETE send. efa_proto_txe_construct_common() assigns the
	 * same value again later, from the same helper.
	 */
	txe->fi_flags = effective_flags;

	hmem_iface = (msg->desc && msg->desc[0]) ?
			((struct efa_mr *) msg->desc[0])->iface :
			FI_HMEM_SYSTEM;

	/*
	 * The read based protocols can only be used when the device can access
	 * the source buffer directly, so resolve p2p availability once here
	 * instead of in each predicate. A negative return means the transfer
	 * cannot be performed at all.
	 */
	err = efa_proto_ep_use_p2p_for_iovs(ep, txe->desc, txe->iov_count);
	if (err < 0)
		return err;
	use_p2p = err;
	mr_access_flags = FI_SEND | (use_p2p ? FI_REMOTE_READ : 0);

	/* Synapse AI only supports long read */
	if (hmem_iface == FI_HMEM_SYNAPSEAI) {
		if (efa_is_cache_available(efa_proto_ep_proto_domain(ep)))
			efa_proto_ope_try_fill_desc(txe, 0, mr_access_flags);

		*proto = &efa_proto_longread;
		txe->proto = &efa_proto_longread;
		txe->req_pkt_type = efa_proto_req_pkt_type(
			&efa_proto_longread, op, effective_flags, peer);
		return FI_SUCCESS;
	}

	header_flags = efa_proto_req_header_flags(peer, effective_flags);
	needs_longread = efa_proto_txe_needs_longread(txe);

	for (i = 0; i < efa_proto_send_protocol_count; ++i) {
		selected_proto = efa_proto_ifaces[i];

		if (needs_longread && selected_proto != &efa_proto_longread)
			continue;

		req_pkt_type = efa_proto_req_pkt_type(
			selected_proto, op, effective_flags, peer);

		/* If a protocol can benefit from memory registration, attempt
		 * to register the memory.
		 *
		 * Ask for FI_REMOTE_READ whenever p2p is available, because
		 * read based protocols require it.
		 *
		 * TODO: Move efa_proto_ope_try_fill_desc to efa_proto_iface.c
		 */
		if (!mr_attempted && selected_proto->wants_mr) {

			if (efa_is_cache_available(efa_proto_ep_proto_domain(ep)))
				efa_proto_ope_try_fill_desc(txe, 0, mr_access_flags);
			mr_attempted = true;
		}

		if (selected_proto->can_use_protocol(selected_proto, txe,
						     req_pkt_type,
						     header_flags, hmem_iface,
						     use_p2p)) {
			*proto = selected_proto;
			txe->proto = selected_proto;
			txe->req_pkt_type = req_pkt_type;
			EFA_DBG(FI_LOG_EP_DATA,
				"Selected the %s protocol for a %zu byte send\n",
				selected_proto->name, txe->total_len);
			return FI_SUCCESS;
		}
	}

	/*
	 * No protocol matched, so release any MRs that were registered
	 */
	if (mr_attempted)
		efa_proto_ope_close_mrs(txe);

	*proto = NULL;

	/*
	 * A protocol that depends on the peer's capabilities, such as RDMA read,
	 * cannot be chosen before the peer's handshake. When it is the only one
	 * that fits, ask for the handshake and let the caller retry rather than
	 * fail a send the peer may well support.
	 */
	if (efa_proto_ep_peer_needs_handshake(ep, peer)) {
		err = efa_proto_ep_trigger_handshake(ep, peer);
		EFA_DBG(FI_LOG_EP_DATA,
			"No send protocol fits a %" PRIu64 " byte send before the peer's handshake; waiting for it\n",
			txe->total_len);
		return err ? err : -FI_EAGAIN;
	}

	EFA_WARN(FI_LOG_EP_DATA,
		 "No send protocol can carry a %" PRIu64 " byte op %u send (flags 0x%" PRIx64 ", iface %d, p2p %d)\n",
		 txe->total_len, op, effective_flags, hmem_iface, use_p2p);
	return -FI_EOPNOTSUPP;
}

/* Utility funcions */

/**
 * @brief Split a transfer's REQ data into near-equal packets of at most
 *        max_data_size bytes.
 *
 * The data is cut into near-equal pieces rounded down to the memory alignment,
 * because the device handles similarly sized sends best. Leftover bytes go on
 * the last packet, or on one extra packet if they do not fit.
 *
 * @return 0 on success, -FI_EAGAIN when not enough TX packets are free
 */
ssize_t efa_proto_split_req_data(struct efa_proto_ep *ep,
				     struct efa_proto_ope *txe,
				     size_t total_data_size,
				     size_t max_data_size,
				     size_t *pkt_entry_cnt,
				     size_t *pkt_entry_data_size_vec)
{
	size_t i, cnt, max_cnt, data_size, full_cnt, remainder;
	size_t memory_alignment;
	enum fi_hmem_iface hmem_iface;

	assert(total_data_size);
	assert(max_data_size);

	max_cnt = MIN(efa_proto_ep_get_available_tx_pkts(ep),
		      efa_base_ep_get_tx_pool_size(&ep->base_ep));

	hmem_iface = txe->desc[0] ? ((struct efa_mr *) txe->desc[0])->iface :
			       FI_HMEM_SYSTEM;
	memory_alignment = efa_proto_ep_get_memory_alignment(ep, hmem_iface);

	cnt = (total_data_size - 1) / max_data_size + 1;
	data_size = (total_data_size - 1) / cnt + 1;
	/* A single packet may be smaller than the memory alignment. */
	if (cnt > 1)
		data_size &= ~(memory_alignment - 1);
	assert(data_size);

	full_cnt = total_data_size / data_size;
	remainder = total_data_size - full_cnt * data_size;
	cnt = full_cnt + (data_size + remainder > max_data_size ? 1 : 0);

	if (cnt > max_cnt)
		return -FI_EAGAIN;

	assert(full_cnt > 0);
	for (i = 0; i < full_cnt; ++i)
		pkt_entry_data_size_vec[i] = data_size;

	if (cnt == full_cnt)
		pkt_entry_data_size_vec[full_cnt - 1] += remainder;
	else
		pkt_entry_data_size_vec[full_cnt] = remainder;

	*pkt_entry_cnt = cnt;
	return FI_SUCCESS;
}

void efa_proto_txe_fill(struct efa_proto_ope *txe, struct efa_proto_ep *ep,
			    struct efa_proto_peer *peer, const struct fi_msg *msg,
			    uint32_t op, uint64_t tag, uint64_t flags,
			    uint32_t internal_flags, struct efa_proto_iface *proto)
{
	/* efa_proto_txe_init_buffers() already filled the buffers */
	assert(txe->proto == proto);
	proto->fill_txe(txe, ep, peer, msg, op, flags, internal_flags);

	if (op == ofi_op_tagged) {
		txe->cq_entry.tag = tag;
		txe->tag = tag;
	}
}

void efa_proto_select_emulated_write_protocol(struct efa_proto_ep *ep,
						  struct efa_proto_peer *peer,
						  struct efa_proto_ope *txe,
						  bool use_p2p,
						  struct efa_proto_iface **proto)
{
	struct efa_proto_iface *selected_proto;
	uint16_t header_flags;
	int req_pkt_type, hmem_iface, i;
	bool mr_attempted = false, needs_longread;

	hmem_iface = txe->desc[0] ?
			((struct efa_mr *) txe->desc[0])->iface :
			FI_HMEM_SYSTEM;

	header_flags = efa_proto_req_header_flags(peer, txe->fi_flags);

	needs_longread = efa_proto_txe_needs_longread(txe);

	for (i = 0; i < ARRAY_SIZE(efa_proto_emulated_write_protocols); ++i) {
		selected_proto = efa_proto_emulated_write_protocols[i];

		if (needs_longread &&
		    selected_proto != &efa_proto_longread_write)
			continue;

		req_pkt_type = efa_proto_req_pkt_type(
			selected_proto, txe->op, txe->fi_flags, peer);

		/*
		 * Register the source buffer for a protocol that benefits from
		 * it, asking for FI_REMOTE_READ when p2p is available because
		 * the read based protocols require it.
		 */
		if (!mr_attempted && selected_proto->wants_mr) {
			uint64_t access = FI_SEND |
					  (use_p2p ? FI_REMOTE_READ : 0);

			if (efa_is_cache_available(efa_proto_ep_proto_domain(ep)))
				efa_proto_ope_try_fill_desc(txe, 0, access);
			mr_attempted = true;
		}

		if (selected_proto->can_use_protocol(selected_proto, txe,
						     req_pkt_type,
						     header_flags, hmem_iface,
						     use_p2p)) {
			*proto = selected_proto;
			txe->proto = selected_proto;
			txe->req_pkt_type = req_pkt_type;
			EFA_DBG(FI_LOG_EP_DATA,
				"Selected the %s protocol for a %" PRIu64 " byte write\n",
				selected_proto->name, txe->total_len);
			return;
		}
	}

	/*
	 * No emulated write protocol matched, as for a write that only long read
	 * write can carry to a peer without RDMA read; the caller reports an
	 * error.
	 */
	EFA_WARN(FI_LOG_EP_DATA,
		 "No emulated write protocol can carry a %" PRIu64 " byte write\n",
		 txe->total_len);
	*proto = NULL;
}

void efa_proto_select_emulated_read_protocol(struct efa_proto_ep *ep,
						 struct efa_proto_peer *peer,
						 struct efa_proto_ope *txe,
						 struct efa_proto_iface **proto)
{
	struct efa_proto_iface *selected_proto;
	uint16_t header_flags;
	int req_pkt_type, hmem_iface, i;

	hmem_iface = txe->desc[0] ?
			((struct efa_mr *) txe->desc[0])->iface :
			FI_HMEM_SYSTEM;

	header_flags = efa_proto_req_header_flags(peer, txe->fi_flags);

	for (i = 0; i < ARRAY_SIZE(efa_proto_emulated_read_protocols); ++i) {
		selected_proto = efa_proto_emulated_read_protocols[i];

		req_pkt_type = efa_proto_req_pkt_type(
			selected_proto, txe->op, txe->fi_flags, peer);

		if (selected_proto->can_use_protocol(selected_proto, txe,
						     req_pkt_type,
						     header_flags, hmem_iface,
						     false /* use_p2p */)) {
			*proto = selected_proto;
			txe->proto = selected_proto;
			txe->req_pkt_type = req_pkt_type;
			EFA_DBG(FI_LOG_EP_DATA,
				"Selected the %s protocol for a %" PRIu64 " byte read\n",
				selected_proto->name, txe->total_len);
			return;
		}
	}

	/*
	 * No emulated read protocol matched. This is not expected; the caller
	 * asserts that a protocol was selected.
	 */
	EFA_WARN(FI_LOG_EP_DATA,
		 "No emulated read protocol can carry a %" PRIu64 " byte read\n",
		 txe->total_len);
	*proto = NULL;
}
