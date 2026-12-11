/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_PROTO_H
#define _EFA_PROTO_PROTO_H

#include "efa.h"
#include "efa_proto_pke_rtm.h"
#include "efa_proto_pke_utils.h"
#include "efa_proto_pkt_type.h"

/**
 * @brief Handler of a received packet that names an ope by its id.
 *
 * Releases the packet.
 */
typedef void (*efa_proto_ope_pke_handler)(struct efa_proto_pke *pkt_entry,
					  struct efa_proto_ope *ope);

/**
 * @brief Interface for EFA proto protocols.
 *
 * Each protocol (eager, medium, long CTS, long read, runt read)
 * implements this interface to define how it handles TX and RX operations.
 *
 * The TX send path works as follows:
 *
 * 1. efa_proto_proto_select_send_protocol() iterates through the protocol
 *    registry (efa_proto_protocols[]) in priority order, calling
 *    can_use_protocol() on each. The first match is selected.
 *    Some fields (e.g. MR descriptor) are required by multiple protocols.
 *    Instead of repeating the calculations for those fields, some fields in
 *    txe are populated at this stage. The selected protocol's fill_txe()
 *    populates the remaining fields.
 *
 * 2. The selected protocol's construct_tx_pkes() builds the packet
 *    entries and stores them in ep->send_pkt_entry_vec.
 *
 * 3. efa_proto_msg_generic_send posts all packet entries via efa_proto_pke_sendv().
 *
 * 4. handle_tx_pkes_posted() is called for post-send bookkeeping.
 *
 * 5. When the device completes a send, the CQ handler invokes the
 *    per-packet callback (set in step 2) which handles completion
 *    logic, CQ reporting, and TXE/PKE release.
 *
 * Protocol priority is determined by position in efa_proto_protocols[].
 * Protocols are ordered from most restrictive (eager) to least
 * restrictive (long CTS) so the most efficient protocol is always
 * selected.
 */
struct efa_proto_protocol {
	/* Human readable protocol name, e.g. "eager". Used for tracing the
	 * outcome of protocol selection and in unit test assertions.
	 */
	char name[32];

	/* Bool set to true if this protocol benefits from the source buffer
	 * being registered */
	bool wants_mr;

	/* Inclusive message size window for each HMEM interface. */
	size_t min_size[OFI_HMEM_MAX];
	size_t max_size[OFI_HMEM_MAX];

	/* Optional provider arguments that override the message size window. */
	const char *min_param_name;
	const char *max_param_name;

	/*
	* Use the target interface's bounds profile when P2P is available,
	* otherwise, use the target hmem iface's min/max settings.
	*/
	bool (*set_bounds)(struct efa_proto_protocol *proto,
			   enum fi_hmem_iface target_iface,
			   enum fi_hmem_iface bounds_profile_iface);

	/* Fatal errors can release the TXE after all of its WRs drain. */
	bool release_txe_on_error;

	/* The type of ope that receives the data: EFA_PROTO_RXE for a message
	 * or write protocol, EFA_PROTO_TXE for an emulated read. 0 if no ope
	 * of this protocol receives data.
	 */
	enum efa_proto_ope_type receiver_type;

	/* TX path handlers */

	/* This function determines whether the protocol can be used for a given
	 * TX operation. use_p2p reports whether peer-to-peer access is
	 * available; the read based protocols need it.
	 */
	bool (*can_use_protocol)(struct efa_proto_protocol *proto,
				 struct efa_proto_ope *txe,
				 int req_pkt_type, uint16_t header_flags,
				 int iface, bool use_p2p);

	/* This function fills a txe after this protocol is chosen for it. The
	 * txe's buffers are already filled. It sets the txe's type and the
	 * fields every txe has through efa_proto_txe_construct_common(), and
	 * the fields only this protocol's txe has. An RMA reposted after the
	 * handshake, and a message that switches to zero copy then, take their
	 * protocol in place and do not come through here.
	 */
	void (*fill_txe)(struct efa_proto_ope *txe, struct efa_proto_ep *ep,
			 struct efa_proto_peer *peer, const struct fi_msg *msg,
			 uint32_t op, uint64_t fi_flags,
			 uint32_t internal_flags);

	/* This function will allocate the pkes that need to be sent for a given
	 * TX operation. At the end of this function, ep->send_pkt_entry_vec
	 * will be correctly populated with the all of the pkes that need to be
	 * sent including copying the application data into the pke buffer if
	 * necessary. Each pke will have an appropriate callback function set to
	 * handle the TX completion of that pke.
	 *
	 * The txe describes the operation in full, so it is the only input a
	 * protocol needs; the repost path has nothing else to offer.
	 *
	 * construct_tx_pkes() must be idempotent. This function can run more than
	 * once for the same operation if the txe gets queued in the ep->ope_queued_list.
	 *
	 * pke_send_flags is an output: the flags to pass to
	 * efa_proto_pke_sendv() when posting the packets (currently either 0 or
	 * FI_MORE). A protocol sets FI_MORE only when it honors the caller's
	 * FI_MORE request; multi-packet protocols leave it 0 so the doorbell is
	 * rung immediately.
	 */
	int (*construct_tx_pkes)(struct efa_proto_ep *ep,
				 struct efa_proto_ope *txe,
				 uint64_t *pke_send_flags);

	/* This function is called after all pkes are posted to the EFA device.
	 * It is useful for some protocols: e.g. to register the buffer after
	 * posting a Long CTS RTM pke or to update the number of in flight reads
	 * and read bytes
	 */
	void (*handle_tx_pkes_posted)(struct efa_proto_ep *ep,
				      struct efa_proto_ope *txe);

	/* RX path handler */
	efa_proto_pke_callback handle_unexp_pke_match;

	/* Handle a received packet that names a txe of this protocol by its
	 * id. NULL if no txe of this protocol takes such a packet.
	 */
	efa_proto_ope_pke_handler handle_txe_pke;

	/* Handle a received packet that names an rxe of this protocol by its
	 * id. NULL if no rxe of this protocol takes such a packet.
	 */
	efa_proto_ope_pke_handler handle_rxe_pke;

	/* Clears what only this protocol's rxe holds that its code reads
	 * before it sets it, when the rxe is allocated. NULL if there is
	 * nothing to clear.
	 */
	void (*init_rxe)(struct efa_proto_ope *rxe);

	/* Frees what only this protocol's rxe holds, when the rxe is
	 * released. NULL if it holds nothing to free.
	 */
	void (*release_rxe)(struct efa_proto_ope *rxe);

	/* Returns what only this protocol's txe holds of its peer, when the
	 * txe is released. NULL if it holds nothing of the peer.
	 */
	void (*release_txe)(struct efa_proto_ope *txe);

	/* Send the next batch of data for a flow-controlled transfer (long
	 * CTS) if its peer has granted more window, or return 0 if it has
	 * not. Called from the progress engine for an ope on
	 * ep->ope_longcts_send_list, so every protocol whose ope can go on
	 * that list must set it.
	 */
	ssize_t (*post_continuation)(struct efa_proto_ope *ope);

	/* TX utitlities */
	int req_pkt_type;
	int req_pkt_type_tagged;
	int req_pkt_type_dc;
	int req_pkt_type_tagged_dc;
};

static inline bool efa_proto_txe_releases_on_error(const struct efa_proto_ope *txe)
{
	return txe->state == EFA_PROTO_OPE_ERR &&
	       txe->proto->release_txe_on_error &&
	       !(txe->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING);
}

/**
 * @brief Whether an ope receives its data
 */
static inline bool efa_proto_ope_has_receiver(const struct efa_proto_ope *ope)
{
	return ope->type == ope->proto->receiver_type;
}

#define EFA_PROTO_PROTOCOL_DEF(_name, ...) \
	struct efa_proto_protocol efa_proto_protocol_##_name = { \
		.name = #_name, \
		__VA_ARGS__ \
	}

size_t efa_proto_proto_max_eager_msg_size_with_largest_header(void);

void efa_proto_proto_define_bound_params(void);
void efa_proto_proto_init_bounds_for_iface(enum fi_hmem_iface target_iface, enum fi_hmem_iface bounds_profile_iface);
void efa_proto_proto_configure_force_send(const char *proto_name);

static inline bool efa_proto_proto_msg_size_in_bounds(const struct efa_proto_protocol *proto, enum fi_hmem_iface iface, size_t len)
{
	return len >= proto->min_size[iface] && len <= proto->max_size[iface];
}

/**
 * @brief Select the appropriate send protocol for a TX operation.
 *
 * Iterates through registered protocols in priority order and selects the
 * first one whose can_use_protocol() returns true. Each protocol predicate
 * enforces its own bounds along with its other eligibility requirements.
 *
 * It will also handle memory registration of user buffers. If read based
 * protocols are appropriate but MR fails, it will automatically switch to a
 * different protocol.
 *
 * FI_EFA_RDM_FORCE_SEND_PROTO widens the named protocol's size bounds and makes
 * it the only candidate. Its remaining eligibility checks still apply, and
 * selection fails rather than falling back when they are not satisfied.
 *
 * @param[in]  ep     Endpoint
 * @param[in]  peer   Peer to send to
 * @param[in]  msg    Message descriptor from application
 * @param[in]  op     Operation type (ofi_op_msg or ofi_op_tagged)
 * @param[in]  flags  Operation flags (FI_INJECT, FI_DELIVERY_COMPLETE, etc.)
 * @param[out] txe    Pre-allocated TXE, partially initialized on return
 * @param[out] proto  Selected protocol. Never NULL on success.
 * @return 0 on success, negative errno on failure. -FI_EOPNOTSUPP if no
 *         registered protocol can carry the operation.
 */
int efa_proto_proto_select_send_protocol(struct efa_proto_ep *ep,
				       struct efa_proto_peer *peer,
				       const struct fi_msg *msg, uint32_t op,
				       uint64_t flags, struct efa_proto_ope *txe,
				       struct efa_proto_protocol **proto);

/**
 * @brief Select the emulated write protocol for a one-sided write.
 *
 * Runs on an already-constructed txe (the write path builds it before the
 * handshake and the native RDMA write decision). Picks the first registered
 * write protocol that can carry the operation.
 *
 * @param[in]  ep    Endpoint
 * @param[in]  peer  Peer to write to
 * @param[in]  txe   Constructed TX entry for the write
 * @param[out] proto Selected protocol, or NULL if none matched
 */
void efa_proto_proto_select_emulated_write_protocol(struct efa_proto_ep *ep,
						  struct efa_proto_peer *peer,
						  struct efa_proto_ope *txe,
						  bool use_p2p,
						  struct efa_proto_protocol **proto);

/**
 * @brief Select the emulated read protocol for a one-sided read.
 *
 * Runs on an already-constructed txe (the read path builds it before the
 * handshake and the native RDMA read decision). Picks the first registered
 * read protocol that can carry the operation. No emulated read protocol
 * consumes use_p2p, so the selector passes it as false.
 *
 * @param[in]  ep    Endpoint
 * @param[in]  peer  Peer to read from
 * @param[in]  txe   Constructed TX entry for the read
 * @param[out] proto Selected protocol, or NULL if none matched
 */
void efa_proto_proto_select_emulated_read_protocol(struct efa_proto_ep *ep,
						 struct efa_proto_peer *peer,
						 struct efa_proto_ope *txe,
						 struct efa_proto_protocol **proto);

void efa_proto_proto_handle_receipt_recv(struct efa_proto_pke *pkt_entry);

void efa_proto_proto_handle_eor_recv(struct efa_proto_pke *pkt_entry);

void efa_proto_proto_handle_continuation(struct efa_proto_pke *pkt_entry,
					 struct efa_proto_ope *ope);

void efa_proto_proto_report_unexpected_pke(struct efa_proto_pke *pkt_entry,
					   struct efa_proto_ope *ope);

/* Utility funcions */

void efa_proto_proto_release_selection_mrs(struct efa_proto_ope *txe);

void efa_proto_proto_txe_init_buffers(struct efa_proto_ep *ep,
				    const struct fi_msg *msg,
				    struct efa_proto_ope *txe);

static inline void
efa_proto_proto_handle_tx_pkes_posted_no_op(struct efa_proto_ep *ep,
					  struct efa_proto_ope *txe)
{
	return;
};

/**
 * @brief The option headers a REQ packet for this operation will carry.
 *
 * Both REQ sizing and efa_proto_pke_init_req_hdr_common(), which writes the
 * headers, use these flags: a REQ carries the raw address header on the first
 * message to a peer, or the connid header once a handshake has said the peer
 * wants one - never both - plus the CQ data header when the operation carries
 * remote CQ data.
 *
 * @param[in] peer	peer the REQ is addressed to
 * @param[in] flags	effective operation flags, i.e. what txe->fi_flags holds
 */
static inline uint16_t
efa_proto_proto_req_header_flags(struct efa_proto_peer *peer, uint64_t flags)
{
	uint16_t header_flags = 0;

	if (efa_proto_peer_need_raw_addr_hdr(peer))
		header_flags |= EFA_PROTO_REQ_OPT_RAW_ADDR_HDR;
	else if (efa_proto_peer_need_connid(peer))
		header_flags |= EFA_PROTO_PKT_CONNID_HDR;

	if (flags & FI_REMOTE_CQ_DATA)
		header_flags |= EFA_PROTO_REQ_OPT_CQ_DATA_HDR;

	return header_flags;
}

/**
 * @brief How much application data one REQ packet can carry after its header.
 *
 * @param[in] ep		endpoint, for the MTU
 * @param[in] req_hdr_size	bytes the packet uses before its data: the REQ
 *				header plus anything a protocol places after it
 */
static inline size_t
efa_proto_proto_max_req_data_capacity(struct efa_proto_ep *ep, size_t req_hdr_size)
{
	assert(req_hdr_size < ep->mtu_size);
	return ep->mtu_size - req_hdr_size;
}

/**
 * @brief Pick the REQ packet type a protocol uses for an operation.
 *
 * The tagged and delivery-complete variants of a REQ packet type are laid out
 * at fixed offsets from the base type, so a protocol only records the base
 * types and derives the rest.
 *
 * @param[in] proto	protocol that will carry the operation
 * @param[in] op	operation type (ofi_op_msg or ofi_op_tagged)
 * @param[in] flags	effective operation flags, as returned by
 *			efa_proto_msg_get_tx_flags()
 * @param[in] peer	peer the operation is addressed to
 */
static inline int efa_proto_proto_req_pkt_type(struct efa_proto_protocol *proto,
					     uint32_t op, uint64_t flags,
					     struct efa_proto_peer *peer)
{
	bool tagged = (op == ofi_op_tagged);
	bool delivery_complete_requested;

	/*
	 * An injected send completes as soon as the buffer is reusable, so it
	 * cannot use the delivery complete variant.
	 */
	if (flags & FI_INJECT)
		delivery_complete_requested = false;
	else
		delivery_complete_requested = flags & FI_DELIVERY_COMPLETE;

	/*
	 * For performance consideration, this code assumes the tagged rtm
	 * packet type id is always the correspondent message rtm packet type
	 * id + 1, thus the assertions here.
	 */
	assert(!tagged || proto->req_pkt_type_tagged == proto->req_pkt_type + 1);
	assert(!tagged || proto->req_pkt_type_tagged_dc == proto->req_pkt_type_dc + 1);

	return delivery_complete_requested ? proto->req_pkt_type_dc + tagged :
					     proto->req_pkt_type + tagged;
}

static inline bool efa_proto_proto_get_tagged(struct efa_proto_ope *txe)
{
	return (txe->op == ofi_op_tagged);
}

static inline bool efa_proto_proto_get_dc(struct efa_proto_ope *txe,
					struct efa_proto_protocol *proto)
{
	return (txe->req_pkt_type == proto->req_pkt_type_dc ||
		txe->req_pkt_type == proto->req_pkt_type_tagged_dc);
}

static inline struct efa_proto_pke* efa_proto_proto_tx_pke_init_common(struct efa_proto_ope *txe, struct efa_proto_peer *peer) {
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_rtm_base_hdr *rtm_hdr;
	bool tagged;

	tagged = efa_proto_proto_get_tagged(txe);

	pkt_entry = efa_proto_pke_alloc(txe->ep, txe->ep->efa_tx_pkt_pool,
				      EFA_PROTO_PKE_FROM_EFA_TX_POOL);

	if (OFI_UNLIKELY(!pkt_entry))
		return NULL;

	efa_proto_pke_set_ope(pkt_entry, txe);
	pkt_entry->peer = peer;

	efa_proto_pke_init_req_hdr_common(pkt_entry, txe->req_pkt_type, txe);

	rtm_hdr = (struct efa_proto_rtm_base_hdr *) pkt_entry->wiredata;
	rtm_hdr->flags |= EFA_PROTO_REQ_MSG;
	rtm_hdr->msg_id = txe->msg_id;

	if (tagged) {
		rtm_hdr->flags |= EFA_PROTO_REQ_TAGGED;
		efa_proto_pke_set_rtm_tag(pkt_entry, txe->cq_entry.tag);
	}

	return pkt_entry;
}

ssize_t efa_proto_proto_split_req_data(struct efa_proto_ep *ep,
				     struct efa_proto_ope *txe,
				     size_t total_data_size,
				     size_t max_data_size,
				     size_t *pkt_entry_cnt,
				     size_t *pkt_entry_data_size_vec);

/**
 * @brief Initialize a TXE for use by the new protocol interface.
 *
 * Similar to efa_proto_txe_construct but does not set mr, desc, or
 * total_len since those are already populated by
 * efa_proto_proto_select_send_protocol.
 */
void efa_proto_proto_txe_fill(struct efa_proto_ope *txe, struct efa_proto_ep *ep,
			    struct efa_proto_peer *peer, const struct fi_msg *msg,
			    uint32_t op, uint64_t tag, uint64_t flags,
			    uint32_t internal_flags, struct efa_proto_protocol *proto);

#endif /* _EFA_PROTO_PROTO_H */
