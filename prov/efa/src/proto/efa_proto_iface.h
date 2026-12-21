/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_IFACE_H
#define _EFA_PROTO_IFACE_H

#include "efa.h"
#include "efa_proto_pke_rtm.h"
#include "efa_proto_pke_utils.h"
#include "efa_proto_pkt_type.h"
#include "efa_cacheline.h"

/**
 * @brief Interface for EFA proto protocols.
 *
 * Each protocol (eager, medium, long CTS, long read, runt read)
 * implements this interface to define how it handles TX and RX operations.
 *
 * The TX send path works as follows:
 *
 * 1. efa_proto_select_send_protocol() iterates through the protocol
 *    registry (efa_proto_ifaces[]) in priority order, calling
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
 * Protocol priority is determined by position in efa_proto_ifaces[].
 * Protocols are ordered from most restrictive (eager) to least
 * restrictive (long CTS) so the most efficient protocol is always
 * selected.
 */
struct efa_proto_iface {
	/* cache line 1 start */
	/* tx fast path fields */
	/* This function determines whether the protocol can be used for a given
	 * TX operation. use_p2p reports whether peer-to-peer access is
	 * available; the read based protocols need it.
	 */
	bool (*can_use_protocol)(struct efa_proto_iface *proto,
				 struct efa_proto_ope *txe,
				 int req_pkt_type, uint16_t header_flags,
				 int hmem_iface, bool use_p2p);

	/* TX utilities */
	int req_pkt_type;
	int req_pkt_type_dc;
	int req_pkt_type_tagged_dc;

	/* Bool set to true if this protocol benefits from the source buffer
	 * being registered */
	bool wants_mr;

	/* cache line 2 starts inside following struct */
	/* Inclusive message size window for each HMEM interface. */
	size_t min_size[OFI_HMEM_MAX];
	/* cache line 3 starts inside following struct */
	size_t max_size[OFI_HMEM_MAX];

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

	/* progress fast path fields */
	/* Called by efa_proto_txe_release(). Releases what only this
	 * protocol's txe holds. NULL if there is nothing to release.
	 */
	void (*release_txe)(struct efa_proto_ope *txe);

	/* Handle a received packet that names a txe of this protocol by its
	 * id. pkt_entry->ope is that txe. Releases the packet. NULL if no txe
	 * of this protocol takes such a packet.
	 */
	efa_proto_pke_callback handle_txe_pke;

	/* Send the next batch of data for a flow-controlled transfer (long
	 * CTS) if its peer has granted more window, or return 0 if it has
	 * not. Called from the progress engine for an ope on
	 * ep->ope_longcts_send_list, so every protocol whose ope can go on
	 * that list must set it.
	 */
	ssize_t (*post_continuation)(struct efa_proto_ope *ope);

	/* Handle a received packet that names an rxe of this protocol by its
	 * id. pkt_entry->ope is that rxe. Releases the packet. NULL if no rxe
	 * of this protocol takes such a packet.
	 */
	efa_proto_pke_callback handle_rxe_pke;

	/* cache line 4 start */
	efa_proto_pke_callback handle_unexp_pke_match;

	/* Called by efa_proto_ep_alloc_rxe(). Clears the fields only this
	 * protocol's rxe reads before it writes them. NULL if there are none.
	 */
	void (*init_rxe)(struct efa_proto_ope *rxe);

	/* Called by efa_proto_rxe_release_internal(). Releases what only
	 * this protocol's rxe holds. NULL if there is nothing to release.
	 */
	void (*release_rxe)(struct efa_proto_ope *rxe);

	/* Returns the reader of an rxe of this protocol. NULL if this
	 * protocol's rxe does not read its data from the sender.
	 */
	struct efa_proto_rxe_reader *(*rxe_reader)(struct efa_proto_ope *rxe);
	/* slow path fields */
	int req_pkt_type_tagged;

	/* Fatal errors can release the TXE after all of its WRs drain. */
	bool release_txe_on_error;

	/* cache line 5 starts inside following struct */
	/* Human readable protocol name, e.g. "eager". Used for tracing the
	 * outcome of protocol selection and in unit test assertions.
	 */
	char name[32];

	/* Optional provider arguments that override the message size window. */
	const char *min_param_name;
	const char *max_param_name;

	/*
	* Use the target interface's bounds profile when P2P is available,
	* otherwise, use the target hmem hmem_iface's min/max settings.
	*/
	bool (*set_bounds)(struct efa_proto_iface *proto,
			   enum fi_hmem_iface target_hmem_iface,
			   enum fi_hmem_iface bounds_profile_hmem_iface);
} __attribute__((aligned(EFA_CACHELINE_SIZE)));

static inline bool efa_proto_txe_releases_on_error(const struct efa_proto_ope *txe)
{
	return txe->state == EFA_PROTO_OPE_ERR &&
	       txe->proto->release_txe_on_error &&
	       !(txe->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING);
}

/**
 * @brief Whether an rxe's protocol reads its data from the sender
 */
static inline bool
efa_proto_rxe_reads_from_sender(const struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	return rxe->proto->rxe_reader != NULL;
}

/**
 * @brief The reader of an rxe that reads its data from the sender
 *
 * For code that only has the rxe, such as the read completion and the
 * queued read paths. The rxe's protocol returns it.
 */
static inline struct efa_proto_rxe_reader *
efa_proto_rxe_reader(struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	assert(rxe->proto->rxe_reader);
	return rxe->proto->rxe_reader(rxe);
}

/**
 * @brief The read message rxe of a long read or runt read message
 */
static inline struct efa_proto_rxe_read_msg *
efa_proto_rxe_read_msg(struct efa_proto_ope *rxe)
{
	assert(efa_proto_rxe_is_msg(rxe));
	assert(efa_proto_rxe_reads_from_sender(rxe));
	return (struct efa_proto_rxe_read_msg *) rxe;
}

#define EFA_PROTO_IFACE_DEF(_name, ...) \
	struct efa_proto_iface efa_proto_##_name = { \
		.name = #_name, \
		__VA_ARGS__ \
	}

size_t efa_proto_max_eager_msg_size_with_largest_header(void);

void efa_proto_define_bound_params(void);
void efa_proto_init_bounds_for_hmem_iface(enum fi_hmem_iface target_hmem_iface, enum fi_hmem_iface bounds_profile_hmem_iface);
void efa_proto_configure_force_send(const char *proto_name);

static inline bool efa_proto_msg_size_in_bounds(const struct efa_proto_iface *proto, enum fi_hmem_iface hmem_iface, size_t len)
{
	return len >= proto->min_size[hmem_iface] &&
	       len <= proto->max_size[hmem_iface];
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
int efa_proto_select_send_protocol(struct efa_proto_ep *ep,
				       struct efa_proto_peer *peer,
				       const struct fi_msg *msg, uint32_t op,
				       uint64_t flags, struct efa_proto_ope *txe,
				       struct efa_proto_iface **proto);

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
void efa_proto_select_emulated_write_protocol(struct efa_proto_ep *ep,
						  struct efa_proto_peer *peer,
						  struct efa_proto_ope *txe,
						  bool use_p2p,
						  struct efa_proto_iface **proto);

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
void efa_proto_select_emulated_read_protocol(struct efa_proto_ep *ep,
						 struct efa_proto_peer *peer,
						 struct efa_proto_ope *txe,
						 struct efa_proto_iface **proto);

void efa_proto_handle_receipt_recv(struct efa_proto_pke *pkt_entry);

void efa_proto_handle_eor_recv(struct efa_proto_pke *pkt_entry);

bool efa_proto_txe_needs_longread(struct efa_proto_ope *txe);

bool efa_proto_txe_host_can_copy(struct efa_proto_ope *txe);

bool efa_proto_txe_iovs_registered(struct efa_proto_ope *txe);

void efa_proto_handle_ope_pke(struct efa_proto_pke *pkt_entry,
			      struct efa_proto_ope *ope);

void efa_proto_report_unexpected_pke(struct efa_proto_pke *pkt_entry,
				     struct efa_proto_ope *ope);

/* Utility funcions */

void efa_proto_txe_init_buffers(struct efa_proto_ep *ep,
				    const struct fi_msg *msg,
				    struct efa_proto_ope *txe);

static inline void
efa_proto_handle_tx_pkes_posted_no_op(struct efa_proto_ep *ep,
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
efa_proto_req_header_flags(struct efa_proto_peer *peer, uint64_t flags)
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
efa_proto_max_req_data_capacity(struct efa_proto_ep *ep, size_t req_hdr_size)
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
static inline int efa_proto_req_pkt_type(struct efa_proto_iface *proto,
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

static inline bool efa_proto_get_tagged(struct efa_proto_ope *txe)
{
	return (txe->op == ofi_op_tagged);
}

static inline bool efa_proto_get_dc(struct efa_proto_ope *txe,
					struct efa_proto_iface *proto)
{
	return (txe->req_pkt_type == proto->req_pkt_type_dc ||
		txe->req_pkt_type == proto->req_pkt_type_tagged_dc);
}

static inline struct efa_proto_pke* efa_proto_tx_pke_init_common(struct efa_proto_ope *txe, struct efa_proto_peer *peer) {
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_rtm_base_hdr *rtm_hdr;
	bool tagged;

	tagged = efa_proto_get_tagged(txe);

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

ssize_t efa_proto_split_req_data(struct efa_proto_ep *ep,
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
 * efa_proto_select_send_protocol.
 */
void efa_proto_txe_fill(struct efa_proto_ope *txe, struct efa_proto_ep *ep,
			    struct efa_proto_peer *peer, const struct fi_msg *msg,
			    uint32_t op, uint64_t tag, uint64_t flags,
			    uint32_t internal_flags, struct efa_proto_iface *proto);

#endif /* _EFA_PROTO_IFACE_H */
