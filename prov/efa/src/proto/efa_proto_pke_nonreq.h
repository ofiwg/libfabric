/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_PKE_NONREQ_H
#define _EFA_PROTO_PKE_NONREQ_H

#include "efa_proto_ope.h"
#include "efa_proto_protocol.h"
#include "efa_proto_pke_utils.h"
#include "efa_errno.h"
#include "efa_cacheline.h"

struct efa_proto_ep;
struct efa_proto_peer;

/* HANDSHAKE packet related functions */
static inline
struct efa_proto_handshake_hdr *efa_proto_pke_get_handshake_hdr(struct efa_proto_pke *pke)
{
	return (struct efa_proto_handshake_hdr *)pke->wiredata;
}

static inline
struct efa_proto_handshake_opt_connid_hdr *efa_proto_pke_get_handshake_opt_connid_hdr(struct efa_proto_pke *pke)
{
	struct efa_proto_handshake_hdr *handshake_hdr;
	size_t base_hdr_size;

	handshake_hdr = (struct efa_proto_handshake_hdr *)pke->wiredata;
	assert(handshake_hdr->type == EFA_PROTO_HANDSHAKE_PKT);
	assert(handshake_hdr->flags & EFA_PROTO_PKT_CONNID_HDR);
	base_hdr_size = sizeof(struct efa_proto_handshake_hdr) +
			(handshake_hdr->nextra_p3 - 3) * sizeof(uint64_t);
	return (struct efa_proto_handshake_opt_connid_hdr *)((char *)pke->wiredata + base_hdr_size);
}

/**
 * @brief Return a pointer to the optional host id header in a handshake packet
 *
 * @param[in]	pkt_entry	A packet entry
 * @return	If the input has the optional host id header, return the pointer to
 *	host id value; otherwise, return NULL
 */
static inline
uint64_t *efa_proto_pke_get_handshake_opt_host_id_ptr(struct efa_proto_pke *pke)
{
	struct efa_proto_base_hdr *base_hdr = efa_proto_pke_get_base_hdr(pke);
	struct efa_proto_handshake_hdr *handshake_hdr;
	struct efa_proto_handshake_opt_host_id_hdr *handshake_opt_host_id_hdr;
	size_t offset = 0;

	if (base_hdr->type != EFA_PROTO_HANDSHAKE_PKT || !(base_hdr->flags & EFA_PROTO_HANDSHAKE_HOST_ID_HDR))
		return NULL;

	handshake_hdr = (struct efa_proto_handshake_hdr *)pke->wiredata;
	assert(handshake_hdr->type == EFA_PROTO_HANDSHAKE_PKT);

	offset += sizeof(struct efa_proto_handshake_hdr) +
		  (handshake_hdr->nextra_p3 - 3) * sizeof(uint64_t);

	assert(handshake_hdr->flags & EFA_PROTO_HANDSHAKE_HOST_ID_HDR);

	if (handshake_hdr->flags & EFA_PROTO_PKT_CONNID_HDR) {
		/* HOST_ID_HDR is always immediately after CONNID_HDR(if present) */
		offset += sizeof(struct efa_proto_handshake_opt_connid_hdr);
	}

	handshake_opt_host_id_hdr = (struct efa_proto_handshake_opt_host_id_hdr *)(pke->wiredata + offset);
	return &handshake_opt_host_id_hdr->host_id;
}

static inline
uint32_t efa_proto_pke_get_handshake_opt_device_version(struct efa_proto_pke *pke)
{
	struct efa_proto_handshake_hdr *handshake_hdr;
	struct efa_proto_handshake_opt_device_version_hdr *device_version_hdr;
	size_t offset;

	handshake_hdr = efa_proto_pke_get_handshake_hdr(pke);
	assert(handshake_hdr->type == EFA_PROTO_HANDSHAKE_PKT);
	assert(handshake_hdr->flags & EFA_PROTO_HANDSHAKE_DEVICE_VERSION_HDR);

	offset = sizeof (struct efa_proto_handshake_hdr)
		+ ((handshake_hdr->nextra_p3 - 3) * sizeof handshake_hdr->extra_info[0]);

	if (handshake_hdr->flags & EFA_PROTO_PKT_CONNID_HDR)
		offset += sizeof (struct efa_proto_handshake_opt_connid_hdr);
	if (handshake_hdr->flags & EFA_PROTO_HANDSHAKE_HOST_ID_HDR)
		offset += sizeof (struct efa_proto_handshake_opt_host_id_hdr);

	device_version_hdr = (struct efa_proto_handshake_opt_device_version_hdr *) (pke->wiredata + offset);

	return device_version_hdr->device_version;
}

static inline
struct efa_proto_handshake_opt_user_recv_qp_hdr *efa_proto_pke_get_handshake_opt_user_recv_qp_ptr(struct efa_proto_pke *pke)
{
	struct efa_proto_handshake_hdr *handshake_hdr;
	size_t offset;

	handshake_hdr = efa_proto_pke_get_handshake_hdr(pke);
	assert(handshake_hdr->type == EFA_PROTO_HANDSHAKE_PKT);
	assert(handshake_hdr->flags & EFA_PROTO_HANDSHAKE_USER_RECV_QP_HDR);

	offset = sizeof (struct efa_proto_handshake_hdr)
		+ ((handshake_hdr->nextra_p3 - 3) * sizeof handshake_hdr->extra_info[0]);

	if (handshake_hdr->flags & EFA_PROTO_PKT_CONNID_HDR)
		offset += sizeof (struct efa_proto_handshake_opt_connid_hdr);
	if (handshake_hdr->flags & EFA_PROTO_HANDSHAKE_HOST_ID_HDR)
		offset += sizeof (struct efa_proto_handshake_opt_host_id_hdr);
	if (handshake_hdr->flags & EFA_PROTO_HANDSHAKE_DEVICE_VERSION_HDR)
		offset += sizeof (struct efa_proto_handshake_opt_device_version_hdr);

	return (struct efa_proto_handshake_opt_user_recv_qp_hdr *) (pke->wiredata + offset);
}

/**
 * @brief Return a pointer to the optional HMEM capability header in a handshake packet
 *
 * @param[in]	pke	A packet entry containing a handshake packet
 * @return	Pointer to the hmem_cap_hdr within the packet wiredata
 */
static inline
struct efa_proto_handshake_opt_hmem_cap_hdr *efa_proto_pke_get_handshake_opt_hmem_cap_ptr(struct efa_proto_pke *pke)
{
	struct efa_proto_handshake_hdr *handshake_hdr;
	size_t offset;

	handshake_hdr = efa_proto_pke_get_handshake_hdr(pke);
	assert(handshake_hdr->type == EFA_PROTO_HANDSHAKE_PKT);
	assert(handshake_hdr->flags & EFA_PROTO_HANDSHAKE_HMEM_P2P_HDR);

	offset = sizeof(struct efa_proto_handshake_hdr)
		+ ((handshake_hdr->nextra_p3 - 3) * sizeof(handshake_hdr->extra_info[0]));

	if (handshake_hdr->flags & EFA_PROTO_PKT_CONNID_HDR)
		offset += sizeof(struct efa_proto_handshake_opt_connid_hdr);
	if (handshake_hdr->flags & EFA_PROTO_HANDSHAKE_HOST_ID_HDR)
		offset += sizeof(struct efa_proto_handshake_opt_host_id_hdr);
	if (handshake_hdr->flags & EFA_PROTO_HANDSHAKE_DEVICE_VERSION_HDR)
		offset += sizeof(struct efa_proto_handshake_opt_device_version_hdr);
	if (handshake_hdr->flags & EFA_PROTO_HANDSHAKE_USER_RECV_QP_HDR)
		offset += sizeof(struct efa_proto_handshake_opt_user_recv_qp_hdr);

	return (struct efa_proto_handshake_opt_hmem_cap_hdr *)(pke->wiredata + offset);
}

ssize_t efa_proto_pke_init_handshake(struct efa_proto_pke *pkt_entry,
				   struct efa_proto_peer *peer);

ssize_t efa_proto_pke_handle_handshake_send_completion(struct efa_proto_pke *pkt_entry);

void efa_proto_pke_handle_handshake_recv(struct efa_proto_pke *pkt_entry);

/* CTS packet related functions */
static inline
struct efa_proto_cts_hdr *efa_proto_pke_get_cts_hdr(struct efa_proto_pke *pke)
{
	return (struct efa_proto_cts_hdr *)pke->wiredata;
}

void efa_proto_pke_calc_cts_window_credits(struct efa_proto_peer *peer,
				     uint64_t size, int request,
				     int *window, int *credits);

ssize_t efa_proto_pke_init_cts(struct efa_proto_pke *pkt_entry,
			     struct efa_proto_ope *ope);

void efa_proto_pke_handle_cts_sent(struct efa_proto_pke *pkt_entry);

ssize_t efa_proto_pke_handle_cts_send_completion(struct efa_proto_pke *pkt_entry);
bool efa_proto_pke_drain_failed_cts_read(struct efa_proto_ope *txe);

static inline
struct efa_proto_ctsdata_hdr *efa_proto_pke_get_ctsdata_hdr(struct efa_proto_pke *pke)
{
	return (struct efa_proto_ctsdata_hdr *)pke->wiredata;
}

int efa_proto_pke_init_ctsdata(struct efa_proto_pke *pkt_entry,
			     struct efa_proto_ope *ope,
			     size_t data_offset,
			     int data_size);

void efa_proto_pke_proc_ctsdata(struct efa_proto_pke *pkt_entry,
			      struct efa_proto_ope *ope,
			      char *data,
			      size_t seg_offset,
			      size_t seg_size);


/* READRSP packet related functions */
static inline struct efa_proto_readrsp_hdr *efa_proto_pke_get_readrsp_hdr(struct efa_proto_pke *pke)
{
	return (struct efa_proto_readrsp_hdr *)pke->wiredata;
}

int efa_proto_pke_init_readrsp(struct efa_proto_pke *pkt_entry,
			     struct efa_proto_ope *txe);

void efa_proto_pke_handle_readrsp_sent(struct efa_proto_pke *pkt_entry);

ssize_t efa_proto_pke_handle_readrsp_send_completion(struct efa_proto_pke *pkt_entry);

void efa_proto_pke_handle_readrsp_recv(struct efa_proto_pke *pkt_entry);

/*
 *  RMA context packet, used to differentiate the normal RMA read, normal RMA
 *  write, and the RMA read in two-sided large message transfer
 *  Implementation of the function is in efa_proto_pke_type_misc.c
 */
struct efa_proto_rma_context_pkt {
	uint8_t type;
	uint8_t version;
	uint16_t flags;
	/* end of efa_proto_base_hdr */
	uint32_t context_type;

	/* Used by write context */
	void *local_buf;
	void *desc;
	uint64_t remote_buf;
	size_t remote_key;

	size_t seg_size;
};

EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_proto_rma_context_pkt, type, 0);
EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_proto_rma_context_pkt, context_type, 0);
EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_proto_rma_context_pkt, local_buf, 0);
EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_proto_rma_context_pkt, desc, 0);
EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_proto_rma_context_pkt, remote_buf, 0);
EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_proto_rma_context_pkt, remote_key, 0);
EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_proto_rma_context_pkt, seg_size, 0);

enum efa_proto_rma_context_pkt_type {
	EFA_PROTO_RDMA_READ_CONTEXT = 1,
	EFA_PROTO_RDMA_WRITE_CONTEXT,
};

void efa_proto_pke_init_write_context(struct efa_proto_pke *pkt_entry,
				    struct efa_proto_ope *txe, void *local_buf,
				    size_t seg_size, void *desc,
				    uint64_t remote_buf, size_t remote_key);

void efa_proto_pke_init_read_context(struct efa_proto_pke *pkt_entry,
				   struct efa_proto_ope *ope,
				   size_t seg_size);

ssize_t efa_proto_pke_handle_rma_completion(struct efa_proto_pke *pkt_entry);

/* EOR packet related functions */
static inline
struct efa_proto_eor_hdr *efa_proto_pke_get_eor_hdr(struct efa_proto_pke *pke)
{
	return (struct efa_proto_eor_hdr *)pke->wiredata;
}

int efa_proto_pke_init_eor(struct efa_proto_pke *pkt_entry,
			 struct efa_proto_ope *rxe);

ssize_t efa_proto_pke_handle_eor_send_completion(struct efa_proto_pke *pkt_entry);

/* Read NACK packet functions */

static inline
struct efa_proto_read_nack_hdr *efa_proto_pke_get_read_nack_hdr(struct efa_proto_pke *pke)
{
	return (struct efa_proto_read_nack_hdr *)pke->wiredata;
}

int efa_proto_pke_init_read_nack(struct efa_proto_pke *pkt_entry, struct efa_proto_ope *rxe);

ssize_t efa_proto_pke_handle_read_nack_send_completion(struct efa_proto_pke *pkt_entry);

void efa_proto_pke_handle_read_nack_recv(struct efa_proto_pke *pkt_entry);

/* PEER ERROR packet functions */

/**
 * @brief Whether a provider errno means the peer cleanly aborted an
 *        in-flight protocol step (e.g. closed an MR mid-protocol, tore
 *        down its endpoint, or destroyed its QP), as opposed to a genuine
 *        local/network fault the user must still see.
 *
 * Recognized statuses:
 *  - REMOTE_ERROR_BAD_ADDRESS (7): sender's MR invalid/deregistered
 *    under a receiver-initiated RDMA READ. The peer is still alive, so the
 *    receiver notifies it with a PEER_ERROR_PKT.
 *  - REMOTE_ERROR_ABORT (8): peer EP reset/torn down mid-protocol.
 *  - REMOTE_ERROR_BAD_DEST_QPN (9): peer QP destroyed mid-protocol.
 *
 * For ABORT and BAD_DEST_QPN the peer is gone, so the receiver only marks
 * its rxe peer-aborted locally (a clean FI_ECANCELED /
 * FI_EFA_ERR_PEER_ABORTED); no PEER_ERROR_PKT is emitted back --
 * efa_proto_rxe_emit_peer_error() gates emission on BAD_ADDRESS.
 */
static inline bool efa_proto_prov_errno_is_peer_abort(int prov_errno)
{
	return prov_errno == EFA_IO_COMP_STATUS_REMOTE_ERROR_BAD_ADDRESS ||
	       prov_errno == EFA_IO_COMP_STATUS_REMOTE_ERROR_ABORT ||
	       prov_errno == EFA_IO_COMP_STATUS_REMOTE_ERROR_BAD_DEST_QPN;
}

/**
 * @brief Whether the failing packet is a receiver-initiated RDMA READ
 *        context (an RDMA READ posted by an rxe for LONGREAD/RUNTREAD).
 *
 * Checks both rxe ownership and RDMA-READ context type; the ope->type
 * check is required because a one-sided fi_read txe also posts an
 * RDMA-READ context packet.
 */
static inline bool efa_proto_pkt_is_rxe_remote_read(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_rma_context_pkt *ctx_pkt;

	if (!pkt_entry->ope || pkt_entry->ope->type != EFA_PROTO_RXE)
		return false;

	if (efa_proto_pkt_type_of(pkt_entry) != EFA_PROTO_RMA_CONTEXT_PKT)
		return false;

	ctx_pkt = (struct efa_proto_rma_context_pkt *)pkt_entry->wiredata;
	return ctx_pkt->context_type == EFA_PROTO_RDMA_READ_CONTEXT;
}

/**
 * @brief Get the PEER_ERROR header pointer of a packet entry's wiredata
 *
 * @param[in] pke	packet entry whose wiredata holds a PEER_ERROR packet
 * @return		typed pointer into pke->wiredata
 */
static inline
struct efa_proto_peer_error_hdr *efa_proto_pke_get_peer_error_hdr(struct efa_proto_pke *pke)
{
	return (struct efa_proto_peer_error_hdr *)pke->wiredata;
}

int efa_proto_pke_init_peer_error(struct efa_proto_pke *pkt_entry,
				uint32_t msg_id, uint32_t op_id,
				uint32_t emitter_ope_type, int prov_errno,
				uint32_t connid);

int efa_proto_pke_init_peer_error_for_ope(struct efa_proto_pke *pkt_entry,
					struct efa_proto_ope *ope);

ssize_t efa_proto_pke_handle_peer_error_send_completion(struct efa_proto_pke *pkt_entry);

void efa_proto_pke_handle_peer_error_recv(struct efa_proto_pke *pkt_entry);

/* ATOMRSP packet related functions */
static inline struct efa_proto_atomrsp_hdr *efa_proto_pke_get_atomrsp_hdr(struct efa_proto_pke *pke)
{
	return (struct efa_proto_atomrsp_hdr *)pke->wiredata;
}

int efa_proto_pke_init_atomrsp(struct efa_proto_pke *pkt_entry, struct efa_proto_ope *rxe);

ssize_t efa_proto_pke_handle_atomrsp_send_completion(struct efa_proto_pke *pkt_entry);

void efa_proto_pke_handle_atomrsp_recv(struct efa_proto_pke *pkt_entry);

/* RECEIPT packet related functions */
static inline
struct efa_proto_receipt_hdr *efa_proto_pke_get_receipt_hdr(struct efa_proto_pke *pke)
{
	return (struct efa_proto_receipt_hdr *)pke->wiredata;
}

int efa_proto_pke_init_receipt(struct efa_proto_pke *pkt_entry, struct efa_proto_ope *rxe);

ssize_t efa_proto_pke_handle_receipt_send_completion(struct efa_proto_pke *pkt_entry);

#endif
