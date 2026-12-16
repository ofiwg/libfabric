/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All
 * rights reserved. */

#include "efa_proto_atomic.h"
#include "efa_proto_ep.h"
#include "efa_proto_ope.h"
#include "efa_proto_peer.h"
#include "efa_proto_pke_rta.h"
#include "efa_proto_iface.h"
#include "efa_hmem.h"
#include "efa_proto_pke_nonreq.h"
#include <ofi_proto.h>
#include <rdma/fi_errno.h>
#include <stdint.h>

/*
 * List of packet types used by this protocol
 *
 * EFA_PROTO_WRITE_RTA_PKT
 * EFA_PROTO_DC_WRITE_RTA_PKT
 *
 * For FI_DELIVERY_COMPLETE - shared with other protocols
 * EFA_PROTO_RECEIPT_PKT
 */

/**
 * @brief select the request packet type of an atomic TXE
 *
 * FI_DELIVERY_COMPLETE takes precedence over FI_INJECT: inject only
 * controls source-buffer reuse, while delivery complete controls when the
 * outcome is reported.
 */
static int efa_proto_atomic_req_pkt_type(struct efa_proto_ope *txe){
	const struct efa_proto_atomic_rta *rta =
		efa_proto_atomic_txe(txe)->atomic_rta;
	return (txe->fi_flags & FI_DELIVERY_COMPLETE) ? rta->req_pkt_type_dc :
							rta->req_pkt_type;
}

/**
 * @brief handle the send completion of a WRITE_RTA or DC_WRITE_RTA packet
 *
 * @param[in,out]	pkt_entry	request packet entry
 * @returns		FI_SUCCESS
 */
static ssize_t efa_proto_atomic_write_handle_send_completion(struct efa_proto_pke *pkt_entry){
	struct efa_proto_ope *txe = pkt_entry->ope;

	if (txe->internal_flags & EFA_PROTO_TXE_DELIVERY_COMPLETE_REQUESTED) {
		/* RECEIPT reports completion. Send completion gates TXE
		 * release. */
		if (efa_proto_txe_with_remote_ack_ready_for_release(txe))
			efa_proto_txe_release(txe);
	} else {
		efa_proto_ope_handle_send_completed(txe);
	}

	efa_proto_pke_release_tx(pkt_entry);
	return FI_SUCCESS;
}

static int efa_proto_atomic_write_get_req_data_size(struct efa_proto_ope *txe, size_t *data_size) {
	*data_size = txe->total_len;
	return FI_SUCCESS;
}

static ssize_t efa_proto_atomic_write_init_req_pke(struct efa_proto_pke *pkt_entry,
					struct efa_proto_ope *txe){
	if (txe->req_pkt_type == EFA_PROTO_DC_WRITE_RTA_PKT)
		return efa_proto_pke_init_dc_write_rta(pkt_entry, txe);

	assert(txe->req_pkt_type == EFA_PROTO_WRITE_RTA_PKT);
	return efa_proto_pke_init_write_rta(pkt_entry, txe);
}

const struct efa_proto_atomic_rta efa_proto_atomic_write_rta = {
	.req_pkt_type = EFA_PROTO_WRITE_RTA_PKT,
	.req_pkt_type_dc = EFA_PROTO_DC_WRITE_RTA_PKT,
	.get_req_data_size = &efa_proto_atomic_write_get_req_data_size,
	.init_req_pke = &efa_proto_atomic_write_init_req_pke,
	.handle_send_completion =
		&efa_proto_atomic_write_handle_send_completion,
};

static ssize_t efa_proto_atomic_response_handle_send_completion(
	struct efa_proto_pke *pkt_entry) {
	struct efa_proto_ope *txe = pkt_entry->ope;
	bool release_txe;

	release_txe = efa_proto_txe_with_remote_ack_ready_for_release(txe);
	efa_proto_pke_release_tx(pkt_entry);
	if (release_txe)
		efa_proto_txe_release(txe);
	return FI_SUCCESS;
}

static int efa_proto_atomic_fetch_get_req_data_size(
	struct efa_proto_ope *txe, size_t *data_size) {
	*data_size = txe->total_len;
	return FI_SUCCESS;
}

static ssize_t efa_proto_atomic_fetch_init_req_pke(
	struct efa_proto_pke *pkt_entry, struct efa_proto_ope *txe) {
	return efa_proto_pke_init_fetch_rta(pkt_entry, txe);
}

const struct efa_proto_atomic_rta efa_proto_atomic_fetch_rta = {
	.req_pkt_type = EFA_PROTO_FETCH_RTA_PKT,
	.req_pkt_type_dc = EFA_PROTO_FETCH_RTA_PKT,
	.get_req_data_size = &efa_proto_atomic_fetch_get_req_data_size,
	.init_req_pke = &efa_proto_atomic_fetch_init_req_pke,
	.handle_send_completion = &efa_proto_atomic_response_handle_send_completion,
};

static int efa_proto_atomic_iov_size(
	const struct iovec *iov, size_t iov_count, size_t *size) {
	size_t i;

	*size = 0;
	for (i = 0; i < iov_count; i++) {
		if (iov[i].iov_len > SIZE_MAX - *size)
			return -FI_EMSGSIZE;
		*size += iov[i].iov_len;
	}
	return FI_SUCCESS;
}

static int efa_proto_atomic_compare_get_req_data_size(
	struct efa_proto_ope *txe, size_t *data_size) {
	struct efa_proto_atomic_ex *atomic_ex =
		&efa_proto_atomic_txe(txe)->atomic_ex;
	size_t compare_size;
	int err;

	err = efa_proto_atomic_iov_size(
		atomic_ex->comp_iov, atomic_ex->comp_iov_count, &compare_size);
	if (err)
		return err;
	if (compare_size != txe->total_len)
		return -FI_EINVAL;
	if (compare_size > SIZE_MAX - txe->total_len)
		return -FI_EMSGSIZE;
	*data_size = txe->total_len + compare_size;
	return FI_SUCCESS;
}

static ssize_t efa_proto_atomic_compare_init_req_pke(
	struct efa_proto_pke *pkt_entry, struct efa_proto_ope *txe) {
	return efa_proto_pke_init_compare_rta(pkt_entry, txe);
}

const struct efa_proto_atomic_rta efa_proto_atomic_compare_rta = {
	.req_pkt_type = EFA_PROTO_COMPARE_RTA_PKT,
	.req_pkt_type_dc = EFA_PROTO_COMPARE_RTA_PKT,
	.get_req_data_size = &efa_proto_atomic_compare_get_req_data_size,
	.init_req_pke = &efa_proto_atomic_compare_init_req_pke,
	.handle_send_completion = &efa_proto_atomic_response_handle_send_completion,
};

const struct efa_proto_atomic_rta *efa_proto_atomic_select_rta(uint32_t op) {
	switch (op) {
	case ofi_op_atomic:
		return &efa_proto_atomic_write_rta;
	case ofi_op_atomic_fetch:
		return &efa_proto_atomic_fetch_rta;
	case ofi_op_atomic_compare:
		return &efa_proto_atomic_compare_rta;
	default:
		return NULL;
	}
}

/**
 * @brief construct the single request PKE of an atomic TXE
 *
 * The whole operand must fit in one packet. On failure, only the PKE
 * allocated here is released; the caller still owns the TXE.
 *
 * @param[in,out]	txe	atomic TXE with req_pkt_type selected
 * @returns
 * 0 on success, with the PKE in ep->send_pkt_entry_vec[0]
 * -FI_EMSGSIZE if the operand does not fit in one packet
 * -FI_EAGAIN if no TX packet is available
 * other negative libfabric error code if the PKE initialization fails
 */
static ssize_t efa_proto_atomic_construct_tx_pke(struct efa_proto_ope *txe){
	EFA_PROTO_ATOMIC_TXE *atomic_txe = efa_proto_atomic_txe(txe);
	const struct efa_proto_atomic_rta *atomic_rta =
		atomic_txe->atomic_rta;
	struct efa_proto_ep *ep = txe->ep;
	struct efa_proto_pke *pkt_entry;
	size_t max_payload;
	size_t req_data_size;
	ssize_t err;

	assert(atomic_rta->get_req_data_size);
	assert(atomic_rta->init_req_pke);
	assert(atomic_rta->handle_send_completion);

	err = atomic_rta->get_req_data_size(txe, &req_data_size);
	if (OFI_UNLIKELY(err)) {
		EFA_WARN(FI_LOG_EP_DATA,
			 "atomic op %u: cannot get the request data size: %s\n",
			 txe->op, fi_strerror((int) -err));
		return err;
	}
	max_payload = efa_proto_max_req_data_capacity(
		ep, efa_proto_pkt_type_get_req_hdr_size(
			    txe->req_pkt_type,
			    efa_proto_req_header_flags(txe->peer, txe->fi_flags),
			    atomic_txe->rma_txe.rma.rma_iov_count));
	if (OFI_UNLIKELY(req_data_size > max_payload)) {
		EFA_WARN(FI_LOG_EP_DATA,
			 "atomic op %u: request data size %zu exceeds the %zu bytes one pkt type %u can carry\n",
			 txe->op, req_data_size, max_payload, txe->req_pkt_type);
		return -FI_EMSGSIZE;
	}
	if (txe->op != ofi_op_atomic &&
	    OFI_UNLIKELY(txe->total_len > ep->mtu_size - sizeof(struct efa_proto_atomrsp_hdr))) {
		EFA_WARN(FI_LOG_EP_DATA,
			 "atomic op %u: response size %" PRIu64 " exceeds what one ATOMRSP can carry\n",
			 txe->op, txe->total_len);
		return -FI_EMSGSIZE;
	}

	if (efa_proto_ep_get_available_tx_pkts(ep) == 0)
		return -FI_EAGAIN;

	pkt_entry = efa_proto_pke_alloc(ep, ep->efa_tx_pkt_pool,
				      EFA_PROTO_PKE_FROM_EFA_TX_POOL);
	if (OFI_UNLIKELY(!pkt_entry))
		return -FI_EAGAIN;

	err = atomic_rta->init_req_pke(pkt_entry, txe);
	if (OFI_UNLIKELY(err)) {
		efa_proto_pke_release_tx(pkt_entry);
		return err;
	}

	/* Install the callback before posting: the completion may arrive at any
	 * time after. */
	pkt_entry->handle_pke = atomic_rta->handle_send_completion;
	ep->send_pkt_entry_vec[0] = pkt_entry;
	ep->send_pkt_entry_vec_size = 1;
	return FI_SUCCESS;
}

/**
 * @brief Copy an ATOMRSP's result to a fetch or compare atomic's buffer and
 * complete the atomic
 *
 * Reports any other packet type that names an atomic txe as an EQ error.
 */
static ssize_t efa_proto_atomic_handle_atomrsp(
	struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ope *txe = pkt_entry->ope;
	struct efa_proto_atomrsp_pkt *atomrsp_pkt;
	struct efa_proto_atomrsp_hdr *atomrsp_hdr;
	struct efa_proto_atomic_ex *atomic_ex;
	ssize_t ret;

	if (OFI_UNLIKELY(efa_proto_pke_get_base_hdr(pkt_entry)->type !=
			 EFA_PROTO_ATOMRSP_PKT)) {
		efa_proto_report_unexpected_pke(pkt_entry, txe);
		return 0;
	}

	atomrsp_pkt = (struct efa_proto_atomrsp_pkt *)pkt_entry->wiredata;
	atomrsp_hdr = &atomrsp_pkt->hdr;
	atomic_ex = &efa_proto_atomic_txe(txe)->atomic_ex;

	if (pkt_entry->pkt_size - sizeof(*atomrsp_hdr) !=
		    atomrsp_hdr->seg_length ||
	    ofi_total_iov_len(atomic_ex->resp_iov,
			      atomic_ex->resp_iov_count) !=
		    atomrsp_hdr->seg_length)
		ret = -FI_ETRUNC;
	else
		ret = efa_copy_to_hmem_iov(atomic_ex->result_desc,
					   atomic_ex->resp_iov,
					   atomic_ex->resp_iov_count,
					   atomrsp_pkt->data,
					   atomrsp_hdr->seg_length);
	if (OFI_UNLIKELY(ret < 0)) {
		efa_proto_txe_handle_error(
			txe, -ret,
			ret == -FI_ETRUNC ?
				EFA_IO_COMP_STATUS_LOCAL_ERROR_BAD_LENGTH :
				FI_EFA_ERR_RXE_COPY);
		txe->internal_flags |= EFA_PROTO_TXE_REMOTE_ACK_RECEIVED;
		if (efa_proto_txe_with_remote_ack_ready_for_release(txe))
			efa_proto_txe_release(txe);
		efa_proto_pke_release_rx(pkt_entry);
		return 0;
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
	return 0;
}

/**
 * @brief Fill the txe of an atomic
 */
static void efa_proto_atomic_fill_txe(struct efa_proto_ope *txe,
				      struct efa_proto_ep *ep,
				      struct efa_proto_peer *peer,
				      const struct fi_msg *msg,
				      uint32_t op, uint64_t fi_flags,
				      uint32_t internal_flags)
{
	efa_proto_txe_construct_common(txe, ep, peer, msg, op, fi_flags,
				     internal_flags);
}

/**
 * @brief Clear the response buffer pointer of an atomic's rxe
 */
static void efa_proto_atomic_init_rxe(struct efa_proto_ope *rxe)
{
	efa_proto_atomic_rxe(rxe)->atomrsp_data = NULL;
}

/**
 * @brief Free the response buffer of a fetch or compare atomic's rxe
 */
static void efa_proto_atomic_release_rxe(struct efa_proto_ope *rxe)
{
	EFA_PROTO_ATOMIC_RXE *atomic_rxe = efa_proto_atomic_rxe(rxe);

	if (atomic_rxe->atomrsp_data) {
		ofi_buf_free(atomic_rxe->atomrsp_data);
		atomic_rxe->atomrsp_data = NULL;
	}
}

EFA_PROTO_IFACE_DEF(atomic,
	.fill_txe = &efa_proto_atomic_fill_txe,
	.handle_txe_pke = &efa_proto_atomic_handle_atomrsp,
	.init_rxe = &efa_proto_atomic_init_rxe,
	.release_rxe = &efa_proto_atomic_release_rxe,
);

ssize_t efa_proto_atomic_post(struct efa_proto_ope *txe)
{
	struct efa_proto_ep *ep = txe->ep;
	ssize_t err;

	assert(efa_proto_atomic_txe(txe)->atomic_rta);
	assert(txe->op == ofi_op_atomic || txe->op == ofi_op_atomic_fetch ||
	       txe->op == ofi_op_atomic_compare);

	txe->req_pkt_type = efa_proto_atomic_req_pkt_type(txe);
	err = efa_proto_atomic_construct_tx_pke(txe);
	if (err)
		return err;

	err = efa_proto_pke_sendv(ep->send_pkt_entry_vec,
				ep->send_pkt_entry_vec_size, 0);
	if (OFI_UNLIKELY(err)) {
		if (err != -FI_EAGAIN)
			EFA_WARN(FI_LOG_EP_DATA,
				 "atomic op %u: posting pkt type %u failed, msg_id %u: %s\n",
				 txe->op, txe->req_pkt_type, txe->msg_id,
				 fi_strerror((int) -err));
		/* No completion follows a failed post, so release the unposted
		 * PKE here. */
		efa_proto_pke_release_tx(ep->send_pkt_entry_vec[0]);
		return err;
	}

	txe->peer->flags |= EFA_PROTO_PEER_REQ_SENT;
	return FI_SUCCESS;
}
