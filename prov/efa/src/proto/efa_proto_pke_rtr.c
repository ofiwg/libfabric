/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "ofi_iov.h"
#include "ofi_proto.h"
#include "efa_errno.h"
#include "efa.h"
#include "efa_env.h"
#include "efa_hmem.h"
#include "efa_base_ep.h"
#include "efa_proto_ep.h"
#include "efa_proto_rma.h"
#include "efa_proto_ope.h"
#include "efa_proto_pke_utils.h"
#include "efa_proto_pke.h"
#include "efa_proto_protocol.h"
#include "efa_proto_pke_req.h"
#include "protocols/efa_proto_proto_short_rtr.h"
#include "protocols/efa_proto_proto_longcts_rtr.h"
#include "efa_proto_ope_progress.h"

void efa_proto_pke_init_rtr_common(struct efa_proto_pke *pkt_entry,
				 int pkt_type,
				 struct efa_proto_ope *txe,
				 const struct efa_proto_ope_rma *rma,
				 int window)
{
	struct efa_proto_rtr_hdr *rtr_hdr;
	int i;

	assert(txe->op == ofi_op_read_req);
	rtr_hdr = (struct efa_proto_rtr_hdr *)pkt_entry->wiredata;
	rtr_hdr->rma_iov_count = rma->rma_iov_count;
	efa_proto_pke_init_req_hdr_common(pkt_entry, pkt_type, txe);
	rtr_hdr->msg_length = txe->total_len;
	rtr_hdr->recv_id = txe->ope_id;
	rtr_hdr->recv_length = window;
	for (i = 0; i < rma->rma_iov_count; ++i) {
		rtr_hdr->rma_iov[i].addr = rma->rma_iov[i].addr;
		rtr_hdr->rma_iov[i].len = rma->rma_iov[i].len;
		rtr_hdr->rma_iov[i].key = rma->rma_iov[i].key;
	}

	pkt_entry->pkt_size = efa_proto_pke_get_req_hdr_size(pkt_entry);
	efa_proto_pke_set_ope(pkt_entry, txe);
	pkt_entry->peer = txe->peer;
}

/**
 * @brief allcoate an RX entry for a incoming RTR packet
 *
 * The RX entry will be allocated from endpoint's OP entry
 * pool
 * @param[in]	pkt_entry	received RTR packet
 *
 * @return
 * pointer to the newly allocated RX entry.
 * NULL when OP entry pool has been exhausted.
 */
struct efa_proto_ope *efa_proto_pke_alloc_rtr_rxe(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ep *ep = pkt_entry->ep;
	struct efa_proto_ope *rxe;
	struct efa_proto_rtr_hdr *rtr_hdr;

	rtr_hdr = (struct efa_proto_rtr_hdr *)pkt_entry->wiredata;
	rxe = efa_proto_ep_alloc_rxe(ep, pkt_entry->peer, ofi_op_read_rsp,
				   (rtr_hdr->type == EFA_PROTO_SHORT_RTR_PKT) ?
					   &efa_proto_protocol_short_rtr :
					   &efa_proto_protocol_longcts_rtr);
	if (OFI_UNLIKELY(!rxe))
		return NULL;

	rxe->peer_ope_id = rtr_hdr->recv_id;
	efa_proto_rxe_read_rsp_sender(rxe)->window = rtr_hdr->recv_length;
	rxe->iov_count = rtr_hdr->rma_iov_count;
	rxe->internal_flags |= EFA_PROTO_OPE_INTERNAL;

	return rxe;
}

/**
 * @brief process an incoming RTR packet
 *
 * This functions works for both EFA_PROTO_SHORT_RTR_PKT and EFA_PROTO_LONGCTS_RTR_PKT
 * @param[in]		pkt_entry	packet entry
 */
void efa_proto_pke_handle_rtr_recv(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_ep *ep;
	struct efa_proto_rtr_hdr *rtr_hdr;
	struct efa_proto_ope *rxe;
	ssize_t err;

	ep = pkt_entry->ep;

	rxe = efa_proto_pke_alloc_rtr_rxe(pkt_entry);
	if (OFI_UNLIKELY(!rxe)) {
		EFA_PROTO_GET_PKE_PEER_ADDR_STR(pkt_entry, peer_addr_str);
		EFA_WARN(FI_LOG_CQ,
			 "RX entries exhausted while handling pkt type %d from peer %s.\n",
			 efa_proto_pkt_type_of(pkt_entry), peer_addr_str);
		efa_base_ep_write_eq_error(&ep->base_ep, FI_ENOBUFS, FI_EFA_ERR_RXE_POOL_EXHAUSTED);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	rtr_hdr = (struct efa_proto_rtr_hdr *)pkt_entry->wiredata;
	err = efa_proto_rma_verified_copy_iov(ep, rtr_hdr->rma_iov, rtr_hdr->rma_iov_count,
					FI_REMOTE_READ, rxe->iov, rxe->desc);
	if (OFI_UNLIKELY(err)) {
		EFA_PROTO_GET_PKE_PEER_ADDR_STR(pkt_entry, peer_addr_str);
		EFA_WARN(FI_LOG_CQ,
			 "RMA address verification failed for pkt type %d, recv_id %u, msg_length %" PRIu64 ", rma_iov_count %u from peer %s: %s\n",
			 rtr_hdr->type, rtr_hdr->recv_id, rtr_hdr->msg_length,
			 rtr_hdr->rma_iov_count, peer_addr_str,
			 fi_strerror(-err));
		efa_base_ep_write_eq_error(&ep->base_ep, err, FI_EFA_ERR_RMA_ADDR);
		efa_proto_rxe_release(rxe);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	rxe->cq_entry.flags |= (FI_RMA | FI_READ);
	rxe->cq_entry.len = ofi_total_iov_len(rxe->iov, rxe->iov_count);
	rxe->cq_entry.buf = rxe->iov[0].iov_base;
	rxe->total_len = rxe->cq_entry.len;

	err = efa_proto_ope_post_send_or_queue(rxe, EFA_PROTO_READRSP_PKT);
	if (OFI_UNLIKELY(err)) {
		EFA_PROTO_GET_PKE_PEER_ADDR_STR(pkt_entry, peer_addr_str);
		EFA_WARN(FI_LOG_CQ,
			 "Posting of readrsp packet failed! err=%ld, pkt type %d, recv_id %u, msg_length %" PRIu64 ", peer %s\n",
			 err, rtr_hdr->type, rtr_hdr->recv_id,
			 rtr_hdr->msg_length, peer_addr_str);
		efa_base_ep_write_eq_error(&ep->base_ep, err, FI_EFA_ERR_PKT_POST);
		efa_proto_rxe_release(rxe);
		efa_proto_pke_release_rx(pkt_entry);
		return;
	}

	efa_proto_pke_release_rx(pkt_entry);
}
