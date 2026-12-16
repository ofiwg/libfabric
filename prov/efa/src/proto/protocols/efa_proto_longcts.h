/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_LONGCTS_H
#define _EFA_PROTO_LONGCTS_H

#include "efa_proto_iface.h"
#include "efa_proto_ope.h"

extern struct efa_proto_iface efa_proto_longcts;

#define EFA_PROTO_LONGCTS_TXE struct efa_proto_txe_longcts_msg
#define EFA_PROTO_LONGCTS_RXE struct efa_proto_rxe_msg

static inline EFA_PROTO_LONGCTS_TXE *
efa_proto_longcts_txe(struct efa_proto_ope *txe)
{
	assert(txe->type == EFA_PROTO_TXE);
	assert(txe->proto == &efa_proto_longcts);
	return (EFA_PROTO_LONGCTS_TXE *) txe;
}

static inline EFA_PROTO_LONGCTS_RXE *
efa_proto_longcts_rxe(struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	assert(rxe->proto == &efa_proto_longcts);
	return (EFA_PROTO_LONGCTS_RXE *) rxe;
}

void efa_proto_longcts_handle_cts_recv(struct efa_proto_pke *pkt_entry);
void efa_proto_longcts_handle_ctsdata_recv(struct efa_proto_pke *pkt_entry);

ssize_t efa_proto_ctsdata_sender_handle_cts(
	struct efa_proto_pke *pkt_entry,
	struct efa_proto_ctsdata_send_progress *sender);
ssize_t efa_proto_ctsdata_receiver_handle_ctsdata(
	struct efa_proto_pke *pkt_entry,
	struct efa_proto_recv_progress *receiver);

int efa_proto_longcts_construct_req_pke(struct efa_proto_ep *ep,
					    struct efa_proto_ope *txe,
					    uint64_t *pke_send_flags);

void efa_proto_longcts_handle_req_posted(
	struct efa_proto_ep *ep, struct efa_proto_ope *txe);

ssize_t efa_proto_longcts_handle_req_send_completion(
	struct efa_proto_pke *pkt_entry);

/**
 * @brief Set the bytes a long CTS message's txe takes over from the runt
 * read txe it continues after a READ_NACK
 *
 * @param[in,out]	txe		the long CTS message's txe
 * @param[in]		bytes_sent	bytes the runt read sent
 * @param[in]		bytes_acked	bytes of those that were acked
 */
static inline void
efa_proto_longcts_set_sent(struct efa_proto_ope *txe, uint64_t bytes_sent,
			   uint64_t bytes_acked)
{
	struct efa_proto_ctsdata_send_progress *sender =
		&efa_proto_longcts_txe(txe)->sender;

	sender->bytes_sent = bytes_sent;
	sender->bytes_acked = bytes_acked;
}

ssize_t efa_proto_longcts_handle_ctsdata_send_completion(
	struct efa_proto_pke *pkt_entry);

ssize_t efa_proto_ctsdata_handle_send_completion(
	struct efa_proto_pke *pkt_entry,
	struct efa_proto_ctsdata_send_progress *sender);

ssize_t efa_proto_post_ctsdata(struct efa_proto_ope *ope,
			       struct efa_proto_ctsdata_send_progress *sender,
			       efa_proto_pke_callback handle_send_completion);

#endif /* _EFA_PROTO_LONGCTS_H */
