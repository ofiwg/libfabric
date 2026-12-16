/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_LONGCTS_H
#define _EFA_PROTO_LONGCTS_H

#include "efa_proto_iface.h"
#include "efa_proto_ope.h"

extern struct efa_proto_iface efa_proto_longcts;

void efa_proto_longcts_handle_cts_recv(struct efa_proto_pke *pkt_entry);
void efa_proto_longcts_handle_ctsdata_recv(struct efa_proto_pke *pkt_entry);

ssize_t efa_proto_ctsdata_sender_handle_cts(
	struct efa_proto_pke *pkt_entry);
ssize_t efa_proto_ctsdata_receiver_handle_ctsdata(
	struct efa_proto_pke *pkt_entry);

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
	txe->bytes_sent = bytes_sent;
	txe->bytes_acked = bytes_acked;
}

ssize_t efa_proto_ctsdata_handle_send_completion(
	struct efa_proto_pke *pkt_entry);

ssize_t efa_proto_post_ctsdata(struct efa_proto_ope *ope);

#endif /* _EFA_PROTO_LONGCTS_H */
