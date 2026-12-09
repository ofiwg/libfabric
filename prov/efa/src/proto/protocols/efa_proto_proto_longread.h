/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_PROTO_LONGREAD_H
#define _EFA_PROTO_PROTO_LONGREAD_H

#include "efa_proto_proto.h"

extern struct efa_proto_protocol efa_proto_protocol_longread;

int efa_proto_proto_longread_construct_tx_pkes(struct efa_proto_ep *ep,
					    struct efa_proto_ope *txe,
					    uint64_t *pke_send_flags);

void efa_proto_proto_longread_handle_tx_pkes_posted(struct efa_proto_ep *ep,
						 struct efa_proto_ope *txe);

ssize_t efa_proto_proto_longread_handle_rtm_send_completion(
	struct efa_proto_pke *pkt_entry);

bool efa_proto_proto_longread_mark_read_nack(struct efa_proto_pke *pkt_entry,
					     struct efa_proto_ope *txe);

void efa_proto_proto_longread_handle_txe_pke(
	struct efa_proto_pke *pkt_entry, struct efa_proto_ope *txe);

#endif /* _EFA_PROTO_PROTO_LONGREAD_H */
