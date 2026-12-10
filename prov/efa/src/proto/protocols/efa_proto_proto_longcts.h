/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_PROTO_LONGCTS_H
#define _EFA_PROTO_PROTO_LONGCTS_H

#include "efa_proto_proto.h"

extern struct efa_proto_protocol efa_proto_protocol_longcts;

void efa_proto_proto_longcts_handle_cts_recv(struct efa_proto_pke *pkt_entry);
void efa_proto_proto_longcts_handle_ctsdata_recv(struct efa_proto_pke *pkt_entry);

void efa_proto_proto_ctsdata_sender_handle_cts(
	struct efa_proto_pke *pkt_entry, struct efa_proto_ope *ope,
	struct efa_proto_ope_ctsdata_sender *sender);
void efa_proto_proto_ctsdata_receiver_handle_ctsdata(
	struct efa_proto_pke *pkt_entry, struct efa_proto_ope *ope,
	struct efa_proto_ope_receiver *receiver);

int efa_proto_proto_longcts_construct_req_pke(struct efa_proto_ep *ep,
					    struct efa_proto_ope *txe,
					    uint64_t *pke_send_flags);

void efa_proto_proto_longcts_handle_req_posted(
	struct efa_proto_ep *ep, struct efa_proto_ope *txe);

ssize_t efa_proto_proto_longcts_handle_req_send_completion(
	struct efa_proto_pke *pkt_entry);

void efa_proto_proto_longcts_set_sent(struct efa_proto_ope *txe,
				      uint64_t bytes_sent,
				      uint64_t bytes_acked);

ssize_t efa_proto_proto_longcts_handle_ctsdata_send_completion(
	struct efa_proto_pke *pkt_entry);

ssize_t efa_proto_proto_ctsdata_handle_send_completion(
	struct efa_proto_pke *pkt_entry,
	struct efa_proto_ope_ctsdata_sender *sender);

ssize_t efa_proto_proto_post_ctsdata(
	struct efa_proto_ope *ope, struct efa_proto_ope_ctsdata_sender *sender,
	efa_proto_pke_callback handle_send_completion);

#endif /* _EFA_PROTO_PROTO_LONGCTS_H */
