/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_PROTO_ZERO_COPY_H
#define _EFA_PROTO_PROTO_ZERO_COPY_H

#include "efa_proto_proto.h"

extern struct efa_proto_protocol efa_proto_protocol_zero_copy;

void efa_proto_proto_zero_copy_reselect_queued_before_handshake(
	struct efa_proto_ope *txe);

int efa_proto_proto_zero_copy_construct_tx_pkes(struct efa_proto_ep *ep,
					      struct efa_proto_ope *txe,
					      uint64_t *pke_send_flags);

ssize_t efa_proto_proto_zero_copy_handle_send_completion(
	struct efa_proto_pke *pkt_entry);

#endif /* _EFA_PROTO_PROTO_ZERO_COPY_H */
