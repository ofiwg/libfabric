/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_PROTO_SHORT_RTR_H
#define _EFA_PROTO_PROTO_SHORT_RTR_H

#include "efa_proto_proto.h"

extern struct efa_proto_protocol efa_proto_protocol_short_rtr;

int efa_proto_proto_short_rtr_construct_tx_pkes(struct efa_proto_ep *ep,
					      struct efa_proto_ope *txe,
					      uint64_t *pke_send_flags);

ssize_t efa_proto_proto_short_rtr_handle_send_completion(
	struct efa_proto_pke *pkt_entry);

#endif /* _EFA_PROTO_PROTO_SHORT_RTR_H */
