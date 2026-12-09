/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_PROTO_EAGER_WRITE_H
#define _EFA_PROTO_PROTO_EAGER_WRITE_H

#include "efa_proto_proto.h"

extern struct efa_proto_protocol efa_proto_protocol_eager_write;

int efa_proto_proto_eager_write_construct_tx_pkes(struct efa_proto_ep *ep,
						struct efa_proto_ope *txe,
						uint64_t *pke_send_flags);

ssize_t efa_proto_proto_eager_write_handle_rtw_send_completion(
	struct efa_proto_pke *pkt_entry);

ssize_t efa_proto_proto_eager_write_init_rtw(struct efa_proto_pke *pkt_entry,
				   struct efa_proto_ope *txe);

void efa_proto_proto_eager_write_handle_rtw_recv(struct efa_proto_pke *pkt_entry);

void efa_proto_proto_eager_write_handle_dc_rtw_recv(struct efa_proto_pke *pkt_entry);

#endif /* _EFA_PROTO_PROTO_EAGER_WRITE_H */
