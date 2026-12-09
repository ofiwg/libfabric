/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_PROTO_MEDIUM_H
#define _EFA_PROTO_PROTO_MEDIUM_H

#include "efa_proto_proto.h"

extern struct efa_proto_protocol efa_proto_protocol_medium;

/* Exposed so the unit tests can drive the segmenting decision on its own, over
 * interfaces and alignments a test cannot set up real memory for.
 */
ssize_t efa_proto_proto_medium_plan_tx_pkes(struct efa_proto_ep *ep,
					 struct efa_proto_ope *txe,
					 int req_pkt_type,
					 size_t *pkt_entry_cnt,
					 size_t *pkt_entry_data_size_vec);

int efa_proto_proto_medium_construct_tx_pkes(struct efa_proto_ep *ep,
					   struct efa_proto_ope *txe,
					   uint64_t *pke_send_flags);

void efa_proto_proto_medium_handle_tx_pkes_posted(struct efa_proto_ep *ep,
						struct efa_proto_ope *txe);

ssize_t efa_proto_proto_medium_handle_rtm_send_completion(
	struct efa_proto_pke *pkt_entry);

#endif /* _EFA_PROTO_PROTO_MEDIUM_H */
