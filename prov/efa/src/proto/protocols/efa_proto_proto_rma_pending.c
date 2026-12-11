/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include "efa_proto_proto.h"
#include "efa_proto_proto_rma_pending.h"

/**
 * @brief Fill the txe of an RMA that waits for the handshake
 *
 * The protocol it takes in place after the handshake keeps its sender or
 * receiver right after the rma group, so clear that space.
 */
static void efa_proto_rma_pending_fill_txe(struct efa_proto_ope *txe,
					   struct efa_proto_ep *ep,
					   struct efa_proto_peer *peer,
					   const struct fi_msg *msg,
					   uint32_t op, uint64_t fi_flags,
					   uint32_t internal_flags)
{
	efa_proto_txe_construct_common(txe, ep, peer, msg, op, fi_flags,
				     internal_flags);
	memset((char *) efa_proto_rma_pending_txe(txe) + EFA_PROTO_TXE_RMA_END,
	       0, sizeof(struct efa_proto_ope_receiver));
}

/* The protocol of an RMA txe until it chooses its protocol */
EFA_PROTO_PROTOCOL_DEF(rma_pending,
	.fill_txe = &efa_proto_rma_pending_fill_txe,
);
