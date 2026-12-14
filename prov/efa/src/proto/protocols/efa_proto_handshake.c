/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include "efa_proto_iface.h"
#include "efa_proto_handshake.h"

/**
 * @brief Fill the txe of a HANDSHAKE or the eager RTW that triggers it
 */
static void efa_proto_handshake_fill_txe(struct efa_proto_ope *txe,
					 struct efa_proto_ep *ep,
					 struct efa_proto_peer *peer,
					 const struct fi_msg *msg,
					 uint32_t op, uint64_t fi_flags,
					 uint32_t internal_flags)
{
	efa_proto_txe_construct_common(txe, ep, peer, msg, op, fi_flags,
				     internal_flags);
}

/*
 * The protocol of a txe that sends a HANDSHAKE packet, or the zero byte eager
 * RTW that triggers the peer's handshake.
 */
EFA_PROTO_IFACE_DEF(handshake,
	.fill_txe = &efa_proto_handshake_fill_txe,
);
