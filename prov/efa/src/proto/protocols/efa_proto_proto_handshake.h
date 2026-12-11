/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_PROTO_HANDSHAKE_H
#define _EFA_PROTO_PROTO_HANDSHAKE_H

#include "efa_proto_ope.h"

/* The protocol of a txe that sends or triggers a HANDSHAKE packet */
extern struct efa_proto_protocol efa_proto_protocol_handshake;

#define EFA_PROTO_HANDSHAKE_TXE struct efa_proto_txe_rma

static inline EFA_PROTO_HANDSHAKE_TXE *
efa_proto_handshake_txe(struct efa_proto_ope *txe)
{
	assert(txe->type == EFA_PROTO_TXE);
	assert(txe->proto == &efa_proto_protocol_handshake);
	return (EFA_PROTO_HANDSHAKE_TXE *) txe;
}

#endif /* _EFA_PROTO_PROTO_HANDSHAKE_H */
