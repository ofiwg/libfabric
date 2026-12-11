/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_PROTO_RMA_PENDING_H
#define _EFA_PROTO_PROTO_RMA_PENDING_H

#include "efa_proto_ope.h"

extern struct efa_proto_protocol efa_proto_protocol_rma_pending;

#define EFA_PROTO_RMA_PENDING_TXE struct efa_proto_txe_rma

static inline EFA_PROTO_RMA_PENDING_TXE *
efa_proto_rma_pending_txe(struct efa_proto_ope *txe)
{
	assert(txe->type == EFA_PROTO_TXE);
	assert(txe->proto == &efa_proto_protocol_rma_pending);
	return (EFA_PROTO_RMA_PENDING_TXE *) txe;
}

#endif /* _EFA_PROTO_PROTO_RMA_PENDING_H */
