/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_OPE_PROGRESS_H
#define _EFA_PROTO_OPE_PROGRESS_H

#include "efa_proto_ope.h"
#include "efa_proto_proto.h"

/**
 * @brief The remote memory of an rxe that reads its data from the sender
 */
static inline struct efa_proto_ope_rma *
efa_proto_rxe_rma(struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	assert(efa_proto_ope_has_receiver(rxe));
	return &((struct efa_proto_rxe_msg *) rxe)->rma;
}

/**
 * @brief The read progress of an rxe that reads its data from the sender
 */
static inline struct efa_proto_ope_read *
efa_proto_rxe_read(struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	assert(efa_proto_ope_has_receiver(rxe));
	return &((struct efa_proto_rxe_msg *) rxe)->read;
}

#endif /* _EFA_PROTO_OPE_PROGRESS_H */
