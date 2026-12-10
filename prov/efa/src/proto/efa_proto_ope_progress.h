/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_OPE_PROGRESS_H
#define _EFA_PROTO_OPE_PROGRESS_H

#include "efa_proto_ope.h"
#include "efa_proto_proto.h"

/**
 * @brief The receiver of an ope that receives its data
 *
 * For code that only has the ope, such as the data copy paths. An rxe keeps
 * it right after the rxe header, an emulated read txe right after its rma
 * group.
 */
static inline struct efa_proto_ope_receiver *
efa_proto_ope_receiver(struct efa_proto_ope *ope)
{
	assert(efa_proto_ope_has_receiver(ope));
	if (ope->type == EFA_PROTO_RXE)
		return &((struct efa_proto_rxe_msg *) ope)->receiver;

	return &((struct efa_proto_txe_rtr *) ope)->receiver;
}

/**
 * @brief The sender of an emulated read's responder rxe
 */
static inline struct efa_proto_ope_ctsdata_sender *
efa_proto_rxe_read_rsp_sender(struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	/* the txe of an emulated read receives the data its rxe sends */
	assert(rxe->proto->receiver_type == EFA_PROTO_TXE);
	return &((struct efa_proto_rxe_read_rsp *) rxe)->sender;
}

/**
 * @brief The error from posting an rxe's next CTS, or zero
 *
 * Only an rxe with a receiver posts CTS.
 */
static inline int efa_proto_rxe_cts_post_err(struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	if (!efa_proto_ope_has_receiver(rxe))
		return 0;

	return efa_proto_ope_receiver(rxe)->cts_post_err;
}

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
