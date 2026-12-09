/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include "efa_proto_proto.h"
#include "efa_proto_proto_rma_pending.h"
#include "efa_proto_rma.h"

/* The protocol of an RMA txe until it chooses its protocol */
EFA_PROTO_PROTOCOL_DEF(rma_pending,
	.fill_txe = &efa_proto_rma_fill_txe,
);
