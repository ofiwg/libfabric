/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include "efa_proto_iface.h"
#include "efa_proto_rma_pending.h"
#include "efa_proto_rma_fiops.h"

/* The protocol of an RMA txe until it chooses its protocol */
EFA_PROTO_IFACE_DEF(rma_pending,
	.fill_txe = &efa_proto_rma_fill_txe,
);
