/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include "efa_proto_proto.h"
#include "efa_proto_proto_device_read.h"
#include "efa_proto_rma.h"

/* The protocol of an RMA read the device does, and of a local read */
EFA_PROTO_PROTOCOL_DEF(device_read,
	.fill_txe = &efa_proto_rma_fill_txe,
);
