/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include "efa_proto_proto.h"
#include "efa_proto_proto_device_write.h"
#include "efa_proto_rma.h"

/* The protocol of an RMA write the device does */
EFA_PROTO_PROTOCOL_DEF(device_write,
	.fill_txe = &efa_proto_rma_fill_txe,
);
