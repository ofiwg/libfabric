/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include "efa_proto_iface.h"
#include "efa_proto_device_write.h"
#include "efa_proto_rma_fiops.h"

/* The protocol of an RMA write the device does */
EFA_PROTO_IFACE_DEF(device_write,
	.fill_txe = &efa_proto_rma_fill_txe,
);
