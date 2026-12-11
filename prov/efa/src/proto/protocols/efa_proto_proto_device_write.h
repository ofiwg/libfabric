/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_PROTO_DEVICE_WRITE_H
#define _EFA_PROTO_PROTO_DEVICE_WRITE_H

#include "efa_proto_ope.h"

extern struct efa_proto_protocol efa_proto_protocol_device_write;

#define EFA_PROTO_DEVICE_WRITE_TXE struct efa_proto_txe_device_write

/**
 * @brief The txe of a device write, the only txe that posts RDMA writes
 */
static inline EFA_PROTO_DEVICE_WRITE_TXE *
efa_proto_txe_writer(struct efa_proto_ope *txe)
{
	assert(txe->type == EFA_PROTO_TXE);
	assert(txe->proto == &efa_proto_protocol_device_write);
	return (EFA_PROTO_DEVICE_WRITE_TXE *) txe;
}

#endif /* _EFA_PROTO_PROTO_DEVICE_WRITE_H */
