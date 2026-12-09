/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_PROTO_DEVICE_READ_H
#define _EFA_PROTO_PROTO_DEVICE_READ_H

#include "efa_proto_ope.h"

extern struct efa_proto_protocol efa_proto_protocol_device_read;

#define EFA_PROTO_DEVICE_READ_TXE struct efa_proto_txe_device_read

/**
 * @brief The txe of a device read, the only txe that posts RDMA reads
 */
static inline EFA_PROTO_DEVICE_READ_TXE *
efa_proto_txe_reader(struct efa_proto_ope *txe)
{
	assert(txe->type == EFA_PROTO_TXE);
	assert(txe->proto == &efa_proto_protocol_device_read);
	return (EFA_PROTO_DEVICE_READ_TXE *) txe;
}

#endif /* _EFA_PROTO_PROTO_DEVICE_READ_H */
