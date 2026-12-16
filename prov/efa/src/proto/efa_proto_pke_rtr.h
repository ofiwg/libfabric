/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef EFA_PROTO_PKE_RTR_H
#define EFA_PROTO_PKE_RTR_H

#include "efa_proto_pke.h"
#include "efa_proto_wire.h"

static inline
struct efa_proto_rtr_hdr *efa_proto_pke_get_rtr_hdr(struct efa_proto_pke *pkt_entry)
{
	return (struct efa_proto_rtr_hdr *)pkt_entry->wiredata;
}

struct efa_proto_rma_target;

void efa_proto_pke_init_rtr_common(struct efa_proto_pke *pkt_entry, int pkt_type,
				 struct efa_proto_ope *txe,
				 const struct efa_proto_rma_target *rma,
				 int window);

void efa_proto_pke_handle_rtr_recv(struct efa_proto_pke *pkt_entry,
				   struct efa_proto_iface *proto);

struct efa_proto_ope *
efa_proto_pke_alloc_rtr_rxe(struct efa_proto_pke *pkt_entry,
			    struct efa_proto_iface *proto);
#endif