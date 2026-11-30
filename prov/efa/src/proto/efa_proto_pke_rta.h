/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef EFA_PROTO_PKE_RTA_H
#define EFA_PROTO_PKE_RTA_H

#include "efa_proto_protocol.h"

static inline
struct efa_proto_rta_hdr *efa_proto_pke_get_rta_hdr(struct efa_proto_pke *pkt_entry)
{
	return (struct efa_proto_rta_hdr *)pkt_entry->wiredata;
}

ssize_t efa_proto_pke_init_write_rta(struct efa_proto_pke *pkt_entry, struct efa_proto_ope *txe);

ssize_t efa_proto_pke_proc_write_rta(struct efa_proto_pke *pkt_entry);

ssize_t efa_proto_pke_init_dc_write_rta(struct efa_proto_pke *pkt_entry,
				      struct efa_proto_ope *txe);

ssize_t efa_proto_pke_proc_dc_write_rta(struct efa_proto_pke *pkt_entry);

ssize_t efa_proto_pke_init_fetch_rta(struct efa_proto_pke *pkt_entry,
				   struct efa_proto_ope *txe);

ssize_t efa_proto_pke_proc_fetch_rta(struct efa_proto_pke *pkt_entry);

ssize_t efa_proto_pke_init_compare_rta(struct efa_proto_pke *pkt_entry,
				     struct efa_proto_ope *txe);

ssize_t efa_proto_pke_proc_compare_rta(struct efa_proto_pke *pkt_entry);

struct efa_proto_ope *efa_proto_pke_alloc_rta_rxe(struct efa_proto_pke *pkt_entry, int op);

#endif