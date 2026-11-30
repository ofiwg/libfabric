/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef EFA_RDM_PKE_RTR_H
#define EFA_RDM_PKE_RTR_H

#include "efa_proto_pke.h"
#include "efa_proto_protocol.h"

static inline
struct efa_rdm_rtr_hdr *efa_rdm_pke_get_rtr_hdr(struct efa_rdm_pke *pkt_entry)
{
	return (struct efa_rdm_rtr_hdr *)pkt_entry->wiredata;
}

void efa_rdm_pke_init_rtr_common(struct efa_rdm_pke *pkt_entry, int pkt_type,
				 struct efa_rdm_ope *txe, int window);

void efa_rdm_pke_handle_rtr_recv(struct efa_rdm_pke *pkt_entry);

struct efa_rdm_ope *efa_rdm_pke_alloc_rtr_rxe(struct efa_rdm_pke *pkt_entry);
#endif