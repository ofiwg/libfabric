/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef EFA_PROTO_PKE_RTW_H
#define EFA_PROTO_PKE_RTW_H

#include "efa_proto_pke.h"
#include "efa_proto_protocol.h"

static inline
struct efa_proto_rtw_base_hdr *efa_proto_pke_get_rtw_base_hdr(struct efa_proto_pke *pkt_entry)
{
	return (struct efa_proto_rtw_base_hdr *)pkt_entry->wiredata;
}

struct efa_proto_ope *
efa_proto_pke_alloc_rtw_rxe(struct efa_proto_pke *pkt_entry,
			    struct efa_proto_protocol *proto);

#endif
