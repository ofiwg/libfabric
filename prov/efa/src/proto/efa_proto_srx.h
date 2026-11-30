/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef _EFA_PROTO_SRX_H
#define _EFA_PROTO_SRX_H

#include "efa.h"

int efa_proto_peer_srx_construct(struct efa_proto_ep *efa_proto_ep);

void efa_proto_srx_update_rxe(struct fi_peer_rx_entry *peer_rxe,
			    struct efa_proto_ope *rxe);

static inline struct util_srx_ctx *efa_proto_srx_get_srx_ctx(struct fi_peer_rx_entry *peer_rxe)
{
	return (struct util_srx_ctx *) peer_rxe->srx->ep_fid.fid.context;
}

#endif /* _EFA_PROTO_SRX_H */
