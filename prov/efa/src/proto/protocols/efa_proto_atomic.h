/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All
 * rights reserved. */

#ifndef _EFA_PROTO_ATOMIC_H
#define _EFA_PROTO_ATOMIC_H

#include "efa_proto_pke.h"
#include "efa_proto_ope.h"

struct efa_proto_iface;

/**
 * @brief The RTA an atomic op sends: write, fetch or compare.
 *
 * Each sizes and builds the one RTA packet of an atomic and sets its send
 * completion handler. An atomic txe's protocol is efa_proto_atomic, and
 * efa_proto_atomic_txe(txe)->atomic_rta is its RTA.
 */
struct efa_proto_atomic_rta {
	int req_pkt_type;
	int req_pkt_type_dc;
	int (*get_req_data_size)(struct efa_proto_ope *txe, size_t *data_size);
	ssize_t (*init_req_pke)(struct efa_proto_pke *pkt_entry,
				struct efa_proto_ope *txe);
	efa_proto_pke_callback handle_send_completion;
};

/* The protocol of an atomic txe and of the rxe of its RTA */
extern struct efa_proto_iface efa_proto_atomic;

#define EFA_PROTO_ATOMIC_TXE struct efa_proto_txe_atomic
#define EFA_PROTO_ATOMIC_RXE struct efa_proto_rxe_atomic

static inline EFA_PROTO_ATOMIC_TXE *
efa_proto_atomic_txe(struct efa_proto_ope *txe)
{
	assert(txe->type == EFA_PROTO_TXE);
	assert(txe->proto == &efa_proto_atomic);
	return (EFA_PROTO_ATOMIC_TXE *) txe;
}

static inline EFA_PROTO_ATOMIC_RXE *
efa_proto_atomic_rxe(struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	assert(rxe->proto == &efa_proto_atomic);
	return (EFA_PROTO_ATOMIC_RXE *) rxe;
}

extern const struct efa_proto_atomic_rta efa_proto_atomic_write_rta;
extern const struct efa_proto_atomic_rta efa_proto_atomic_fetch_rta;
extern const struct efa_proto_atomic_rta efa_proto_atomic_compare_rta;

const struct efa_proto_atomic_rta *efa_proto_atomic_select_rta(uint32_t op);

ssize_t efa_proto_atomic_post(struct efa_proto_ope *txe);

#endif /* _EFA_PROTO_ATOMIC_H */
