/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef EFA_PROTO_OPE_RECVMAP
#define EFA_PROTO_OPE_RECVMAP

#include <stdint.h>
#include <rdma/fi_endpoint.h>
#include "uthash.h"


struct efa_proto_rxe_map_entry;

/**
 * @brief a hashmap between sender address + msg_id to RX entry
 *
 * @details
 * This hash map is used on the receiver side to implement
 * medium and runting protocols. Such protocol will send
 * multiple RTM packets at the same time. The first RTM
 * will be matched with an RX entry and will be inserted
 * to this map, the later arriving RTM packet will use
 * this hashmap to find the RX entry.
 */
struct efa_proto_rxe_map {
	struct efa_proto_rxe_map_entry *head;
};

struct efa_proto_ope;

struct efa_proto_rxe_map_entry {
	uint64_t msg_id;
	struct efa_proto_ope *rxe;
	UT_hash_handle hh;
};

static inline
void efa_proto_rxe_map_construct(struct efa_proto_rxe_map *rxe_map)
{
	rxe_map->head = NULL;
}

struct efa_proto_pke;

struct efa_proto_ope *efa_proto_rxe_map_lookup(struct efa_proto_rxe_map *rxe_map,
					   uint64_t msg_id);

void efa_proto_rxe_map_insert(struct efa_proto_rxe_map *rxe_map, uint64_t msg_id,
			    struct efa_proto_ope *rxe);

void efa_proto_rxe_map_remove(struct efa_proto_rxe_map *rxe_map, uint64_t msg_id,
			    struct efa_proto_ope *rxe);
#endif
