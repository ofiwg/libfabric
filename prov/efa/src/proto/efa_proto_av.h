/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef EFA_PROTO_AV_H
#define EFA_PROTO_AV_H

#include "ofi_util.h"
#include "../efa_av.h"
#include "efa_thread_annotations.h"

struct efa_proto_pke;

/**
 * @brief RDM address vector
 *
 * Embeds the base efa_av as its first member and adds the RDM-only state: the
 * implicit AV (peers that send to us before the application inserts them), the
 * connid-aware previous-connection reverse maps, the SHM sub-AV, the implicit
 * AV LRU eviction list and the evicted-peers hashset.
 */
struct efa_proto_av {
	struct efa_av efa_av;

	struct fid_av *shm_rdm_av;
	size_t shm_used;

	/* prv_reverse_av is a map from (ahn + qpn + connid) to all previous
	 * efa_av_entries, used only by the connid-aware RDM reverse lookup. */
	struct efa_prv_reverse_av *prv_reverse_av OFI_TSA_GUARDED_BY(efa_util_av_lock_sym);

	/* implicit AV is used when receiving messages from peers not explicitly
	 * inserted by the application */
	struct util_av util_av_implicit;
	/* efa_av_entry of each util_av_implicit index */
	struct efa_av_array *entry_table_implicit;
	struct efa_av_array *cur_reverse_av_implicit;
	struct efa_prv_reverse_av *prv_reverse_av_implicit;

	size_t implicit_av_size;
	struct dlist_entry implicit_av_lru_list OFI_TSA_GUARDED_BY(efa_implicit_av_lock_sym);
	struct efa_ep_addr_hashable *evicted_peers_hashset OFI_TSA_GUARDED_BY(efa_implicit_av_lock_sym);
};

_Static_assert(offsetof(struct efa_proto_av, efa_av) == 0,
	       "efa_av must be the first member of efa_proto_av");

/**
 * @brief Publication state of an AV entry, tracked in debug builds only
 *
 * The CQ read fast path resolves a peer with three lookups, the first two of
 * which are lock free:
 *
 *   1. (GID, QPN) -> fi_addr	cur_reverse_av (lock free)
 *   2. fi_addr -> peer		ep->fi_addr_to_peer_map (lock free)
 *   3. raw address -> fi_addr	util_av hash (under util_av.lock)
 *
 * Lookup 1 or 3 runs first and lookup 2 second, so an fi_addr must never become
 * visible to lookup 1 or 3 while lookup 2 would still miss for a peer that
 * already exists. Publishing an entry therefore has to update the peer maps
 * before adding the entry to the reverse AV; see efa_proto_av_entry_publish.
 *
 * For an explicit AV entry, these states record where an entry is in that
 * sequence so the ordering can be checked with asserts and unit tests.
 *
 *   UNPUBLISHED  allocated, fi_addr assigned, invisible to lookups 1 and 3
 *   PUBLISHED    peer maps updated, so lookup 2 must resolve; the entry is
 *                about to become, or is, visible to lookups 1 and 3
 *
 * The state moves to PUBLISHED after the peer maps are updated and before the
 * reverse AV add that makes the entry visible to the lock-free lookup 1, so a
 * reader that finds the entry there never sees an earlier state.
 *
 * Implicit AV entries also start in the UNPUBLISHED state but they can only
 * get to the IMPLICIT state.
 *
 * The same hazard does exist on the implicit side, in the opposite direction.
 * When the AV entry moves from implicit AV to explicit AV, the peer maps are
 * updated before the reverse AV. But all accesses to the implicit AV take the
 * util_av_implicit.lock, so the issue is beningn.
 *
 * The util AV entry pool does not zero recycled buffers, so a reused entry would
 * start out holding the previous occupant's state. Both the allocation and teardown
 * paths set the state to UNPUBLISHED to avoid any reuse.
 */
enum efa_proto_av_entry_publish_state {
	EFA_PROTO_AV_ENTRY_UNPUBLISHED = 0,
	EFA_PROTO_AV_ENTRY_PUBLISHED,
	EFA_PROTO_AV_ENTRY_IMPLICIT,
};

/**
 * @brief RDM address vector entry
 *
 * Embeds the base efa_av_entry as its first member and adds the RDM-only state.
 */
struct efa_proto_av_entry {
	struct efa_av_entry	efa_av_entry;
	struct efa_proto_av	*av;
	fi_addr_t		implicit_fi_addr;
	fi_addr_t		shm_fi_addr;
	struct dlist_entry	implicit_av_lru_entry;
	struct dlist_entry	ah_implicit_conn_list_entry OFI_TSA_GUARDED_BY(efa_util_domain_lock_sym);
#if ENABLE_DEBUG
	enum efa_proto_av_entry_publish_state publish_state;
#endif
};

/*
 * Advance and check the publication state. Both are no-ops outside debug
 * builds, so callers must not depend on them for anything but the assertions.
 * The lock-free CQ read path checks the state while a publish can be running
 * on another thread, so both use atomics.
 */
#if ENABLE_DEBUG
#define EFA_PROTO_AV_ENTRY_SET_PUBLISH_STATE(av_entry, state)                    \
	__atomic_store_n(&(av_entry)->publish_state, (state), __ATOMIC_RELAXED)
#define EFA_PROTO_AV_ENTRY_ASSERT_PUBLISH_STATE(av_entry, state)                 \
	assert(__atomic_load_n(&(av_entry)->publish_state, __ATOMIC_RELAXED) == \
	       (state))
#else
#define EFA_PROTO_AV_ENTRY_SET_PUBLISH_STATE(av_entry, state)	do {} while (0)
#define EFA_PROTO_AV_ENTRY_ASSERT_PUBLISH_STATE(av_entry, state)	do {} while (0)
#endif

_Static_assert(offsetof(struct efa_proto_av_entry, efa_av_entry) == 0,
	       "efa_av_entry must be the first member of efa_proto_av_entry");

/**
 * @brief RDM address handle
 *
 * Embeds the base efa_ah as its first member and adds the RDM-only split
 * reference counts, the list of implicit AV entries using this AH, and the
 * position in the domain's AH LRU list used for out-of-memory eviction.
 */
struct efa_proto_ah {
	struct efa_ah	efa_ah;
	/* Number of explicit AV entries associated with this AH */
	int explicit_refcnt OFI_TSA_GUARDED_BY(efa_util_domain_lock_sym);
	/* Number of implicit AV entries associated with this AH */
	int implicit_refcnt OFI_TSA_GUARDED_BY(efa_util_domain_lock_sym);
	/* dlist of all implicit AV entries associated with this AH entry */
	struct dlist_entry implicit_conn_list OFI_TSA_GUARDED_BY(efa_util_domain_lock_sym);
	/* dlist entry in domain's LRU AH list */
	struct dlist_entry domain_lru_ah_list_entry OFI_TSA_GUARDED_BY(efa_util_domain_lock_sym);
};

_Static_assert(offsetof(struct efa_proto_ah, efa_ah) == 0,
	       "efa_ah must be the first member of efa_proto_ah");

int efa_proto_av_open(struct fid_domain *domain_fid, struct fi_av_attr *attr,
		    struct fid_av **av_fid, void *context);

int efa_proto_av_reverse_av_add(struct efa_av_array *cur_reverse_av,
			      struct efa_prv_reverse_av **prv_reverse_av,
			      struct efa_av_entry *entry);

void efa_proto_av_reverse_av_remove(struct efa_av_array *cur_reverse_av,
				  struct efa_prv_reverse_av **prv_reverse_av,
				  struct efa_av_entry *entry);

int efa_proto_av_insert_one_implicit(struct efa_av *av, struct efa_ep_addr *addr,
				   fi_addr_t *fi_addr, uint64_t flags,
				   void *context)
	OFI_TSA_REQUIRES(efa_util_domain_lock_sym, efa_implicit_av_lock_sym);

struct efa_proto_av_entry *efa_proto_av_addr_to_entry_implicit(struct efa_av *av,
							   fi_addr_t fi_addr);

fi_addr_t efa_proto_av_reverse_lookup(struct efa_av *av, uint16_t ahn,
				    uint16_t qpn, struct efa_proto_pke *pkt_entry);

fi_addr_t efa_proto_av_reverse_lookup_unsafe(struct efa_av *av, uint16_t ahn,
				    uint16_t qpn, struct efa_proto_pke *pkt_entry)
	OFI_TSA_REQUIRES(efa_util_av_lock_sym);

fi_addr_t efa_proto_av_reverse_lookup_implicit_unsafe(struct efa_av *av,
						    uint16_t ahn, uint16_t qpn,
						    struct efa_proto_pke *pkt_entry)
	OFI_TSA_REQUIRES(efa_util_domain_lock_sym, efa_implicit_av_lock_sym);

void efa_proto_av_implicit_av_lru_move(struct efa_av *av,
				     struct efa_proto_av_entry *av_entry)
	OFI_TSA_REQUIRES(efa_implicit_av_lock_sym);

struct efa_proto_av_entry *efa_proto_av_entry_alloc_explicit(struct efa_av *av,
						   struct efa_ep_addr *raw_addr,
						   uint64_t flags, void *context)
	OFI_TSA_REQUIRES(efa_util_domain_lock_sym, efa_util_av_lock_sym);

struct efa_proto_av_entry *efa_proto_av_entry_alloc_implicit(struct efa_av *av,
						   struct efa_ep_addr *raw_addr,
						   uint64_t flags, void *context)
	OFI_TSA_REQUIRES(efa_implicit_av_lock_sym)
	OFI_TSA_REQUIRES(efa_util_domain_lock_sym);

void efa_proto_av_entry_release_explicit(struct efa_av *av,
				 struct efa_proto_av_entry *av_entry)
	OFI_TSA_REQUIRES(efa_util_av_lock_sym)
	OFI_TSA_REQUIRES(efa_util_domain_lock_sym);

void efa_proto_av_entry_release_implicit(struct efa_av *av,
				 struct efa_proto_av_entry *av_entry)
	OFI_TSA_REQUIRES(efa_implicit_av_lock_sym)
	OFI_TSA_REQUIRES(efa_util_domain_lock_sym);

void efa_proto_av_entry_release_implicit_ah_unsafe(struct efa_av *av,
					   struct efa_proto_av_entry *av_entry)
	OFI_TSA_REQUIRES(efa_implicit_av_lock_sym)
	OFI_TSA_REQUIRES(efa_util_domain_lock_sym);

struct efa_ah *efa_proto_ah_alloc(struct efa_domain *domain, const uint8_t *gid,
				bool insert_implicit_av)
	OFI_TSA_REQUIRES(efa_util_domain_lock_sym);

void efa_proto_ah_release(struct efa_domain *domain, struct efa_ah *ah,
			bool release_from_implicit_av)
	OFI_TSA_REQUIRES(efa_util_domain_lock_sym);

#endif
