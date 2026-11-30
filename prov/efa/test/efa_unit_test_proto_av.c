/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "efa_unit_tests.h"
#include "efa_proto_cq.h"
#include "efa_proto_pke_req.h"
#include "efa_av.h"

/*
 * efa_proto_av_insert_one_implicit requires its caller to hold the util_domain and
 * implicit AV locks, as the CQ read path does.
 */
static int test_av_insert_one_implicit(struct efa_av *av,
				       struct efa_ep_addr *raw_addr,
				       fi_addr_t *fi_addr)
{
	struct efa_proto_av *proto_av = (struct efa_proto_av *) av;
	int err;

	ofi_genlock_lock(&av->domain->util_domain.lock);
	ofi_genlock_lock(&proto_av->util_av_implicit.lock);
	err = efa_proto_av_insert_one_implicit(av, raw_addr, fi_addr, 0, NULL);
	ofi_genlock_unlock(&proto_av->util_av_implicit.lock);
	ofi_genlock_unlock(&av->domain->util_domain.lock);

	return err;
}

/*
 * efa_proto_ep_get_peer_implicit_unsafe requires its caller to hold the
 * util_domain and implicit AV locks, as the CQ read path does.
 */
static struct efa_proto_peer *test_av_get_peer_implicit(struct efa_proto_ep *ep,
						      fi_addr_t addr)
{
	struct efa_av *av = ep->base_ep.av;
	struct efa_proto_av *proto_av = (struct efa_proto_av *) av;
	struct efa_proto_peer *peer;

	ofi_genlock_lock(&av->domain->util_domain.lock);
	ofi_genlock_lock(&proto_av->util_av_implicit.lock);
	peer = efa_proto_ep_get_peer_implicit_unsafe(ep, addr);
	ofi_genlock_unlock(&proto_av->util_av_implicit.lock);
	ofi_genlock_unlock(&av->domain->util_domain.lock);

	return peer;
}

/*
 * efa_proto_av_reverse_lookup_implicit_unsafe requires its caller to hold the
 * util_domain and implicit AV locks, as the CQ read path does.
 */
static fi_addr_t test_av_reverse_lookup_implicit(struct efa_av *av, uint16_t ahn,
						 uint16_t qpn,
						 struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_av *proto_av = (struct efa_proto_av *) av;
	fi_addr_t implicit_fi_addr;

	ofi_genlock_lock(&av->domain->util_domain.lock);
	ofi_genlock_lock(&proto_av->util_av_implicit.lock);
	implicit_fi_addr = efa_proto_av_reverse_lookup_implicit_unsafe(av, ahn, qpn,
								    pkt_entry);
	ofi_genlock_unlock(&proto_av->util_av_implicit.lock);
	ofi_genlock_unlock(&av->domain->util_domain.lock);

	return implicit_fi_addr;
}

/*
 * Resolve a peer already in the implicit AV by (AHN, QPN), the way the CQ read
 * path does. The reverse AV lookup only yields an fi_addr; it is resolving that
 * to a peer that refreshes the entry's LRU position, so both steps are needed
 * to model the CQ read path.
 */
static fi_addr_t test_av_implicit_av_lookup_reverse(struct efa_resource *resource,
						    uint16_t ahn, uint16_t qpn)
{
	struct efa_av *av;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_peer *peer;
	fi_addr_t implicit_fi_addr;

	av = container_of(resource->av, struct efa_av, util_av.av_fid);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep,
				  base_ep.util_ep.ep_fid);

	implicit_fi_addr = test_av_reverse_lookup_implicit(av, ahn, qpn, NULL);
	if (implicit_fi_addr == FI_ADDR_NOTAVAIL)
		return FI_ADDR_NOTAVAIL;

	peer = test_av_get_peer_implicit(efa_proto_ep, implicit_fi_addr);
	assert_non_null(peer);

	return implicit_fi_addr;
}

/*
 * Resolve a peer already in the implicit AV by raw address, the way the CQ read
 * path does when the reverse AV lookup misses but the packet carries the raw
 * address. Refreshes the entry's LRU position.
 */
static fi_addr_t test_av_implicit_av_lookup_raw_addr(struct efa_resource *resource,
						     struct efa_ep_addr *raw_addr)
{
	struct efa_proto_av *proto_av;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_peer *peer;
	fi_addr_t implicit_fi_addr;

	proto_av = (struct efa_proto_av *) container_of(resource->av, struct efa_av,
						    util_av.av_fid);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep,
				  base_ep.util_ep.ep_fid);

	implicit_fi_addr = ofi_av_lookup_fi_addr(&proto_av->util_av_implicit,
						 raw_addr);
	if (implicit_fi_addr == FI_ADDR_NOTAVAIL)
		return FI_ADDR_NOTAVAIL;

	peer = test_av_get_peer_implicit(efa_proto_ep, implicit_fi_addr);
	assert_non_null(peer);

	return implicit_fi_addr;
}

static int test_av_array_count_entry(struct efa_av_array *arr, void *entry,
				     void *context)
{
	(*(size_t *) context)++;
	return 0;
}

/* Number of non-NULL entries in arr. Walks the whole array, so tests only. */
static size_t test_av_array_count(struct efa_av_array *arr)
{
	size_t count = 0;

	efa_av_array_iter(arr, &count, test_av_array_count_entry);
	return count;
}

static void test_av_verify_av_hash_cnt(struct efa_av *av,
				       int explicit_cur_av_count,
				       int explicit_prv_av_count,
				       int implicit_cur_av_count,
				       int implicit_prv_av_count)
{
	assert_int_equal(HASH_CNT(hh, av->util_av.hash),
			 explicit_cur_av_count + explicit_prv_av_count);
	assert_int_equal(test_av_array_count(av->cur_reverse_av),
			 explicit_cur_av_count);
	assert_int_equal(HASH_CNT(hh, ((struct efa_proto_av *)(av))->prv_reverse_av),
			 explicit_prv_av_count);

	assert_int_equal(HASH_CNT(hh, ((struct efa_proto_av *)(av))->util_av_implicit.hash),
			 implicit_cur_av_count + implicit_prv_av_count);
	assert_int_equal(test_av_array_count(((struct efa_proto_av *)(av))->cur_reverse_av_implicit),
			 implicit_cur_av_count);
	assert_int_equal(HASH_CNT(hh, ((struct efa_proto_av *)(av))->prv_reverse_av_implicit),
			 implicit_prv_av_count);
}

/**
 * @brief This test removes a peer and inserts it again
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_av_reinsertion(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_peer *peer;
	struct efa_ep_addr raw_addr, raw_addr_2;
	size_t raw_addr_len = sizeof(struct efa_ep_addr);
	fi_addr_t fi_addr;
	struct efa_av *av;
	struct efa_proto_ep *efa_proto_ep;
	int err;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);

	err = fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len);
	assert_int_equal(err, 0);
	raw_addr.qpn = 174;
	raw_addr.qkey = 0x1234;

	av = container_of(resource->av, struct efa_av, util_av.av_fid);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	err = fi_av_insert(resource->av, &raw_addr, 1, &fi_addr, 0, NULL);
	assert_int_equal(err, 1);
	assert_int_equal(fi_addr, 0);
	test_av_verify_av_hash_cnt(av, 1, 0, 0, 0);

	err = fi_av_lookup(resource->av, fi_addr, &raw_addr_2, &raw_addr_len);
	assert_int_equal(err, 0);
	assert_int_equal(efa_is_same_addr(&raw_addr, &raw_addr_2), 1);

	peer = efa_proto_ep_get_peer_explicit(efa_proto_ep, fi_addr);
	assert_int_equal(efa_proto_peer_av_index(peer), fi_addr);
	assert_int_equal(efa_is_same_addr(&raw_addr, efa_av_entry_ep_addr(efa_av_addr_to_entry(av, efa_proto_peer_av_index(peer)))), 1);

	err = fi_av_remove(resource->av, &fi_addr, 1, 0);
	assert_int_equal(err, 0);
	test_av_verify_av_hash_cnt(av, 0, 0, 0, 0);

	err = fi_av_insert(resource->av, &raw_addr, 1, &fi_addr, 0, NULL);
	assert_int_equal(err, 1);
	assert_int_equal(fi_addr, 0);
	test_av_verify_av_hash_cnt(av, 1, 0, 0, 0);

	err = fi_av_lookup(resource->av, fi_addr, &raw_addr_2, &raw_addr_len);
	assert_int_equal(err, 0);
	assert_int_equal(efa_is_same_addr(&raw_addr, &raw_addr_2), 1);

	peer = efa_proto_ep_get_peer_explicit(efa_proto_ep, fi_addr);
	assert_int_equal(efa_proto_peer_av_index(peer), fi_addr);
	assert_int_equal(efa_is_same_addr(&raw_addr, efa_av_entry_ep_addr(efa_av_addr_to_entry(av, efa_proto_peer_av_index(peer)))), 1);

	err = fi_av_remove(resource->av, &fi_addr, 1, 0);
	assert_int_equal(err, 0);
	test_av_verify_av_hash_cnt(av, 0, 0, 0, 0);
}

/**
 * @brief Insert two peers that collide on (AHN, QPN) but differ in QKEY, then
 * remove the first-inserted peer before the second. This reproduces the bug
 * in efa_av_reverse_av_remove() where the code blindly deletes the
 * cur_reverse_av entry matching (ahn, qpn) even though that entry belongs to
 * a different (newer) conn. Removing the surviving second peer afterwards
 * then hits a NULL prv_reverse_av_entry and SEGVs.
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_av_reverse_av_remove_qpn_collision(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_ep_addr raw_addr;
	size_t raw_addr_len = sizeof(struct efa_ep_addr);
	fi_addr_t fi_addr1, fi_addr2;
	struct efa_av *av;
	struct efa_proto_ep *efa_proto_ep;
	uint32_t ahn;
	int err;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);

	err = fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len);
	assert_int_equal(err, 0);

	av = container_of(resource->av, struct efa_av, util_av.av_fid);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep,
				  base_ep.util_ep.ep_fid);
	ahn = efa_proto_ep->self_ah->ahn;

	/* Insert peer1: same GID as self, qpn=100, qkey=0xAAAA */
	raw_addr.qpn = 100;
	raw_addr.qkey = 0xAAAA;
	err = fi_av_insert(resource->av, &raw_addr, 1, &fi_addr1, 0, NULL);
	assert_int_equal(err, 1);
	test_av_verify_av_hash_cnt(av, 1, 0, 0, 0);
	/* cur_reverse_av (ahn, 100) -> conn1 (fi_addr1) */
	assert_int_equal(efa_proto_av_reverse_lookup(av, ahn, 100, NULL),
			 fi_addr1);

	/* Insert peer2: same GID and qpn, different qkey. This pushes peer1's
	 * reverse-AV entry from cur_reverse_av into prv_reverse_av. */
	raw_addr.qpn = 100;
	raw_addr.qkey = 0xBBBB;
	err = fi_av_insert(resource->av, &raw_addr, 1, &fi_addr2, 0, NULL);
	assert_int_equal(err, 1);
	assert_int_not_equal(fi_addr1, fi_addr2);
	test_av_verify_av_hash_cnt(av, 1, 1, 0, 0);
	/* cur_reverse_av (ahn, 100) now points to conn2 (fi_addr2); peer1 is
	 * in prv_reverse_av keyed by its own qkey. */
	assert_int_equal(efa_proto_av_reverse_lookup(av, ahn, 100, NULL),
			 fi_addr2);

	/* Remove peer1 first: peer2's cur_reverse_av entry must survive and
	 * peer1's prv entry must not be orphaned. */
	err = fi_av_remove(resource->av, &fi_addr1, 1, 0);
	assert_int_equal(err, 0);
	/* peer1's prv entry is gone; peer2's cur entry must still be intact. */
	test_av_verify_av_hash_cnt(av, 1, 0, 0, 0);
	assert_int_equal(efa_proto_av_reverse_lookup(av, ahn, 100, NULL),
			 fi_addr2);

	/* Remove peer2: efa_av_reverse_av_remove() must tolerate a NULL
	 * prv_reverse_av_entry. */
	err = fi_av_remove(resource->av, &fi_addr2, 1, 0);
	assert_int_equal(err, 0);
	test_av_verify_av_hash_cnt(av, 0, 0, 0, 0);
	assert_int_equal(efa_proto_av_reverse_lookup(av, ahn, 100, NULL),
			 FI_ADDR_NOTAVAIL);
}

/**
 * @brief Generate a peer with a unique QPN and a random QKEY and insert it
 *        into the implicit AV
 *
 * The QPN is drawn from a static monotonic counter so every peer minted by
 * this helper has a distinct (ahn, qpn) key in the reverse AV. Callers rely
 * on this uniqueness to exercise LRU ordering and eviction behavior without
 * tripping over the provider's QPN-collision path.
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
static struct efa_proto_peer *test_av_get_peer_from_implicit_av(struct efa_resource *resource)
{
	struct efa_ep_addr raw_addr;
	size_t raw_addr_len = sizeof(struct efa_ep_addr);
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_peer *peer;
	fi_addr_t implicit_fi_addr, test_addr;
	struct efa_av *av;
	uint32_t ahn;
	int err;

	av = container_of(resource->av, struct efa_av, util_av.av_fid);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	err = fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len);
	assert_int_equal(err, 0);

	static uint16_t next_qpn = 0;
	raw_addr.qpn = next_qpn++;
	raw_addr.qkey = rand();
	ahn = efa_proto_ep->self_ah->ahn;

	/* Manually insert into implicit AV */
	err = test_av_insert_one_implicit(av, &raw_addr, &implicit_fi_addr);
	assert_int_equal(err, 0);

	peer = test_av_get_peer_implicit(efa_proto_ep, implicit_fi_addr);

	assert_int_equal(efa_proto_peer_implicit_fi_addr(peer), implicit_fi_addr);
	assert_int_equal(efa_proto_peer_av_index(peer), FI_ADDR_NOTAVAIL);
	assert_int_equal(efa_is_same_addr(&raw_addr, efa_av_entry_ep_addr(&efa_proto_av_addr_to_entry_implicit(av, efa_proto_peer_implicit_fi_addr(peer))->efa_av_entry)), 1);

	test_addr = test_av_reverse_lookup_implicit(av, ahn, raw_addr.qpn, NULL);
	assert_int_equal(test_addr, implicit_fi_addr);


	return peer;
}

/**
 * @brief This test fakes a peer in the implicit AV and closes the AV with an
 * implicit peer in it
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_av_implicit(void **state)
{
	struct efa_resource *resource = *state;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	test_av_get_peer_from_implicit_av(resource);
}

/**
 * @brief This test fakes a peer in the implicit AV and verifies that the peer
 * is moved to the explicit AV when fi_av_insert is called
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_av_implicit_to_explicit(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_ep_addr raw_addr, raw_addr_2;
	size_t raw_addr_len = sizeof(struct efa_ep_addr);
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_peer *peer;
	struct efa_av_entry *explicit_entry;
	fi_addr_t implicit_fi_addr, explicit_fi_addr, test_addr;
	struct efa_av *av;
	uint32_t ahn;
	int err;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	av = container_of(resource->av, struct efa_av, util_av.av_fid);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	/* Generate a peer with random QPN and QKEY and insert it into the implicit AV */
	peer = test_av_get_peer_from_implicit_av(resource);
	implicit_fi_addr = efa_proto_peer_implicit_fi_addr(peer);
	assert_non_null(efa_proto_av_addr_to_entry_implicit(av, implicit_fi_addr));

	err = fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len);
	assert_int_equal(err, 0);

	/* Modify the peer and verify that the peer is moved as-is */
	peer->next_msg_id = 355;
	peer->flags |= EFA_PROTO_PEER_IN_BACKOFF;

	/* Insert explicitly */
	raw_addr.qpn = peer->qpn;
	raw_addr.qkey = peer->qkey;
	err = fi_av_insert(resource->av, &raw_addr, 1, &explicit_fi_addr, 0, NULL);
	assert_int_equal(err, 1);
	assert_null(efa_proto_av_addr_to_entry_implicit(av, implicit_fi_addr));
	explicit_entry = efa_av_addr_to_entry(av, explicit_fi_addr);
	assert_non_null(explicit_entry);
	assert_int_equal(efa_proto_peer_av_index(peer), explicit_fi_addr);
	test_av_verify_av_hash_cnt(av, 1, 0, 0, 0);

	err = fi_av_lookup(resource->av, explicit_fi_addr, &raw_addr_2, &raw_addr_len);
	assert_int_equal(err, 0);
	assert_int_equal(efa_is_same_addr(&raw_addr, &raw_addr_2), 1);

	peer = efa_proto_ep_get_peer_explicit(efa_proto_ep, explicit_fi_addr);
	assert_int_equal(efa_proto_peer_av_index(peer), explicit_fi_addr);
	assert_int_equal(efa_proto_peer_implicit_fi_addr(peer), FI_ADDR_NOTAVAIL);
	assert_int_equal(efa_is_same_addr(&raw_addr, efa_av_entry_ep_addr(efa_av_addr_to_entry(av, efa_proto_peer_av_index(peer)))), 1);

	ahn = efa_proto_ep->self_ah->ahn;
	test_addr = efa_proto_av_reverse_lookup(av, ahn, raw_addr.qpn, NULL);
	assert_int_equal(test_addr, explicit_fi_addr);

	/* Verify the manually set peer properties above */
	assert_int_equal(peer->next_msg_id, 355);
	assert_true(peer->flags & EFA_PROTO_PEER_IN_BACKOFF);

	/* Unset the flag to make fi_av_remove easier */
	peer->flags &= ~EFA_PROTO_PEER_IN_BACKOFF;

	err = fi_av_remove(resource->av, &explicit_fi_addr, 1, 0);
	assert_int_equal(err, 0);
	assert_null(efa_av_addr_to_entry(av, explicit_fi_addr));
	test_av_verify_av_hash_cnt(av, 0, 0, 0, 0);
}

static void test_av_implicit_av_verify_lru_list_first_last_elements(
	struct efa_av *av, struct efa_proto_av_entry *first_expected,
	struct efa_proto_av_entry *last_expected)
{
	struct dlist_entry *first_entry, *last_entry;
	struct efa_proto_av_entry *first_actual, *last_actual;

	first_entry = ((struct efa_proto_av *)(av))->implicit_av_lru_list.next;
	last_entry = ((struct efa_proto_av *)(av))->implicit_av_lru_list.prev;

	first_actual = container_of(first_entry, struct efa_proto_av_entry,
					 implicit_av_lru_entry);
	last_actual = container_of(last_entry, struct efa_proto_av_entry,
					implicit_av_lru_entry);

	assert_ptr_equal(first_actual, first_expected);
	assert_ptr_equal(last_actual, last_expected);
}

/**
 * @brief This test inserts three implicit peers and verifies that the last
 * inserted and/or accessed peer is at the tail of the LRU list
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_av_implicit_av_lru_insertion(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_peer *peer0, *peer1, *peer2;
	struct efa_proto_av_entry *entry0, *entry1, *entry2;
	struct efa_ep_addr addr0, addr1, addr2;
	struct efa_av *av;
	fi_addr_t implicit_fi_addr;
	uint32_t ahn;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	av = container_of(resource->av, struct efa_av, util_av.av_fid);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	/* Manually insert first address into implicit AV */
	peer0 = test_av_get_peer_from_implicit_av(resource);
	entry0 = efa_proto_av_addr_to_entry_implicit(av, efa_proto_peer_implicit_fi_addr(peer0));
	addr0 = *efa_av_entry_ep_addr(&entry0->efa_av_entry);
	test_av_verify_av_hash_cnt(av, 0, 0, 1, 0);

	/* Expected LRU list: HEAD->peer0 */
	test_av_implicit_av_verify_lru_list_first_last_elements(av, entry0, entry0);

	/* Manually insert second address into implicit AV */
	peer1 = test_av_get_peer_from_implicit_av(resource);
	entry1 = efa_proto_av_addr_to_entry_implicit(av, efa_proto_peer_implicit_fi_addr(peer1));
	addr1 = *efa_av_entry_ep_addr(&entry1->efa_av_entry);
	test_av_verify_av_hash_cnt(av, 0, 0, 2, 0);

	/* Expected LRU list: HEAD->peer0->peer1 */
	test_av_implicit_av_verify_lru_list_first_last_elements(av, entry0, entry1);

	/* Manually insert third address into implicit AV */
	peer2 = test_av_get_peer_from_implicit_av(resource);
	entry2 = efa_proto_av_addr_to_entry_implicit(av, efa_proto_peer_implicit_fi_addr(peer2));
	addr2 = *efa_av_entry_ep_addr(&entry2->efa_av_entry);
	test_av_verify_av_hash_cnt(av, 0, 0, 3, 0);

	/* Expected LRU list: HEAD->peer0->peer1->peer2 */
	test_av_implicit_av_verify_lru_list_first_last_elements(av, entry0, entry2);


	/* Access peer0 through the CQ read path */
	ahn = efa_proto_ep->self_ah->ahn;
	implicit_fi_addr = test_av_implicit_av_lookup_reverse(
		resource, ahn,
		addr0.qpn);
	assert_int_equal(implicit_fi_addr, 0);

	/* Expected LRU list: HEAD->peer1->peer2->peer0 */
	test_av_implicit_av_verify_lru_list_first_last_elements(av, entry1, entry0);

	/* Access peer2 through the CQ read path */
	ahn = efa_proto_ep->self_ah->ahn;
	implicit_fi_addr = test_av_implicit_av_lookup_reverse(
		resource, ahn,
		addr2.qpn);
	assert_int_equal(implicit_fi_addr, 2);

	/* Expected LRU list: HEAD->peer1->peer0->peer2 */
	test_av_implicit_av_verify_lru_list_first_last_elements(av, entry1, entry2);


	/* Access peer1 through the raw address lookup path */
	implicit_fi_addr = test_av_implicit_av_lookup_raw_addr(
		resource, &addr1);
	assert_int_equal(implicit_fi_addr, 1);
	test_av_verify_av_hash_cnt(av, 0, 0, 3, 0);

	/* Expected LRU list: HEAD->peer0->peer2->peer1 */
	test_av_implicit_av_verify_lru_list_first_last_elements(av, entry0, entry1);

	/* Access peer2 through the raw address lookup path */
	implicit_fi_addr = test_av_implicit_av_lookup_raw_addr(
		resource, &addr2);
	assert_int_equal(implicit_fi_addr, 2);
	test_av_verify_av_hash_cnt(av, 0, 0, 3, 0);

	/* Expected LRU list: HEAD->peer0->peer1->peer2 */
	test_av_implicit_av_verify_lru_list_first_last_elements(av, entry0, entry2);
}

/**
 * @brief This test sets the implicit AV size to 2 and inserts four implicit
 * peers. It verifies that the least recently used peer is evicted.
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_av_implicit_av_lru_eviction(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_peer *peer0, *peer1, *peer2, *peer3;
	struct efa_ep_addr_hashable *efa_ep_addr_hashable;
	struct efa_proto_av_entry *entry0, *entry1, *entry2, *entry3;
	struct efa_ep_addr addr0, addr1, addr2;
	struct efa_av *av;
	fi_addr_t implicit_fi_addr;
	uint32_t ahn;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	av = container_of(resource->av, struct efa_av, util_av.av_fid);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	/* Modify implicit AV size */
	((struct efa_proto_av *)(av))->implicit_av_size = 2;

	/* Manually insert first address into implicit AV */
	peer0 = test_av_get_peer_from_implicit_av(resource);
	entry0 = efa_proto_av_addr_to_entry_implicit(av, efa_proto_peer_implicit_fi_addr(peer0));
	addr0 = *efa_av_entry_ep_addr(&entry0->efa_av_entry);
	test_av_verify_av_hash_cnt(av, 0, 0, 1, 0);

	/* Expected LRU list: HEAD->peer0 */
	test_av_implicit_av_verify_lru_list_first_last_elements(av, entry0, entry0);

	/* Manually insert second address into implicit AV */
	peer1 = test_av_get_peer_from_implicit_av(resource);
	entry1 = efa_proto_av_addr_to_entry_implicit(av, efa_proto_peer_implicit_fi_addr(peer1));
	addr1 = *efa_av_entry_ep_addr(&entry1->efa_av_entry);
	test_av_verify_av_hash_cnt(av, 0, 0, 2, 0);

	/* Expected LRU list: HEAD->peer0->peer1 */
	test_av_implicit_av_verify_lru_list_first_last_elements(av, entry0, entry1);

	/* Access peer0 through the CQ read path */
	ahn = efa_proto_ep->self_ah->ahn;
	implicit_fi_addr = test_av_implicit_av_lookup_reverse(
		resource, ahn,
		addr0.qpn);
	assert_int_equal(implicit_fi_addr, 0);

	/* Expected LRU list: HEAD->peer1->peer0 */
	test_av_implicit_av_verify_lru_list_first_last_elements(av, entry1, entry0);

	/* Manually insert third address into implicit AV */
	/* peer1 is evicted next: copy its address as it is right before eviction */
	addr1 = *efa_av_entry_ep_addr(&entry1->efa_av_entry);
	peer2 = test_av_get_peer_from_implicit_av(resource);
	entry2 = efa_proto_av_addr_to_entry_implicit(av, efa_proto_peer_implicit_fi_addr(peer2));
	addr2 = *efa_av_entry_ep_addr(&entry2->efa_av_entry);
	test_av_verify_av_hash_cnt(av, 0, 0, 2, 0);

	/* Expected LRU list: HEAD->peer0->peer2 */
	test_av_implicit_av_verify_lru_list_first_last_elements(av, entry0, entry2);

	/* Verify that peer1 is evicted and added to the evicted hashmap */
	assert_int_equal(HASH_CNT(hh, ((struct efa_proto_av *)(av))->evicted_peers_hashset), 1);
	HASH_FIND(hh, ((struct efa_proto_av *)(av))->evicted_peers_hashset, &addr1,
		  sizeof(struct efa_ep_addr), efa_ep_addr_hashable);
	assert_non_null(efa_ep_addr_hashable);
	assert_int_equal(efa_is_same_addr(&addr1,
					  &efa_ep_addr_hashable->addr),
			 1);

	/* Access peer0 through the raw address lookup path */
	implicit_fi_addr = test_av_implicit_av_lookup_raw_addr(
		resource, &addr0);
	assert_int_equal(implicit_fi_addr, 0);
	test_av_verify_av_hash_cnt(av, 0, 0, 2, 0);

	/* Expected LRU list: HEAD->peer2->peer0 */
	test_av_implicit_av_verify_lru_list_first_last_elements(av, entry2, entry0);

	/* Manually insert fourth address into implicit AV */
	/* peer2 is evicted next: copy its address as it is right before eviction */
	addr2 = *efa_av_entry_ep_addr(&entry2->efa_av_entry);
	peer3 = test_av_get_peer_from_implicit_av(resource);
	entry3 = efa_proto_av_addr_to_entry_implicit(av, efa_proto_peer_implicit_fi_addr(peer3));
	test_av_verify_av_hash_cnt(av, 0, 0, 2, 0);

	/* Verify that peer2 is evicted and added to the evicted hashmap */
	assert_int_equal(HASH_CNT(hh, ((struct efa_proto_av *)(av))->evicted_peers_hashset), 2);
	HASH_FIND(hh, ((struct efa_proto_av *)(av))->evicted_peers_hashset, &addr2,
		  sizeof(struct efa_ep_addr), efa_ep_addr_hashable);
	assert_non_null(efa_ep_addr_hashable);
	assert_int_equal(efa_is_same_addr(&addr2,
					  &efa_ep_addr_hashable->addr),
			 1);

	/* Expected LRU list: HEAD->peer0->peer3 */
	test_av_implicit_av_verify_lru_list_first_last_elements(av, entry0, entry3);
}

/**
 * @brief This test tests the implicit_refcnt and explicit_refcnt fields of AH
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_ah_refcnt(void **state)
{
	struct efa_resource *resource = *state;
	fi_addr_t fi_addr;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(struct efa_ep_addr);
	struct efa_proto_ep *efa_proto_ep;
	struct efa_domain *efa_domain;
	struct efa_proto_peer *peer;
	struct efa_av *av;
	struct efa_ah *efa_ah = NULL;
	int err;

	int allowed_ahs = 1;

	g_efa_unit_test_mocks.ibv_create_ah = &efa_mock_ibv_create_ah_dont_create_self_ah;
	g_efa_unit_test_mocks.ibv_destroy_ah = &efa_mock_ibv_destroy_ah_dont_create_self_ah;
	g_efa_unit_test_mocks.efa_proto_ah_alloc = &efa_mock_efa_proto_ah_alloc_dont_create_self_ah;
	g_efa_unit_test_mocks.efa_proto_ah_release = &efa_mock_efa_proto_ah_release_dont_create_self_ah;

	g_self_ah_cnt = 1;
	g_ibv_ah_limit = g_self_ah_cnt + allowed_ahs;
	assert_int_equal(g_ibv_ah_cnt, 0);

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	efa_domain = container_of(resource->domain, struct efa_domain, util_domain.domain_fid);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);
	av = container_of(resource->av, struct efa_av, util_av.av_fid);

	/* Self AH creation will update g_ibv_ah_cnt but will not actually create AH */
	assert_int_equal(g_ibv_ah_cnt, 1);

	err = fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len);
	assert_int_equal(err, 0);
	assert_int_equal(HASH_CNT(hh, efa_domain->ah_map), 0);

	/* Manually insert into implicit AV */
	err = test_av_insert_one_implicit(av, &raw_addr, &fi_addr);
	assert_int_equal(err, 0);

	peer = test_av_get_peer_implicit(efa_proto_ep, fi_addr);

	efa_ah = peer->ah;

	assert_int_equal(g_ibv_ah_cnt, 2);

	assert_int_equal(HASH_CNT(hh, efa_domain->ah_map), 1);
	assert_int_equal(((struct efa_proto_ah *)(efa_ah))->explicit_refcnt, 0);
	assert_int_equal(((struct efa_proto_ah *)(efa_ah))->implicit_refcnt, 1);

	/* Move implicit AV entry to explicit AV entry */
	err = fi_av_insert(resource->av, &raw_addr, 1, &fi_addr, 0, NULL);
	assert_int_equal(err, 1);

	assert_int_equal(g_ibv_ah_cnt, 2);

	assert_int_equal(HASH_CNT(hh, efa_domain->ah_map), 1);
	assert_int_equal(((struct efa_proto_ah *)(efa_ah))->explicit_refcnt, 1);
	assert_int_equal(((struct efa_proto_ah *)(efa_ah))->implicit_refcnt, 0);

	err = fi_av_remove(resource->av, &fi_addr, 1, 0);
	assert_int_equal(err, 0);

	assert_int_equal(HASH_CNT(hh, efa_domain->ah_map), 0);

	/* Only the self AH should be left */
	assert_int_equal(g_ibv_ah_cnt, 1);
}

/**
 * @brief This test inserts one implicit AV entry and verifies that the
 * implicitly created AH is evicted when an explicit AV entry is inserted. It
 * requires at least 2 NICs because ibv_create_ah only works for valid GIDs.
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_ah_lru_eviction_impl(bool explicit)
{
	fi_addr_t fi_addr;
	struct efa_ep_addr raw_addr[2] = {0};
	size_t raw_addr_len = sizeof(struct efa_ep_addr);
	struct fid_fabric *fabric_fid[2];
	struct fid_domain *domain_fid[2];
	struct fid_ep *ep_fid[2];
	struct fid_cq *cq_fid[2];
	struct fid_av *av_fid[2];
	struct efa_domain *efa_domain[2];
	struct efa_proto_ep *efa_proto_ep[2];
	struct efa_proto_peer *peer;
	struct efa_av *efa_av[2];
	struct efa_ah *efa_ah = NULL;
	int err;
	struct fi_av_attr av_attr = {0};
	struct fi_cq_attr cq_attr = {
		.format = FI_CQ_FORMAT_DATA
	};
	struct fi_info *hints, *info, *cur;
	int num_nic = 0;

	int allowed_ahs = 1;

	g_efa_unit_test_mocks.ibv_create_ah = &efa_mock_ibv_create_ah_dont_create_self_ah;
	g_efa_unit_test_mocks.ibv_destroy_ah = &efa_mock_ibv_destroy_ah_dont_create_self_ah;
	g_efa_unit_test_mocks.efa_proto_ah_alloc = &efa_mock_efa_proto_ah_alloc_dont_create_self_ah;
	g_efa_unit_test_mocks.efa_proto_ah_release = &efa_mock_efa_proto_ah_release_dont_create_self_ah;

	hints = efa_unit_test_alloc_hints(FI_EP_RDM, EFA_FABRIC_NAME);
	fi_getinfo(FI_VERSION(2, 0), NULL, NULL, 0, hints, &info);
	for (cur = info; cur; cur = cur->next) {
		num_nic++;
	}

	if (num_nic < 2) {
		fi_freeinfo(info);
		fi_freeinfo(hints);
		return;
	}

	g_self_ah_cnt = 2;
	g_ibv_ah_limit = g_self_ah_cnt + allowed_ahs; /* 2 self AH */
	assert_int_equal(g_ibv_ah_cnt, 0);

	cur = info;
	for (int i = 0; i < 2; i++) {
		err = fi_fabric(cur->fabric_attr, &fabric_fid[i], NULL);
		assert_int_equal(err, 0);

		err = fi_domain(fabric_fid[i], cur, &domain_fid[i], NULL);
		assert_int_equal(err, 0);

		efa_domain[i] = container_of(domain_fid[i], struct efa_domain, util_domain.domain_fid);

		err = fi_av_open(domain_fid[i], &av_attr, &av_fid[i], NULL);
		assert_int_equal(err, 0);

		efa_av[i] = container_of(av_fid[i], struct efa_av, util_av.av_fid);

		err = fi_cq_open(domain_fid[i], &cq_attr, &cq_fid[i], NULL);
		assert_int_equal(err, 0);

		err = fi_endpoint(domain_fid[i], cur, &ep_fid[i], NULL);
		assert_int_equal(err, 0);

		efa_proto_ep[i] = container_of(ep_fid[i], struct efa_proto_ep, base_ep.util_ep.ep_fid);

		fi_ep_bind(ep_fid[i], &av_fid[i]->fid, 0);
		fi_ep_bind(ep_fid[i], &cq_fid[i]->fid, FI_SEND | FI_RECV);

		err = fi_enable(ep_fid[i]);
		assert_int_equal(err, 0);

		err = fi_getname(&ep_fid[i]->fid, &raw_addr[i], &raw_addr_len);
		assert_int_equal(err, 0);

		cur = cur->next;
	}

	assert_int_equal(HASH_CNT(hh, efa_domain[0]->ah_map), 0);

	/* Manually insert into implicit AV in first domain */
	err = test_av_insert_one_implicit(efa_av[0], &raw_addr[0], &fi_addr);
	assert_int_equal(err, 0);

	peer = test_av_get_peer_implicit(efa_proto_ep[0], fi_addr);

	assert_int_equal(HASH_CNT(hh, efa_domain[0]->ah_map), 1);
	efa_ah = peer->ah;
	assert_int_equal(((struct efa_proto_ah *)(efa_ah))->explicit_refcnt, 0);
	assert_int_equal(((struct efa_proto_ah *)(efa_ah))->implicit_refcnt, 1);

	if (explicit) {
		err = fi_av_insert(av_fid[0], &raw_addr[1], 1, &fi_addr, 0, NULL);
		assert_int_equal(err, 1);
		peer = efa_proto_ep_get_peer_explicit(efa_proto_ep[0], fi_addr);
	} else {
		err = test_av_insert_one_implicit(efa_av[0], &raw_addr[1], &fi_addr);
		assert_int_equal(err, 0);
		peer = test_av_get_peer_implicit(efa_proto_ep[0], fi_addr);
	}

	assert_int_equal(HASH_CNT(hh, efa_domain[0]->ah_map), 1);

	efa_ah = peer->ah;
	if (explicit) {
		assert_int_equal(((struct efa_proto_ah *)(efa_ah))->explicit_refcnt, 1);
		assert_int_equal(((struct efa_proto_ah *)(efa_ah))->implicit_refcnt, 0);
	} else {
		assert_int_equal(((struct efa_proto_ah *)(efa_ah))->explicit_refcnt, 0);
		assert_int_equal(((struct efa_proto_ah *)(efa_ah))->implicit_refcnt, 1);
	}

	if (explicit) {
		err = fi_av_remove(av_fid[0], &fi_addr, 1, 0);
		assert_int_equal(err, 0);
		assert_int_equal(HASH_CNT(hh, efa_domain[0]->ah_map), 0);
	}

	for (int i = 0; i < 2; i++) {
		efa_proto_ep[i]->self_ah = NULL;
		fi_close(&ep_fid[i]->fid);
		fi_close(&cq_fid[i]->fid);
		fi_close(&av_fid[i]->fid);
		fi_close(&domain_fid[i]->fid);
		fi_close(&fabric_fid[i]->fid);
	}
	fi_freeinfo(hints);
	fi_freeinfo(info);
}

/**
 * @brief This test inserts one implicit AV entry and verifies that the
 * implicitly created AH is evicted when an explicit AV entry is inserted. It
 * requires at least 2 NICs because ibv_create_ah only works for valid GIDs.
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_ah_lru_eviction_explicit_av_insert(void **state)
{
	test_ah_lru_eviction_impl(true);
}

/**
 * @brief This test inserts one implicit AV entry and verifies that the
 * implicitly created AH is evicted when another implicit AV entry is inserted.
 * It requires at least 2 NICs because ibv_create_ah only works for valid GIDs.
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_ah_lru_eviction_implicit_av_insert(void **state)
{
	test_ah_lru_eviction_impl(false);
}

/**
 * @brief Test proto AV explicit reverse lookup returns correct fi_addr
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_av_rdm_reverse_lookup_explicit(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(struct efa_ep_addr);
	fi_addr_t fi_addr, lookup_addr;
	struct efa_av *av;
	struct efa_proto_ep *efa_proto_ep;
	uint32_t ahn;
	int num_addr;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	av = container_of(resource->av, struct efa_av, util_av.av_fid);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);
	ahn = efa_proto_ep->self_ah->ahn;

	/* Reverse lookup on empty AV should return NOTAVAIL */
	lookup_addr = efa_proto_av_reverse_lookup(av, ahn, 42, NULL);
	assert_int_equal(lookup_addr, FI_ADDR_NOTAVAIL);

	assert_int_equal(fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 42;
	raw_addr.qkey = 0x5678;

	num_addr = fi_av_insert(resource->av, &raw_addr, 1, &fi_addr, 0, NULL);
	assert_int_equal(num_addr, 1);
	test_av_verify_av_hash_cnt(av, 1, 0, 0, 0);

	/* Reverse lookup should find the entry */
	lookup_addr = efa_proto_av_reverse_lookup(av, ahn, 42, NULL);
	assert_int_equal(lookup_addr, fi_addr);

	/* Lookup with wrong QPN should return NOTAVAIL */
	lookup_addr = efa_proto_av_reverse_lookup(av, ahn, 99, NULL);
	assert_int_equal(lookup_addr, FI_ADDR_NOTAVAIL);

	/* After remove, reverse lookup should return FI_ADDR_NOTAVAIL */
	fi_av_remove(resource->av, &fi_addr, 1, 0);
	test_av_verify_av_hash_cnt(av, 0, 0, 0, 0);
	lookup_addr = efa_proto_av_reverse_lookup(av, ahn, 42, NULL);
	assert_int_equal(lookup_addr, FI_ADDR_NOTAVAIL);
}

/**
 * @brief Test that proto AV addr_to_entry returns NULL after entry is removed
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_av_rdm_addr_to_entry_after_remove(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(struct efa_ep_addr);
	fi_addr_t fi_addr;
	struct efa_av *av;
	struct efa_proto_av_entry *entry;
	int num_addr;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	av = container_of(resource->av, struct efa_av, util_av.av_fid);

	/* addr_to_entry on empty AV should return NULL */
	entry = (struct efa_proto_av_entry *) efa_av_addr_to_entry(av, 0);
	assert_null(entry);

	assert_int_equal(fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 99;
	raw_addr.qkey = 0x9999;

	num_addr = fi_av_insert(resource->av, &raw_addr, 1, &fi_addr, 0, NULL);
	assert_int_equal(num_addr, 1);

	/* Entry should be found with correct fields */
	entry = (struct efa_proto_av_entry *) efa_av_addr_to_entry(av, fi_addr);
	assert_non_null(entry);
	assert_non_null(entry->efa_av_entry.ah);
	assert_int_equal(entry->efa_av_entry.fi_addr, fi_addr);
	assert_int_equal(entry->implicit_fi_addr, FI_ADDR_NOTAVAIL);
	assert_int_equal(efa_av_entry_ep_addr(&entry->efa_av_entry)->qpn, 99);
	assert_int_equal(efa_av_entry_ep_addr(&entry->efa_av_entry)->qkey, 0x9999);

	/* Remove and verify entry is no longer valid */
	fi_av_remove(resource->av, &fi_addr, 1, 0);
	entry = (struct efa_proto_av_entry *) efa_av_addr_to_entry(av, fi_addr);
	assert_null(entry);
}

/**
 * @brief Test proto AV insert/remove with peer creation via get_peer
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_av_rdm_insert_remove_with_peer(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(struct efa_ep_addr);
	fi_addr_t fi_addr;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_peer *peer, *peer2;
	struct efa_av *av;
	struct efa_proto_av_entry *entry;
	int num_addr;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	av = container_of(resource->av, struct efa_av, util_av.av_fid);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	assert_int_equal(fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 55;
	raw_addr.qkey = 0x5555;

	num_addr = fi_av_insert(resource->av, &raw_addr, 1, &fi_addr, 0, NULL);
	assert_int_equal(num_addr, 1);
	test_av_verify_av_hash_cnt(av, 1, 0, 0, 0);

	/* Create peer via get_peer */
	peer = efa_proto_ep_get_peer_explicit(efa_proto_ep, fi_addr);
	assert_non_null(peer);
	assert_int_equal(efa_proto_peer_av_index(peer), fi_addr);
	assert_int_equal(efa_proto_peer_implicit_fi_addr(peer), FI_ADDR_NOTAVAIL);
	assert_int_equal(peer->qpn, 55);
	assert_int_equal(peer->qkey, 0x5555);
	assert_ptr_equal(peer->ep, efa_proto_ep);

	/* Peer map lookup should find the same peer */
	peer2 = efa_proto_ep_get_peer_explicit(efa_proto_ep, fi_addr);
	assert_ptr_equal(peer2, peer);

	/* Verify peer map on the ep itself */
	entry = (struct efa_proto_av_entry *) efa_av_addr_to_entry(av, fi_addr);
	assert_non_null(entry);
	assert_ptr_equal(efa_proto_ep_peer_map_lookup(efa_proto_ep->fi_addr_to_peer_map, fi_addr), peer);

	/* Remove — peer is destroyed during av_remove */
	fi_av_remove(resource->av, &fi_addr, 1, 0);
	test_av_verify_av_hash_cnt(av, 0, 0, 0, 0);
}

/**
 * @brief Test proto AV implicit insert followed by explicit insert of same addr
 * verifies the peer moves to the explicit fi_addr and keeps its AH
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_av_implicit_to_explicit_peer_updated(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_peer *implicit_peer, *explicit_peer;
	struct efa_av *av;
	fi_addr_t implicit_fi_addr, explicit_fi_addr;
	struct efa_ah *ah_before;
	int err;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	av = container_of(resource->av, struct efa_av, util_av.av_fid);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	/* Insert implicit peer */
	implicit_peer = test_av_get_peer_from_implicit_av(resource);
	assert_non_null(implicit_peer);
	implicit_fi_addr = efa_proto_peer_implicit_fi_addr(implicit_peer);
	assert_int_equal(efa_proto_peer_av_index(implicit_peer), FI_ADDR_NOTAVAIL);
	assert_int_not_equal(implicit_fi_addr, FI_ADDR_NOTAVAIL);
	test_av_verify_av_hash_cnt(av, 0, 0, 1, 0);

	/* Remember the AH — it should be reused after migration */
	ah_before = implicit_peer->ah;
	assert_non_null(ah_before);

	/* Now insert explicitly with the same address */
	struct efa_ep_addr raw_addr;
	memcpy(&raw_addr, efa_proto_av_addr_to_entry_implicit(av, implicit_fi_addr)->efa_av_entry.ep_addr, EFA_EP_ADDR_LEN);

	err = fi_av_insert(resource->av, &raw_addr, 1, &explicit_fi_addr, 0, NULL);
	assert_int_equal(err, 1);
	test_av_verify_av_hash_cnt(av, 1, 0, 0, 0);

	/* Implicit entry should be gone */
	assert_null(efa_proto_av_addr_to_entry_implicit(av, implicit_fi_addr));

	/* Get peer via explicit addr — should be the same peer with updated fi_addr */
	explicit_peer = efa_proto_ep_get_peer_explicit(efa_proto_ep, explicit_fi_addr);
	assert_non_null(explicit_peer);
	assert_ptr_equal(explicit_peer, implicit_peer);
	assert_int_equal(efa_proto_peer_av_index(explicit_peer), explicit_fi_addr);
	assert_int_equal(efa_proto_peer_implicit_fi_addr(explicit_peer), FI_ADDR_NOTAVAIL);

	/* AH should be the same object (reused, not reallocated) */
	assert_ptr_equal(explicit_peer->ah, ah_before);

	fi_av_remove(resource->av, &explicit_fi_addr, 1, 0);
	test_av_verify_av_hash_cnt(av, 0, 0, 0, 0);
}

/**
 * @brief Test proto AV batch insert of multiple addresses in one fi_av_insert call
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_av_rdm_batch_insert(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_ep_addr raw_addrs[3] = {0};
	size_t raw_addr_len = sizeof(struct efa_ep_addr);
	fi_addr_t fi_addrs[3];
	struct efa_av *av;
	struct efa_proto_av_entry *entry;
	int num_addr, i;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	av = container_of(resource->av, struct efa_av, util_av.av_fid);

	assert_int_equal(fi_getname(&resource->ep->fid, &raw_addrs[0], &raw_addr_len), 0);
	memcpy(&raw_addrs[1], &raw_addrs[0], sizeof(struct efa_ep_addr));
	memcpy(&raw_addrs[2], &raw_addrs[0], sizeof(struct efa_ep_addr));
	raw_addrs[0].qpn = 10; raw_addrs[0].qkey = 0x1000;
	raw_addrs[1].qpn = 11; raw_addrs[1].qkey = 0x1001;
	raw_addrs[2].qpn = 12; raw_addrs[2].qkey = 0x1002;

	num_addr = fi_av_insert(resource->av, raw_addrs, 3, fi_addrs, 0, NULL);
	assert_int_equal(num_addr, 3);

	/* All three should have distinct fi_addrs */
	assert_int_not_equal(fi_addrs[0], fi_addrs[1]);
	assert_int_not_equal(fi_addrs[1], fi_addrs[2]);
	assert_int_not_equal(fi_addrs[0], fi_addrs[2]);

	test_av_verify_av_hash_cnt(av, 3, 0, 0, 0);

	/* Verify each entry is accessible with correct QPN */
	for (i = 0; i < 3; i++) {
		entry = (struct efa_proto_av_entry *) efa_av_addr_to_entry(av, fi_addrs[i]);
		assert_non_null(entry);
		assert_non_null(entry->efa_av_entry.ah);
		assert_int_equal(entry->efa_av_entry.fi_addr, fi_addrs[i]);
		assert_int_equal(efa_av_entry_ep_addr(&entry->efa_av_entry)->qpn, 10 + i);
		assert_int_equal(efa_av_entry_ep_addr(&entry->efa_av_entry)->qkey, 0x1000 + i);
	}

	/* Remove one at a time and verify counts */
	fi_av_remove(resource->av, &fi_addrs[0], 1, 0);
	test_av_verify_av_hash_cnt(av, 2, 0, 0, 0);
	assert_null(efa_av_addr_to_entry(av, fi_addrs[0]));

	fi_av_remove(resource->av, &fi_addrs[1], 1, 0);
	test_av_verify_av_hash_cnt(av, 1, 0, 0, 0);

	fi_av_remove(resource->av, &fi_addrs[2], 1, 0);
	test_av_verify_av_hash_cnt(av, 0, 0, 0, 0);
}

/**
 * @brief Test proto AV remove of non-existent address returns error
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_av_rdm_remove_nonexistent(void **state)
{
	struct efa_resource *resource = *state;
	fi_addr_t bad_addr = 9999;
	fi_addr_t notavail = FI_ADDR_NOTAVAIL;
	int err;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);

	/* Remove with out-of-range fi_addr */
	err = fi_av_remove(resource->av, &bad_addr, 1, 0);
	assert_int_not_equal(err, 0);

	/* Remove with FI_ADDR_NOTAVAIL */
	err = fi_av_remove(resource->av, &notavail, 1, 0);
	assert_int_not_equal(err, 0);
}

/**
 * @brief Test proto AV prv_reverse_av path: insert two addresses with same GID
 * but different QPN/QKEY, remove the first, insert a new one with the same QPN
 * as the first but different QKEY. The old entry should be in prv_reverse_av.
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_av_rdm_prv_reverse_av(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_ep_addr raw_addr1 = {0}, raw_addr2 = {0};
	size_t raw_addr_len = sizeof(struct efa_ep_addr);
	fi_addr_t fi_addr1, fi_addr2;
	struct efa_av *av;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_av_entry *entry1, *entry2;
	fi_addr_t lookup_addr;
	uint32_t ahn;
	int num_addr;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	av = container_of(resource->av, struct efa_av, util_av.av_fid);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);
	ahn = efa_proto_ep->self_ah->ahn;

	assert_int_equal(fi_getname(&resource->ep->fid, &raw_addr1, &raw_addr_len), 0);
	memcpy(&raw_addr2, &raw_addr1, sizeof(struct efa_ep_addr));

	/* Insert first address with qpn=20, qkey=0xAAAA */
	raw_addr1.qpn = 20;
	raw_addr1.qkey = 0xAAAA;
	num_addr = fi_av_insert(resource->av, &raw_addr1, 1, &fi_addr1, 0, NULL);
	assert_int_equal(num_addr, 1);
	test_av_verify_av_hash_cnt(av, 1, 0, 0, 0);

	/* Verify first entry */
	entry1 = (struct efa_proto_av_entry *) efa_av_addr_to_entry(av, fi_addr1);
	assert_non_null(entry1);
	assert_int_equal(efa_av_entry_ep_addr(&entry1->efa_av_entry)->qkey, 0xAAAA);

	/* Reverse lookup should find first entry */
	lookup_addr = efa_proto_av_reverse_lookup(av, ahn, 20, NULL);
	assert_int_equal(lookup_addr, fi_addr1);

	/* Insert second address with same qpn=20 but different qkey=0xBBBB.
	 * This simulates QPN reuse — the first entry moves to prv_reverse_av */
	raw_addr2.qpn = 20;
	raw_addr2.qkey = 0xBBBB;
	num_addr = fi_av_insert(resource->av, &raw_addr2, 1, &fi_addr2, 0, NULL);
	assert_int_equal(num_addr, 1);
	assert_int_not_equal(fi_addr1, fi_addr2);

	/* cur_reverse_av has 1 entry (the latest), prv_reverse_av has 1 (the old) */
	test_av_verify_av_hash_cnt(av, 1, 1, 0, 0);

	/* Verify second entry */
	entry2 = (struct efa_proto_av_entry *) efa_av_addr_to_entry(av, fi_addr2);
	assert_non_null(entry2);
	assert_int_equal(efa_av_entry_ep_addr(&entry2->efa_av_entry)->qkey, 0xBBBB);

	/* Both entries should share the same AH (same GID) */
	assert_ptr_equal(entry1->efa_av_entry.ah, entry2->efa_av_entry.ah);

	/* Reverse lookup without connid should return the current (latest) entry */
	lookup_addr = efa_proto_av_reverse_lookup(av, ahn, 20, NULL);
	assert_int_equal(lookup_addr, fi_addr2);

	/* Remove in reverse order: current entry first, then previous */
	fi_av_remove(resource->av, &fi_addr2, 1, 0);
	test_av_verify_av_hash_cnt(av, 0, 1, 0, 0);

	fi_av_remove(resource->av, &fi_addr1, 1, 0);
	test_av_verify_av_hash_cnt(av, 0, 0, 0, 0);
}

/**
 * @brief Inserting an all-zero GID into the protocol AV must be rejected.
 *
 * efa_av_is_valid_address() returns 0 for all-zero GIDs. fi_av_insert
 * should skip the bad address and return 0 (no address inserted), and
 * the output fi_addr should be FI_ADDR_NOTAVAIL.
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_av_rdm_insert_invalid_address(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_ep_addr zero_addr = {0};
	fi_addr_t fi_addr = 0;
	int err;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);

	zero_addr.qpn = 5;
	zero_addr.qkey = 0x1234;
	/* zero_addr.raw is left all-zero */

	err = fi_av_insert(resource->av, &zero_addr, 1, &fi_addr, 0, NULL);
	assert_int_equal(err, 0);
	assert_int_equal(fi_addr, FI_ADDR_NOTAVAIL);
}

/**
 * @brief With implicit_av_size set to 0 (unbounded mode), the implicit AV
 * never evicts entries.
 *
 * Insert several implicit peers and verify all remain in the LRU list and
 * util_av, and evicted_peers_hashset stays empty.
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_av_implicit_av_unbounded(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_av *av;
	const int num_peers = 10;
	int i;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	av = container_of(resource->av, struct efa_av, util_av.av_fid);

	/* Disable the eviction limit */
	((struct efa_proto_av *)(av))->implicit_av_size = 0;

	for (i = 0; i < num_peers; i++)
		test_av_get_peer_from_implicit_av(resource);

	/* All peers should still be in the implicit AV */
	assert_int_equal(HASH_CNT(hh, ((struct efa_proto_av *)(av))->util_av_implicit.hash), num_peers);
	/* No peer should have been evicted */
	assert_int_equal(HASH_CNT(hh, ((struct efa_proto_av *)(av))->evicted_peers_hashset), 0);
}

/**
 * @brief efa_proto_av_open rejects attr->name and attr->flags (both unsupported)
 *
 * Ensures the early-return error paths in efa_proto_av_open are exercised.
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_av_rdm_open_unsupported_attrs(void **state)
{
	struct efa_resource *resource = *state;
	struct fi_av_attr av_attr = {0};
	struct fid_av *av = NULL;
	int err;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);

	/* attr->name is not supported */
	av_attr.name = "foo";
	err = fi_av_open(resource->domain, &av_attr, &av, NULL);
	assert_int_equal(err, -FI_ENOSYS);
	assert_null(av);
	av_attr.name = NULL;

	/* attr->flags is not supported */
	av_attr.flags = 1;
	err = fi_av_open(resource->domain, &av_attr, &av, NULL);
	assert_int_equal(err, -FI_ENOSYS);
	assert_null(av);
}

/**
 * @brief efa_proto_av_implicit_av_lru_move on a single-element list
 *
 * Insert exactly one implicit peer; the LRU list has exactly one node.
 * Call efa_proto_av_implicit_av_lru_move on it — this exercises the
 * dlist_entry_in_list assertion on the smallest non-empty list.
 *
 * @param[in]	state	struct efa_resource that is managed by the framework
 */
void test_av_implicit_av_lru_move_single(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_peer *peer;
	struct efa_av *av;
	struct efa_proto_av *proto_av;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	av = container_of(resource->av, struct efa_av, util_av.av_fid);
	proto_av = container_of(av, struct efa_proto_av, efa_av);

	peer = test_av_get_peer_from_implicit_av(resource);
	assert_non_null(peer);

	ofi_genlock_lock(&av->domain->util_domain.lock);
	EFA_GENLOCK_LOCK(&proto_av->util_av_implicit.lock, efa_implicit_av_lock_sym);
	efa_proto_av_implicit_av_lru_move(av, efa_proto_av_addr_to_entry_implicit(av, efa_proto_peer_implicit_fi_addr(peer)));
	EFA_GENLOCK_UNLOCK(&proto_av->util_av_implicit.lock, efa_implicit_av_lock_sym);
	ofi_genlock_unlock(&av->domain->util_domain.lock);

	/* Still exactly one entry in the LRU list */
	test_av_implicit_av_verify_lru_list_first_last_elements(
		av, efa_proto_av_addr_to_entry_implicit(av, efa_proto_peer_implicit_fi_addr(peer)),
		efa_proto_av_addr_to_entry_implicit(av, efa_proto_peer_implicit_fi_addr(peer)));
}
