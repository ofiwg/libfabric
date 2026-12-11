/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All
 * rights reserved. */

#include "efa_unit_tests.h"
#include "efa_prov_info.h"
#include "ofi_atomic.h"
#include "proto/efa_proto_pke_nonreq.h"
#include "proto/efa_proto_pke_rta.h"
#include "proto/efa_proto_pke_utils.h"
#include "proto/efa_proto_ope.h"
#include "proto/efa_proto_proto.h"
#include "proto/protocols/efa_proto_proto_atomic.h"
#include "proto/efa_proto_pke_rtm.h"
#include "proto/protocols/efa_proto_proto_eager.h"
#include "proto/protocols/efa_proto_proto_medium.h"
#include "proto/protocols/efa_proto_proto_longcts.h"
#include "proto/protocols/efa_proto_proto_runtread.h"
#include "proto/protocols/efa_proto_proto_zero_copy.h"
#include <errno.h>

/*
 * Sizes for the runt read tests: past the medium threshold so medium declines,
 * and comfortably larger than the runt below so the receiver still has a tail to
 * read -- which is what makes this the runt read protocol rather than a plain
 * multi-packet send.
 */
#define EFA_UNIT_TEST_PROTO_RUNTREAD_LEN 131072
#define EFA_UNIT_TEST_PROTO_RUNT_SIZE	 32768

/*
 * Upper bound for the per-test arrays that snapshot a multi-packet message's
 * packet entries. The runt portion needs ceil(runt_size / (mtu - hdr)) of them,
 * which is a handful for the size above on any EFA device; the tests assert the
 * fit rather than trusting it.
 */
#define EFA_UNIT_TEST_PROTO_MAX_PKES 64

/* Tests from efa_unit_test_proto_select.c */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All
 * rights reserved. */


/**
 * @brief Helper to set up an endpoint, peer, and TXE for protocol selection
 * tests.
 *
 * Returns the efa_proto_ep. Caller must provide a peer_addr output and a
 * pre-allocated txe pointer output.
 */
static struct efa_proto_ep *setup_proto_select_test(struct efa_resource *resource,
						  fi_addr_t *peer_addr)
{
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	struct efa_proto_ep *ep;

	efa_unit_test_resource_construct_rdm_shm_disabled(resource);

	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	assert_int_equal(
		fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 1;
	raw_addr.qkey = 0x1234;
	assert_int_equal(
		fi_av_insert(resource->av, &raw_addr, 1, peer_addr, 0, NULL),
		1);

	return ep;
}

/**
 * @brief Test that eager protocol is selected for small messages.
 */
void test_proto_select_eager_for_small_msg(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *ep;
	struct efa_proto_peer *peer;
	struct efa_proto_ope *txe;
	struct efa_proto_protocol *proto = NULL;
	fi_addr_t peer_addr;
	struct fi_msg msg = {0};
	struct iovec iov;

	ep = setup_proto_select_test(resource, &peer_addr);
	peer = efa_proto_ep_get_peer_explicit(ep, peer_addr);
	peer->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;

	iov.iov_base = NULL;
	iov.iov_len = 64; /* Small message, fits in eager */
	efa_unit_test_construct_msg(&msg, &iov, 1, peer_addr, NULL, 0, NULL);

	txe = ofi_buf_alloc(ep->base_ep.txe_pool);
	assert_non_null(txe);

	efa_proto_proto_select_send_protocol(ep, peer, &msg, ofi_op_msg, 0, txe,
					   &proto);
	assert_non_null(proto);
	assert_ptr_equal(proto, &efa_proto_protocol_eager);

	ofi_buf_free(txe);
}

/**
 * @brief Test that zero-length messages select eager protocol.
 */
void test_proto_select_eager_for_zero_len_msg(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *ep;
	struct efa_proto_peer *peer;
	struct efa_proto_ope *txe;
	struct efa_proto_protocol *proto = NULL;
	fi_addr_t peer_addr;
	struct fi_msg msg = {0};
	struct iovec iov;

	ep = setup_proto_select_test(resource, &peer_addr);
	peer = efa_proto_ep_get_peer_explicit(ep, peer_addr);
	peer->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;

	iov.iov_base = NULL;
	iov.iov_len = 0;
	efa_unit_test_construct_msg(&msg, &iov, 1, peer_addr, NULL, 0, NULL);

	txe = ofi_buf_alloc(ep->base_ep.txe_pool);
	assert_non_null(txe);

	efa_proto_proto_select_send_protocol(ep, peer, &msg, ofi_op_msg, 0, txe,
					   &proto);
	assert_ptr_equal(proto, &efa_proto_protocol_eager);

	ofi_buf_free(txe);
}

/**
 * @brief Test that medium rejects zero-length messages with forced bounds.
 */
void test_proto_medium_rejects_zero_len_msg(void **state)
{
	struct efa_proto_protocol proto = efa_proto_protocol_medium;
	struct efa_proto_ope txe = {0};

	(void) state;
	proto.min_size[FI_HMEM_SYSTEM] = 0;
	proto.max_size[FI_HMEM_SYSTEM] = SIZE_MAX;

	assert_false(proto.can_use_protocol(
		&proto, &txe, EFA_PROTO_MEDIUM_MSGRTM_PKT, 0,
		FI_HMEM_SYSTEM, false));
}

/**
 * @brief Test that eager construct_tx_pkes produces exactly 1 PKE with
 * the correct callback set.
 */
void test_proto_eager_construct_pkes_single_pke(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_buff send_buff;
	struct efa_proto_ep *ep;
	struct efa_proto_peer *peer;
	struct efa_proto_ope *txe;
	struct efa_proto_protocol *proto = NULL;
	fi_addr_t peer_addr;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	struct fi_msg msg = {0};
	struct iovec iov;
	int err;
	uint64_t pke_send_flags;

	efa_unit_test_resource_construct_rdm_shm_disabled(resource);
	efa_unit_test_buff_construct(&send_buff, resource, 64);

	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	assert_int_equal(
		fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 1;
	raw_addr.qkey = 0x1234;
	assert_int_equal(
		fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL),
		1);

	peer = efa_proto_ep_get_peer_explicit(ep, peer_addr);
	peer->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;

	iov.iov_base = send_buff.buff;
	iov.iov_len = send_buff.size;
	efa_unit_test_construct_msg(&msg, &iov, 1, peer_addr, NULL, 0,
				    (void **) &send_buff.mr);

	txe = ofi_buf_alloc(ep->base_ep.txe_pool);
	assert_non_null(txe);

	/*
	 * Fill the TXE as generic_send would before calling construct_tx_pkes.
	 * The selection step is what populates txe->req_pkt_type, txe->desc[]
	 * and the MR generation snapshot, all of which construct_tx_pkes()
	 * reads, so run it rather than setting up a subset by hand: a freshly
	 * allocated txe_pool slot holds whatever its previous occupant left
	 * behind.
	 */
	efa_proto_proto_select_send_protocol(ep, peer, &msg, ofi_op_msg, 0, txe,
					   &proto);
	assert_ptr_equal(proto, &efa_proto_protocol_eager);
	efa_proto_proto_txe_fill(txe, ep, peer, &msg, ofi_op_msg, 0, 0, 0, proto);
	txe->msg_id = peer->next_msg_id++;

	err = efa_proto_protocol_eager.construct_tx_pkes(ep, txe,
							 &pke_send_flags);
	assert_int_equal(err, 0);
	assert_int_equal(ep->send_pkt_entry_vec_size, 1);
	assert_non_null(ep->send_pkt_entry_vec[0]);
	assert_non_null(ep->send_pkt_entry_vec[0]->handle_pke);
	assert_ptr_equal(ep->send_pkt_entry_vec[0]->ope, txe);

	/* Clean up */
	efa_proto_pke_release_tx(ep->send_pkt_entry_vec[0]);
	efa_proto_txe_release(txe);
	efa_unit_test_buff_destruct(&send_buff);
}

#define EFA_UNIT_TEST_MAX_HMEM_COPIES 4
static int g_hmem_copy_count;
static enum fi_hmem_iface g_hmem_copy_iface[EFA_UNIT_TEST_MAX_HMEM_COPIES];
static size_t g_hmem_copy_size[EFA_UNIT_TEST_MAX_HMEM_COPIES];

/* Record the interface of each copy; the "device" buffer is host memory. */
static ssize_t efa_mock_ofi_copy_from_hmem_iov_record_iface(
	void *dest, size_t size, enum fi_hmem_iface hmem_iface, uint64_t device,
	const struct iovec *hmem_iov, size_t hmem_iov_count,
	uint64_t hmem_iov_offset)
{
	if (g_hmem_copy_count < EFA_UNIT_TEST_MAX_HMEM_COPIES) {
		g_hmem_copy_iface[g_hmem_copy_count] = hmem_iface;
		g_hmem_copy_size[g_hmem_copy_count] = size;
	}
	g_hmem_copy_count++;
	return __real_ofi_copy_from_hmem_iov(dest, size, FI_HMEM_SYSTEM, 0,
					     hmem_iov, hmem_iov_count,
					     hmem_iov_offset);
}

/**
 * @brief A send of a host buffer followed by a device buffer, whose packet
 * data spans both, copies each buffer into the packet with the interface of
 * its own memory registration instead of the first buffer's.
 */
void test_proto_eager_construct_pkes_host_then_device_iov(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *ep;
	struct efa_proto_peer *peer;
	struct efa_proto_ope *txe;
	struct efa_proto_pke *pke;
	struct efa_proto_protocol *proto = NULL;
	struct efa_proto_mr dev_mr;
	fi_addr_t peer_addr;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	struct fi_msg msg = {0};
	struct iovec iov[2];
	void *desc[2];
	char head[24], payload[256];
	size_t hdr_size;
	int err;
	uint64_t pke_send_flags;

	efa_unit_test_resource_construct_rdm_shm_disabled(resource);
	memset(head, 0x5a, sizeof(head));
	memset(payload, 0xa5, sizeof(payload));
	/* a registration of device memory, as far as the copy can tell */
	memset(&dev_mr, 0, sizeof(dev_mr));
	dev_mr.efa_mr.iface = FI_HMEM_CUDA;

	g_hmem_copy_count = 0;
	g_efa_unit_test_mocks.ofi_copy_from_hmem_iov =
		efa_mock_ofi_copy_from_hmem_iov_record_iface;

	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	assert_int_equal(
		fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 1;
	raw_addr.qkey = 0x1234;
	assert_int_equal(
		fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL),
		1);

	peer = efa_proto_ep_get_peer_explicit(ep, peer_addr);
	peer->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;

	iov[0].iov_base = head;
	iov[0].iov_len = sizeof(head);
	iov[1].iov_base = payload;
	iov[1].iov_len = sizeof(payload);
	desc[0] = NULL;
	desc[1] = &dev_mr;
	efa_unit_test_construct_msg(&msg, iov, 2, peer_addr, NULL, 0, desc);

	txe = ofi_buf_alloc(ep->base_ep.txe_pool);
	assert_non_null(txe);
	efa_proto_proto_select_send_protocol(ep, peer, &msg, ofi_op_msg, 0, txe,
					   &proto);
	assert_ptr_equal(proto, &efa_proto_protocol_eager);
	efa_proto_proto_txe_fill(txe, ep, peer, &msg, ofi_op_msg, 0, 0, 0, proto);
	txe->msg_id = peer->next_msg_id++;

	err = efa_proto_protocol_eager.construct_tx_pkes(ep, txe,
							 &pke_send_flags);
	assert_int_equal(err, 0);
	assert_int_equal(ep->send_pkt_entry_vec_size, 1);
	pke = ep->send_pkt_entry_vec[0];
	assert_non_null(pke);

	/* one copy per buffer, each with its own interface */
	assert_int_equal(g_hmem_copy_count, 2);
	assert_int_equal(g_hmem_copy_iface[0], FI_HMEM_SYSTEM);
	assert_int_equal(g_hmem_copy_size[0], sizeof(head));
	assert_int_equal(g_hmem_copy_iface[1], FI_HMEM_CUDA);
	assert_int_equal(g_hmem_copy_size[1], sizeof(payload));

	/* both buffers are in wiredata, after the request header */
	hdr_size = efa_proto_pke_get_req_hdr_size(pke);
	assert_ptr_equal(pke->payload, pke->wiredata + hdr_size);
	assert_int_equal(pke->payload_size, sizeof(head) + sizeof(payload));
	assert_memory_equal(pke->wiredata + hdr_size, head, sizeof(head));
	assert_memory_equal(pke->wiredata + hdr_size + sizeof(head), payload,
			    sizeof(payload));

	efa_proto_pke_release_tx(pke);
	efa_proto_txe_release(txe);
}

/**
 * @brief Test that eager send completion callback releases TXE and PKE
 * for non-DC messages.
 */
void test_proto_eager_send_completion_releases_txe(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_buff send_buff;
	struct efa_proto_ep *ep;
	struct efa_proto_peer *peer;
	struct efa_proto_pke *pkt_entry;
	fi_addr_t peer_addr;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	int err;

	efa_unit_test_resource_construct_rdm_shm_disabled(resource);
	efa_unit_test_buff_construct(&send_buff, resource, 64);

	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	assert_int_equal(
		fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 1;
	raw_addr.qkey = 0x1234;
	assert_int_equal(
		fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL),
		1);

	peer = efa_proto_ep_get_peer_explicit(ep, peer_addr);
	peer->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;

	/* Mock efa_qp_post_send to succeed */
	g_efa_unit_test_mocks.efa_qp_post_send =
		&efa_mock_efa_qp_post_send_return_mock;
	will_return_int_maybe(efa_mock_efa_qp_post_send_return_mock, 0);

	/* Send a message via fi_send */
	err = fi_send(resource->ep, send_buff.buff, send_buff.size,
		      fi_mr_desc(send_buff.mr), peer_addr, NULL);
	assert_int_equal(err, 0);
	assert_int_equal(efa_unit_test_get_ope_list_length(ep, EFA_PROTO_TXE), 1);

	/* Get the TXE and PKE */
	pkt_entry = ep->send_pkt_entry_vec[0];
	assert_non_null(pkt_entry->handle_pke);

	/* Simulate send completion: record_tx_op_completed + callback */
	efa_proto_ep_record_tx_op_completed(ep, pkt_entry);
	pkt_entry->handle_pke(pkt_entry);

	/* TXE should be released */
	assert_int_equal(efa_unit_test_get_ope_list_length(ep, EFA_PROTO_TXE), 0);

	efa_unit_test_buff_destruct(&send_buff);
}

/**
 * @brief Test that eager assigns msg_id from peer->next_msg_id.
 */
void test_proto_eager_assigns_msg_id(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_buff send_buff;
	struct efa_proto_ep *ep;
	struct efa_proto_peer *peer;
	fi_addr_t peer_addr;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	uint32_t initial_msg_id;
	int err;

	efa_unit_test_resource_construct_rdm_shm_disabled(resource);
	efa_unit_test_buff_construct(&send_buff, resource, 64);

	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	assert_int_equal(
		fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 1;
	raw_addr.qkey = 0x1234;
	assert_int_equal(
		fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL),
		1);

	peer = efa_proto_ep_get_peer_explicit(ep, peer_addr);
	peer->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;
	initial_msg_id = peer->next_msg_id;

	g_efa_unit_test_mocks.efa_qp_post_send =
		&efa_mock_efa_qp_post_send_return_mock;
	will_return_int_maybe(efa_mock_efa_qp_post_send_return_mock, 0);

	err = fi_send(resource->ep, send_buff.buff, send_buff.size,
		      fi_mr_desc(send_buff.mr), peer_addr, NULL);
	assert_int_equal(err, 0);

	/* msg_id should have been assigned and next_msg_id incremented */
	struct efa_proto_ope *txe =
		efa_unit_test_get_first_ope(ep, EFA_PROTO_TXE);
	assert_int_equal(txe->msg_id, initial_msg_id);
	assert_int_equal(peer->next_msg_id, initial_msg_id + 1);

	efa_unit_test_buff_destruct(&send_buff);
}

/**
 * @brief Test that a send is queued before handshake and dequeued after
 * handshake completes when the peer may have zero-copy mode enabled.
 */
void test_proto_eager_queue_dequeue_handshake(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_buff send_buff;
	struct efa_proto_ep *ep;
	struct efa_proto_peer *peer;
	struct efa_proto_ope *txe[3];
	struct efa_proto_pke *pkt_entry;
	struct fi_cq_err_entry err_entry = {0};
	fi_addr_t peer_addr;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	uint32_t initial_msg_id;
	int submitted_before_abort;
	size_t i;

	efa_unit_test_resource_construct_rdm_shm_disabled(resource);
	efa_unit_test_buff_construct(&send_buff, resource, 64);
	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	assert_int_equal(
		fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 1;
	raw_addr.qkey = 0x1234;
	assert_int_equal(
		fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL),
		1);

	peer = efa_proto_ep_get_peer_explicit(ep, peer_addr);
	peer->flags &= ~EFA_PROTO_PEER_HANDSHAKE_RECEIVED;
	ep->peer_may_have_zcpy_rx = true;
	initial_msg_id = peer->next_msg_id;

	g_efa_unit_test_mocks.efa_qp_post_send =
		&efa_mock_efa_qp_post_send_return_mock;
	will_return_int(efa_mock_efa_qp_post_send_return_mock, 0);
	for (i = 0; i < ARRAY_SIZE(txe); i++) {
		assert_int_equal(
			fi_send(resource->ep, send_buff.buff, send_buff.size,
				fi_mr_desc(send_buff.mr), peer_addr, NULL),
			0);
		txe[i] = container_of(ep->ope_queued_list.prev,
				      struct efa_proto_ope, queued_entry);
		assert_true(txe[i]->internal_flags &
			    EFA_PROTO_OPE_QUEUED_BEFORE_HANDSHAKE);
	}

	assert_int_equal(peer->next_msg_id, initial_msg_id);

	/* Retire the handshake trigger before processing the queued sends. */
	efa_proto_pke_handle_send_completion(
		efa_proto_cq_get_pke_from_wr_id_solicited(
			(uintptr_t) g_ibv_submitted_wr_id_vec[0]));
	peer->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;

	will_return_int(efa_mock_efa_qp_post_send_return_mock, EIO);
	assert_int_equal(efa_proto_ope_process_queued_ope(txe[0]), -FI_EIO);
	assert_int_equal(peer->next_msg_id, initial_msg_id);

	will_return_int(efa_mock_efa_qp_post_send_return_mock, EAGAIN);
	assert_int_equal(efa_proto_ope_process_queued_ope(txe[1]), -FI_EAGAIN);
	assert_int_equal(peer->next_msg_id, initial_msg_id);
	will_return_int(efa_mock_efa_qp_post_send_return_mock, 0);
	assert_int_equal(efa_proto_ope_process_queued_ope(txe[2]), 0);
	assert_false(txe[2]->internal_flags &
		     EFA_PROTO_OPE_QUEUED_BEFORE_HANDSHAKE);
	assert_int_equal(peer->next_msg_id, initial_msg_id + 1);
	pkt_entry = ep->send_pkt_entry_vec[0];
	assert_int_equal(efa_proto_pke_get_rtm_msg_id(pkt_entry), initial_msg_id);
	peer->extra_info[0] |= EFA_PROTO_EXTRA_FEATURE_PEER_ERROR;
	submitted_before_abort = g_ibv_submitted_wr_id_cnt;
	txe[1]->desc_gen[0] = txe[1]->desc_gen[0] == 1 ? 2 : 1;
	assert_int_equal(efa_proto_ope_process_queued_ope(txe[1]), -FI_ECANCELED);
	assert_int_equal(g_ibv_submitted_wr_id_cnt, submitted_before_abort);
	assert_int_equal(peer->next_msg_id, initial_msg_id + 1);
	assert_int_equal(ep->ope_queued_before_handshake_cnt, 0);
	assert_true(dlist_empty(&ep->ope_queued_list));

	assert_int_equal(fi_cq_readerr(resource->cq, &err_entry, 0), 1);
	assert_int_equal(err_entry.err, FI_EIO);
	assert_int_equal(err_entry.prov_errno, FI_EFA_ERR_PKT_POST);
	memset(&err_entry, 0, sizeof(err_entry));
	assert_int_equal(fi_cq_readerr(resource->cq, &err_entry, 0), 1);
	assert_int_equal(err_entry.err, FI_ECANCELED);
	assert_int_equal(err_entry.prov_errno, FI_EFA_ERR_PEER_ABORTED);
	efa_proto_pke_handle_send_completion(pkt_entry);
	assert_int_equal(efa_unit_test_get_ope_list_length(ep, EFA_PROTO_TXE), 0);
	efa_unit_test_buff_destruct(&send_buff);
}

/**
 * @brief An eager txe queued before the handshake survives the MR generation
 *        check when it is reposted.
 *
 * efa_proto_ope_process_queued_ope() gates the repost on
 * efa_proto_mr_gen_check_ope(), which asserts the dispatch-time snapshot in
 * ope->desc_gen[] was initialized and compares it against the live MR
 * generation. The TXE setup must take that snapshot, exactly as
 * efa_proto_txe_construct() does; otherwise the check reads a stale value from
 * the recycled ope pool slot and cancels a healthy transfer with a spurious
 * FI_EFA_ERR_PEER_ABORTED.
 */
void test_proto_eager_queued_before_handshake_survives_mr_gen_check(
	void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_buff send_buff;
	struct efa_proto_ep *ep;
	struct efa_proto_peer *peer;
	struct efa_proto_ope *txe;
	struct fi_cq_tagged_entry cq_entry;
	struct fi_cq_err_entry err_entry;
	fi_addr_t peer_addr;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	unsigned int i;
	int ret;

	efa_unit_test_resource_construct_rdm_shm_disabled(resource);
	efa_unit_test_buff_construct(&send_buff, resource, 64);

	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	assert_int_equal(
		fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 1;
	raw_addr.qkey = 0x1234;
	assert_int_equal(
		fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL),
		1);

	peer = efa_proto_ep_get_peer_explicit(ep, peer_addr);
	peer->flags &= ~EFA_PROTO_PEER_HANDSHAKE_RECEIVED;
	ep->peer_may_have_zcpy_rx = true;

	/* Let every post succeed; see test_proto_eager_queue_dequeue_handshake. */
	g_efa_unit_test_mocks.efa_qp_post_send =
		&efa_mock_efa_qp_post_send_return_mock;
	will_return_int_always(efa_mock_efa_qp_post_send_return_mock, 0);

	/* The send is queued because the handshake has not arrived yet. */
	ret = fi_send(resource->ep, send_buff.buff, send_buff.size,
		      fi_mr_desc(send_buff.mr), peer_addr, NULL);
	assert_int_equal(ret, 0);
	assert_int_equal(ep->ope_queued_before_handshake_cnt, 1);

	txe = container_of(ep->ope_queued_list.next, struct efa_proto_ope,
			   queued_entry);

	/*
	 * The MR generation snapshot must be populated, and must match the
	 * live generation of every source MR -- the transfer is healthy.
	 */
	for (i = 0; i < txe->iov_count; i++) {
		if (!txe->desc[i])
			break;
		assert_true(efa_proto_mr_gen_value_is_valid(txe->desc_gen[i]));
	}
	assert_true(efa_proto_mr_gen_check_ope(txe));

	/* Handshake arrives; the queued send is reposted, not canceled. */
	peer->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;

	ret = fi_cq_read(resource->cq, &cq_entry, 1);
	assert_int_equal(ret, -FI_EAGAIN);

	assert_int_equal(ep->ope_queued_before_handshake_cnt, 0);
	assert_true(dlist_empty(&ep->ope_queued_list));

	/* No error completion: the repost must not be mistaken for an abort. */
	memset(&err_entry, 0, sizeof(err_entry));
	assert_int_equal(fi_cq_readerr(resource->cq, &err_entry, 0), -FI_EAGAIN);

	efa_unit_test_buff_destruct(&send_buff);
}

/**
 * @brief A failure inside the eager construct_tx_pkes rolls peer->next_msg_id
 *        back by exactly one.
 *
 * The txe is owned by efa_proto_msg_generic_send(), which releases it and rolls
 * back the msg_id when posting fails. construct_tx_pkes() must therefore not
 * do the same cleanup itself: doing so releases a pooled txe twice and
 * decrements next_msg_id twice, desynchronizing the per-peer message sequence
 * the receiver's reorder window depends on.
 */
void test_proto_eager_construct_pkes_failure_rolls_back_msg_id(
	void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_buff send_buff;
	struct efa_proto_ep *ep;
	struct efa_proto_peer *peer;
	fi_addr_t peer_addr;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	uint32_t initial_msg_id;
	int ret;

	efa_unit_test_resource_construct_rdm_shm_disabled(resource);
	efa_unit_test_buff_construct(&send_buff, resource, 64);

	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	assert_int_equal(
		fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 1;
	raw_addr.qkey = 0x1234;
	assert_int_equal(
		fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL),
		1);

	peer = efa_proto_ep_get_peer_explicit(ep, peer_addr);
	peer->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;
	initial_msg_id = peer->next_msg_id;

	/* Fail the device post so the send path takes its error branch. */
	g_efa_unit_test_mocks.efa_qp_post_send =
		&efa_mock_efa_qp_post_send_return_mock;
	will_return_int_maybe(efa_mock_efa_qp_post_send_return_mock, -FI_ENOMEM);

	ret = fi_send(resource->ep, send_buff.buff, send_buff.size,
		      fi_mr_desc(send_buff.mr), peer_addr, NULL);
	assert_int_not_equal(ret, 0);

	/* Rolled back exactly once, and the txe was released exactly once. */
	assert_int_equal(peer->next_msg_id, initial_msg_id);
	assert_int_equal(efa_unit_test_get_ope_list_length(ep, EFA_PROTO_TXE), 0);

	efa_unit_test_buff_destruct(&send_buff);
}

/**
 * @brief Test that the zero-copy protocol's construct_tx_pkes produces a
 * headerless PKE with the EFA_PROTO_PKE_SEND_TO_USER_RECV_QP flag.
 */
void test_proto_zero_copy_construct_pkes(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_buff send_buff;
	struct efa_proto_ep *ep;
	struct efa_proto_peer *peer;
	struct efa_proto_ope *txe;
	fi_addr_t peer_addr;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	struct fi_msg msg = {0};
	struct iovec iov;
	int err;
	uint64_t pke_send_flags;

	efa_unit_test_resource_construct_rdm_shm_disabled(resource);
	efa_unit_test_buff_construct(&send_buff, resource, 64);

	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	assert_int_equal(
		fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 1;
	raw_addr.qkey = 0x1234;
	assert_int_equal(
		fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL),
		1);

	peer = efa_proto_ep_get_peer_explicit(ep, peer_addr);
	peer->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;
	/* Mark peer as expecting zero-copy transfer */
	peer->extra_info[0] |= EFA_PROTO_EXTRA_FEATURE_REQUEST_USER_RECV_QP;
	peer->user_recv_qp.qpn = 99;
	peer->user_recv_qp.qkey = 0xABCD;

	iov.iov_base = send_buff.buff;
	iov.iov_len = send_buff.size;
	efa_unit_test_construct_msg(&msg, &iov, 1, peer_addr, NULL, 0,
				    (void **) &send_buff.mr);

	txe = ofi_buf_alloc(ep->base_ep.txe_pool);
	assert_non_null(txe);

	/* Fill TXE as generic_send would before calling construct_tx_pkes */
	txe->proto = &efa_proto_protocol_zero_copy;
	efa_proto_proto_txe_init_buffers(ep, &msg, txe);
	efa_proto_proto_txe_fill(txe, ep, peer, &msg, ofi_op_msg, 0, 0, 0,
			       &efa_proto_protocol_zero_copy);
	txe->msg_id = peer->next_msg_id++;

	err = efa_proto_protocol_zero_copy.construct_tx_pkes(ep, txe,
							&pke_send_flags);
	assert_int_equal(err, 0);
	assert_int_equal(ep->send_pkt_entry_vec_size, 1);

	/* Verify headerless packet properties */
	struct efa_proto_pke *pke = ep->send_pkt_entry_vec[0];
	assert_true(pke->flags & EFA_PROTO_PKE_SEND_TO_USER_RECV_QP);
	assert_true(pke->flags & EFA_PROTO_PKE_HAS_NO_BASE_HDR);
	assert_int_equal(pke->pkt_size, 64);
	assert_int_equal(pke->payload_size, 64);

	ofi_buf_free(pke);
	efa_unit_test_buff_destruct(&send_buff);
}

/**
 * @brief A send queued before the handshake switches to the zero-copy protocol
 *        when the handshake reveals a headerless peer.
 *
 * Whether a peer accepts only headerless packets is carried in its handshake,
 * so a send dispatched before the handshake arrived selected a protocol that
 * writes a REQ header. The repost must revisit that choice; otherwise the
 * headered packet lands on the peer's control QP, which a peer in zero-copy
 * receive mode rejects.
 */
void test_proto_zero_copy_reselected_after_handshake(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_buff send_buff;
	struct efa_proto_ep *ep;
	struct efa_proto_peer *peer;
	struct efa_proto_ope *txe;
	struct efa_proto_pke *pkt_entry;
	struct fi_cq_tagged_entry cq_entry;
	fi_addr_t peer_addr;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	int ret;

	efa_unit_test_resource_construct_rdm_shm_disabled(resource);
	efa_unit_test_buff_construct(&send_buff, resource, 64);

	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	assert_int_equal(
		fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 1;
	raw_addr.qkey = 0x1234;
	assert_int_equal(
		fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL),
		1);

	peer = efa_proto_ep_get_peer_explicit(ep, peer_addr);
	peer->flags &= ~EFA_PROTO_PEER_HANDSHAKE_RECEIVED;
	ep->peer_may_have_zcpy_rx = true;

	/* Let every post succeed; see test_proto_eager_queue_dequeue_handshake. */
	g_efa_unit_test_mocks.efa_qp_post_send =
		&efa_mock_efa_qp_post_send_return_mock;
	will_return_int_always(efa_mock_efa_qp_post_send_return_mock, 0);

	/* The send is queued because the handshake has not arrived yet. */
	ret = fi_send(resource->ep, send_buff.buff, send_buff.size,
		      fi_mr_desc(send_buff.mr), peer_addr, NULL);
	assert_int_equal(ret, 0);
	assert_int_equal(ep->ope_queued_before_handshake_cnt, 1);

	txe = container_of(ep->ope_queued_list.next, struct efa_proto_ope,
			   queued_entry);
	assert_ptr_equal(txe->proto, &efa_proto_protocol_eager);

	/* The handshake arrives and reports the peer is in zero-copy mode. */
	peer->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;
	peer->extra_info[0] |= EFA_PROTO_EXTRA_FEATURE_REQUEST_USER_RECV_QP;
	peer->user_recv_qp.qpn = 99;
	peer->user_recv_qp.qkey = 0xABCD;

	ret = fi_cq_read(resource->cq, &cq_entry, 1);
	assert_int_equal(ret, -FI_EAGAIN);

	assert_int_equal(ep->ope_queued_before_handshake_cnt, 0);
	assert_true(dlist_empty(&ep->ope_queued_list));

	/* The reposted packet is headerless and bound for the user_recv_qp. */
	assert_ptr_equal(txe->proto, &efa_proto_protocol_zero_copy);
	pkt_entry = ep->send_pkt_entry_vec[0];
	assert_ptr_equal(pkt_entry->ope, txe);
	assert_true(pkt_entry->flags & EFA_PROTO_PKE_SEND_TO_USER_RECV_QP);
	assert_true(pkt_entry->flags & EFA_PROTO_PKE_HAS_NO_BASE_HDR);

	efa_unit_test_buff_destruct(&send_buff);
}

#define EFA_UNIT_TEST_ATOMIC_REMOTE_ADDR 0x12345000ULL
#define EFA_UNIT_TEST_ATOMIC_REMOTE_KEY  0xabcdu
#define EFA_UNIT_TEST_ATOMIC_LEN         8

struct efa_unit_test_atomic_ctx {
	struct efa_resource *resource;
	struct efa_unit_test_buff send_buff;
	struct efa_proto_ep *ep;
	struct efa_proto_peer *peer;
	struct fi_msg_atomic msg;
	struct fi_ioc ioc;
	struct fi_rma_ioc rma_ioc;
	void *desc;
	fi_addr_t peer_addr;
	size_t tx_pkt_free;
	size_t txe_free;
	size_t rxe_free;
	size_t atomrsp_free;
	size_t efa_rx_pkt_free;
	size_t rx_ooo_pkt_free;
	size_t next_posted_rx_index;
	uint32_t next_msg_id;
};

static size_t test_proto_atomic_bufpool_free_count(struct ofi_bufpool *pool)
{
	struct slist_entry *item;
	size_t count = 0;

	for (item = pool->free_list.entries.head; item; item = item->next)
		count++;

	return count;
}

static size_t test_proto_atomic_bufpool_used_count(struct ofi_bufpool *pool){
	assert(!(pool->attr.flags & OFI_BUFPOOL_INDEXED));
	return pool->entry_cnt - test_proto_atomic_bufpool_free_count(pool);
}

static void test_proto_atomic_setup_with_mr_access(
	struct efa_resource *resource, struct efa_unit_test_atomic_ctx *ctx,
	uint64_t mr_access)
{
	struct efa_proto_pke *pke;
	struct efa_proto_ope *txe;
	void *atomrsp;

	memset(ctx, 0, sizeof(*ctx));
	ctx->resource = resource;
	ctx->ep = setup_proto_select_test(resource, &ctx->peer_addr);
	ctx->peer = efa_proto_ep_get_peer_explicit(ctx->ep, ctx->peer_addr);
	ctx->peer->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;

	efa_unit_test_buff_construct(&ctx->send_buff, resource,
				     3 * ctx->ep->mtu_size);
	assert_int_equal(fi_close(&ctx->send_buff.mr->fid), 0);
	assert_int_equal(fi_mr_reg(resource->domain, ctx->send_buff.buff,
				   ctx->send_buff.size,
				   FI_SEND | FI_RECV | mr_access, 0, 0, 0,
				   &ctx->send_buff.mr, NULL),
			 0);
	ctx->desc = fi_mr_desc(ctx->send_buff.mr);
	ctx->ioc.addr = ctx->send_buff.buff;
	ctx->rma_ioc.addr = EFA_UNIT_TEST_ATOMIC_REMOTE_ADDR;
	ctx->rma_ioc.key = EFA_UNIT_TEST_ATOMIC_REMOTE_KEY;
	ctx->msg.msg_iov = &ctx->ioc;
	ctx->msg.desc = &ctx->desc;
	ctx->msg.iov_count = 1;
	ctx->msg.addr = ctx->peer_addr;
	ctx->msg.rma_iov = &ctx->rma_ioc;
	ctx->msg.rma_iov_count = 1;
	ctx->msg.datatype = FI_UINT8;
	ctx->msg.op = FI_ATOMIC_WRITE;
	ctx->msg.context = ctx;

	/* Warm lazy pools so free-count checks detect leaked entries. */
	pke = efa_proto_pke_alloc(ctx->ep, ctx->ep->efa_tx_pkt_pool,
				EFA_PROTO_PKE_FROM_EFA_TX_POOL);
	assert_non_null(pke);
	efa_proto_pke_release_tx(pke);
	txe = ofi_buf_alloc(ctx->ep->base_ep.txe_pool);
	assert_non_null(txe);
	ofi_buf_free(txe);
	txe = ofi_buf_alloc(ctx->ep->base_ep.rxe_pool);
	assert_non_null(txe);
	ofi_buf_free(txe);
	atomrsp = ofi_buf_alloc(ctx->ep->rx_atomrsp_pool);
	assert_non_null(atomrsp);
	ofi_buf_free(atomrsp);

	ctx->tx_pkt_free =
		test_proto_atomic_bufpool_free_count(ctx->ep->efa_tx_pkt_pool);
	ctx->txe_free =
		test_proto_atomic_bufpool_free_count(ctx->ep->base_ep.txe_pool);
	ctx->rxe_free =
		test_proto_atomic_bufpool_free_count(ctx->ep->base_ep.rxe_pool);
	ctx->atomrsp_free =
		test_proto_atomic_bufpool_free_count(ctx->ep->rx_atomrsp_pool);
	ctx->next_msg_id = ctx->peer->next_msg_id;
}

static void test_proto_atomic_setup(struct efa_resource *resource,
				    struct efa_unit_test_atomic_ctx *ctx)
{
	test_proto_atomic_setup_with_mr_access(
		resource, ctx, FI_REMOTE_READ | FI_REMOTE_WRITE);
}

static ssize_t test_proto_atomic_post(struct efa_unit_test_atomic_ctx *ctx,
				      size_t count, uint64_t flags)
{
	ctx->ioc.count = count;
	ctx->rma_ioc.count = count;
	return fi_atomicmsg(ctx->resource->ep, &ctx->msg, flags);
}

static struct efa_proto_pke *
test_proto_atomic_posted_pke(struct efa_unit_test_atomic_ctx *ctx)
{
	assert_int_equal(ctx->ep->send_pkt_entry_vec_size, 1);
	assert_non_null(ctx->ep->send_pkt_entry_vec[0]);
	return ctx->ep->send_pkt_entry_vec[0];
}

static struct efa_proto_pke* test_proto_atomic_post_success(struct efa_unit_test_atomic_ctx *ctx,
			       size_t count, uint64_t flags){
	assert_int_equal(test_proto_atomic_post(ctx, count, flags), 0);
	return test_proto_atomic_posted_pke(ctx);
}

static struct efa_proto_pke* test_proto_atomic_alloc_unexp(struct efa_unit_test_atomic_ctx *ctx){
	struct efa_proto_pke *pke =
		efa_proto_pke_alloc(ctx->ep, ctx->ep->rx_unexp_pkt_pool, EFA_PROTO_PKE_FROM_UNEXP_POOL);

	assert_non_null(pke);
	pke->ep = ctx->ep;
	pke->peer = ctx->peer;
	return pke;
}

static struct efa_proto_pke *test_proto_atomic_request_rx(
	struct efa_unit_test_atomic_ctx *ctx, struct efa_proto_pke *req_pke)
{
	struct efa_proto_pke *req_rx = test_proto_atomic_alloc_unexp(ctx);

	req_rx->pkt_size = req_pke->pkt_size;
	memcpy(req_rx->wiredata, req_pke->wiredata, req_pke->pkt_size);
	return req_rx;
}

static void test_proto_atomic_assert_real_rx_state(struct efa_unit_test_atomic_ctx *ctx,
				       size_t received, size_t to_post, size_t held){
	size_t pool_size = efa_base_ep_get_rx_pool_size(&ctx->ep->base_ep);

	assert_int_equal(ctx->ep->efa_rx_pkts_posted, pool_size - received);
	assert_int_equal(ctx->ep->efa_rx_pkts_to_post, to_post);
	assert_int_equal(ctx->ep->efa_rx_pkts_held, held);
	assert_int_equal(ctx->ep->efa_rx_pkts_posted + to_post + held,
			 pool_size);
}

static void test_proto_atomic_post_real_rx(struct efa_unit_test_atomic_ctx *ctx){
	size_t saved_refill_threshold = efa_env.internal_rx_refill_threshold;

	efa_env.internal_rx_refill_threshold = 1;
	ofi_genlock_lock(&ctx->ep->srx_lock);
	efa_proto_ep_post_internal_rx_pkts(ctx->ep);
	ofi_genlock_unlock(&ctx->ep->srx_lock);
	efa_env.internal_rx_refill_threshold = saved_refill_threshold;
}

static void test_proto_atomic_prime_real_rx(struct efa_unit_test_atomic_ctx *ctx){
	g_efa_unit_test_mocks.efa_qp_post_recv =
		efa_mock_efa_qp_post_recv_return_mock;
	will_return_int_always(efa_mock_efa_qp_post_recv_return_mock, 0);
	test_proto_atomic_post_real_rx(ctx);
	test_proto_atomic_assert_real_rx_state(ctx, 0, 0, 0);
	ctx->efa_rx_pkt_free =
		test_proto_atomic_bufpool_free_count(ctx->ep->efa_rx_pkt_pool);
	ctx->rx_ooo_pkt_free = ctx->ep->rx_ooo_pkt_pool ?
				       test_proto_atomic_bufpool_free_count(
					       ctx->ep->rx_ooo_pkt_pool) :
				       0;
	ctx->next_posted_rx_index = 0;
}

static struct efa_proto_pke* test_proto_atomic_request_efa_rx(struct efa_unit_test_atomic_ctx *ctx,
				 const struct efa_proto_pke *request){
	struct efa_proto_pke *rx;

	assert_true(ctx->next_posted_rx_index <
		    efa_base_ep_get_rx_pool_size(&ctx->ep->base_ep));
	rx = ofi_bufpool_get_ibuf(ctx->ep->efa_rx_pkt_pool,
				  ctx->next_posted_rx_index++);
	assert_non_null(rx);
	assert_true(ctx->ep->efa_rx_pkts_posted > 0);
	ctx->ep->efa_rx_pkts_posted--;

#if ENABLE_DEBUG
	dlist_remove(&rx->dbg_entry);
	dlist_insert_tail(&rx->dbg_entry, &ctx->ep->rx_pkt_list);
#endif

	rx->ep = ctx->ep;
	rx->peer = ctx->peer;
	rx->next = NULL;
	rx->ope = NULL;
	rx->handle_pke = NULL;
	rx->proto = NULL;
	rx->pkt_size = request->pkt_size;
	memcpy(rx->wiredata, request->wiredata, request->pkt_size);
	return rx;
}

static void test_proto_atomic_assert_srx_empty(struct efa_unit_test_atomic_ctx *ctx){
	struct util_srx_ctx *srx = efa_proto_ep_get_peer_srx_ctx(ctx->ep);

	assert_true(slist_empty(&srx->msg_queue));
	assert_true(slist_empty(&srx->tag_queue));
	assert_true(dlist_empty(&srx->unspec_unexp_msg_queue));
	assert_true(dlist_empty(&srx->unspec_unexp_tag_queue));
	assert_true(dlist_empty(&srx->unexp_peers));
}

static void test_proto_atomic_refill_real_rx(struct efa_unit_test_atomic_ctx *ctx, size_t received){
	test_proto_atomic_assert_real_rx_state(ctx, received, received, 0);
	test_proto_atomic_post_real_rx(ctx);
	test_proto_atomic_assert_real_rx_state(ctx, 0, 0, 0);
	assert_int_equal(
		test_proto_atomic_bufpool_free_count(ctx->ep->efa_rx_pkt_pool),
		ctx->efa_rx_pkt_free);
	if (ctx->ep->rx_ooo_pkt_pool)
		assert_int_equal(test_proto_atomic_bufpool_free_count(
					 ctx->ep->rx_ooo_pkt_pool),
				 ctx->rx_ooo_pkt_free);
}

static void test_proto_atomic_setup_dispatch(struct efa_resource *resource,
				 struct efa_unit_test_atomic_ctx *ctx,
				 uint8_t **target, uint8_t **source){
	test_proto_atomic_setup(resource, ctx);
	test_proto_atomic_prime_real_rx(ctx);
	*target = ctx->send_buff.buff;
	*source = *target + 16;
	ctx->ioc.addr = *source;
	ctx->rma_ioc.addr = (uint64_t) *target;
	ctx->rma_ioc.key = fi_mr_key(ctx->send_buff.mr);
	g_efa_unit_test_mocks.efa_qp_post_send =
		efa_mock_efa_qp_post_send_return_mock;
}

static void test_proto_atomic_dispatch(struct efa_unit_test_atomic_ctx *ctx,
				       struct efa_proto_pke *request,
				       uint32_t msg_id, uint32_t next_expected){
	struct efa_proto_pke *rx;

	efa_proto_pke_get_rta_hdr(request)->msg_id = msg_id;
	rx = test_proto_atomic_request_efa_rx(ctx, request);
	assert_null(rx->proto);
	assert_null(rx->handle_pke);
	test_proto_atomic_assert_srx_empty(ctx);
	efa_proto_pke_proc_received(rx);
	assert_int_equal(ofi_recvwin_next_exp_id(&ctx->peer->robuf),
			 next_expected);
}

static struct efa_proto_pke *
test_proto_atomic_receipt(struct efa_unit_test_atomic_ctx *ctx,
			  uint32_t tx_id)
{
	struct efa_proto_pke *pke;
	struct efa_proto_receipt_hdr *hdr;

	pke = test_proto_atomic_alloc_unexp(ctx);
	hdr = efa_proto_pke_get_receipt_hdr(pke);
	memset(hdr, 0, sizeof(*hdr));
	hdr->type = EFA_PROTO_RECEIPT_PKT;
	hdr->version = EFA_PROTO_PROTOCOL_VERSION;
	hdr->tx_id = tx_id;
	return pke;
}

static struct efa_proto_pke *test_proto_atomic_atomrsp(
	struct efa_unit_test_atomic_ctx *ctx, uint32_t tx_id, const void *data,
	size_t len) {
	struct efa_proto_atomrsp_pkt *pkt;
	struct efa_proto_pke *pke;

	pke = test_proto_atomic_alloc_unexp(ctx);
	pkt = (struct efa_proto_atomrsp_pkt *) pke->wiredata;
	memset(pkt, 0, sizeof(pkt->hdr));
	pkt->hdr.type = EFA_PROTO_ATOMRSP_PKT;
	pkt->hdr.version = EFA_PROTO_PROTOCOL_VERSION;
	pkt->hdr.recv_id = tx_id;
	pkt->hdr.seg_length = len;
	memcpy(pkt->data, data, len);
	pke->pkt_size = sizeof(pkt->hdr) + len;
	return pke;
}

static ssize_t test_proto_atomic_fetch_compare_post(
	struct efa_unit_test_atomic_ctx *ctx, enum fi_op op, size_t count,
	void *compare, void *result, uint64_t flags) {
	struct fi_ioc compare_ioc = {.addr = compare, .count = count};
	struct fi_ioc result_ioc = {.addr = result, .count = count};
	void *compare_desc = ctx->desc;
	void *result_desc = ctx->desc;

	ctx->ioc.count = count;
	ctx->rma_ioc.count = count;
	ctx->msg.op = op;
	if (op == FI_CSWAP)
		return fi_compare_atomicmsg(
			ctx->resource->ep, &ctx->msg, &compare_ioc,
			&compare_desc, 1, &result_ioc, &result_desc, 1, flags);
	return fi_fetch_atomicmsg(ctx->resource->ep, &ctx->msg, &result_ioc,
				  &result_desc, 1, flags);
}

static struct efa_proto_pke *test_proto_atomic_fetch_compare_post_success(
	struct efa_unit_test_atomic_ctx *ctx, enum fi_op op, size_t count,
	void *compare, void *result){
	assert_int_equal(test_proto_atomic_fetch_compare_post(ctx, op, count,
							      compare, result, FI_COMPLETION),0);
	return test_proto_atomic_posted_pke(ctx);
}

static int test_proto_atomic_process_fetch_compare(
	struct efa_proto_pke *req_rx, enum fi_op op)
{
	return op == FI_CSWAP ? efa_proto_pke_proc_compare_rta(req_rx) :
			       efa_proto_pke_proc_fetch_rta(req_rx);
}

static void test_proto_atomic_assert_cq_empty(struct efa_unit_test_atomic_ctx *ctx){
	struct fi_cq_data_entry entry;
	struct fi_cq_err_entry err_entry = {0};

	assert_int_equal(fi_cq_read(ctx->resource->cq, &entry, 1), -FI_EAGAIN);
	assert_int_equal(fi_cq_readerr(ctx->resource->cq, &err_entry, 0),
			 -FI_EAGAIN);
}

static void test_proto_atomic_assert_clean(
	struct efa_unit_test_atomic_ctx *ctx, uint32_t next_msg_id)
{
	assert_int_equal(
		efa_unit_test_get_ope_list_length(ctx->ep, EFA_PROTO_TXE), 0);
	assert_int_equal(
		efa_unit_test_get_ope_list_length(ctx->ep, EFA_PROTO_RXE), 0);
	assert_int_equal(ctx->ep->efa_outstanding_tx_ops, 0);
	assert_int_equal(ctx->peer->next_msg_id, next_msg_id);
	assert_int_equal(
		test_proto_atomic_bufpool_free_count(ctx->ep->efa_tx_pkt_pool),
		ctx->tx_pkt_free);
	assert_int_equal(
		test_proto_atomic_bufpool_free_count(ctx->ep->base_ep.txe_pool),
		ctx->txe_free);
	assert_int_equal(
		test_proto_atomic_bufpool_free_count(ctx->ep->base_ep.rxe_pool),
		ctx->rxe_free);
	assert_int_equal(
		test_proto_atomic_bufpool_free_count(ctx->ep->rx_atomrsp_pool),
		ctx->atomrsp_free);
	assert_int_equal(
		test_proto_atomic_bufpool_used_count(
			ctx->ep->rx_unexp_pkt_pool),
		0);
	assert_int_equal(ctx->ep->efa_rnr_queued_pkt_cnt, 0);
	assert_int_equal(ctx->ep->ope_queued_before_handshake_cnt, 0);
	assert_true(dlist_empty(&ctx->ep->ope_queued_list));
	assert_true(dlist_empty(&ctx->ep->ope_posted_ack_list));
	assert_int_equal(ctx->peer->efa_outstanding_tx_ops, 0);
	assert_int_equal(ctx->peer->rnr_queued_pkt_cnt, 0);
	assert_true(dlist_empty(&ctx->peer->outstanding_tx_pkts));
	assert_true(dlist_empty(&ctx->peer->overflow_pke_list));
	test_proto_atomic_assert_srx_empty(ctx);
}

static void test_proto_atomic_read_success(struct efa_unit_test_atomic_ctx *ctx,
					   size_t len, uint64_t flags)
{
	struct fi_cq_data_entry entry;

	assert_int_equal(fi_cq_read(ctx->resource->cq, &entry, 1), 1);
	assert_ptr_equal(entry.op_context, ctx);
	assert_int_equal(entry.flags, flags);
	assert_int_equal(entry.len, len);
}

static void test_proto_atomic_read_error(struct efa_unit_test_atomic_ctx *ctx,
					 int err, int prov_errno,
					 uint64_t flags)
{
	struct fi_cq_data_entry entry;
	struct fi_cq_err_entry err_entry = {0};

	assert_int_equal(fi_cq_read(ctx->resource->cq, &entry, 1),
			 -FI_EAVAIL);
	assert_int_equal(fi_cq_readerr(ctx->resource->cq, &err_entry, 0), 1);
	assert_ptr_equal(err_entry.op_context, ctx);
	assert_int_equal(err_entry.flags, flags);
	assert_int_equal(err_entry.err, err);
	assert_int_equal(err_entry.prov_errno, prov_errno);
}

static void test_proto_atomic_read_eq_error(
	struct efa_unit_test_atomic_ctx *ctx, int err, int prov_errno)
{
	struct fi_eq_err_entry err_entry = {0};

	assert_int_equal(fi_eq_readerr(ctx->resource->eq, &err_entry, 0),
			 sizeof(err_entry));
	assert_int_equal(err_entry.err, err);
	assert_int_equal(err_entry.prov_errno, prov_errno);
}

static void test_proto_atomic_assert_eq_empty(struct efa_unit_test_atomic_ctx *ctx){
	struct fi_eq_err_entry err_entry = {0};

	assert_int_equal(fi_eq_readerr(ctx->resource->eq, &err_entry, 0),
			 -FI_EAGAIN);
}

static void test_proto_atomic_fail_request(
	struct efa_unit_test_atomic_ctx *ctx, struct efa_proto_pke *req_pke,
	uint64_t cq_flags, uint32_t next_msg_id)
{
	efa_proto_pke_handle_tx_error(
		req_pke, EFA_IO_COMP_STATUS_LOCAL_ERROR_UNREACH_REMOTE);
	test_proto_atomic_read_error(
		ctx, FI_EHOSTUNREACH,
		EFA_IO_COMP_STATUS_LOCAL_ERROR_UNREACH_REMOTE, cq_flags);
	test_proto_atomic_assert_clean(ctx, next_msg_id);
	test_proto_atomic_assert_cq_empty(ctx);
}

static void test_proto_atomic_assert_response_rxe(struct efa_proto_ope *rxe,
						  uint32_t op, size_t outstanding,
						  bool has_atomrsp_data){
	char *atomrsp_data;

	assert_non_null(rxe);
	assert_true(rxe->internal_flags & EFA_PROTO_OPE_INTERNAL);
	assert_int_equal(rxe->op, op);
	assert_int_equal(rxe->efa_outstanding_tx_ops, outstanding);
	if (has_atomrsp_data) {
		atomrsp_data = efa_proto_atomic_rxe(rxe)->atomrsp_data;
		assert_non_null(atomrsp_data);
		assert_int_equal(((uint8_t *) atomrsp_data)[0], 1);
	}
}

static void test_proto_atomic_assert_atomrsp(struct efa_unit_test_atomic_ctx *ctx,
				 struct efa_proto_pke *response,
				 struct efa_proto_pke *request,
				 const void *expected, size_t len, uint32_t op){
	struct efa_proto_atomrsp_pkt *atomrsp =
		(struct efa_proto_atomrsp_pkt *) response->wiredata;

	assert_int_equal(efa_proto_pkt_type_of(response), EFA_PROTO_ATOMRSP_PKT);
	assert_int_equal(atomrsp->hdr.recv_id,
			 efa_proto_pke_get_rta_hdr(request)->recv_id);
	assert_int_equal(atomrsp->hdr.seg_length, len);
	assert_memory_equal(atomrsp->data, expected, len);
	test_proto_atomic_assert_response_rxe(response->ope, op, 1, true);
	assert_int_equal(
		efa_unit_test_get_ope_list_length(ctx->ep, EFA_PROTO_RXE), 1);
}

void test_efa_proto_ope_internal_atomic_response_predicate(void **state){
	static const struct {
		enum efa_proto_ope_type type;
		bool internal;
		uint32_t op;
		int pkt_type;
		bool expected;
	} cases[] = {
		{EFA_PROTO_RXE, true, ofi_op_atomic, EFA_PROTO_RECEIPT_PKT, true},
		{EFA_PROTO_RXE, true, ofi_op_atomic_fetch, EFA_PROTO_ATOMRSP_PKT,
		 true},
		{EFA_PROTO_RXE, true, ofi_op_atomic_compare, EFA_PROTO_ATOMRSP_PKT,
		 true},
		{EFA_PROTO_RXE, true, ofi_op_msg, EFA_PROTO_RECEIPT_PKT, false},
		{EFA_PROTO_RXE, false, ofi_op_atomic, EFA_PROTO_RECEIPT_PKT, false},
		{EFA_PROTO_RXE, true, ofi_op_atomic_fetch, EFA_PROTO_RECEIPT_PKT,
		 false},
		{EFA_PROTO_RXE, true, ofi_op_atomic, EFA_PROTO_ATOMRSP_PKT, false},
		{EFA_PROTO_TXE, true, ofi_op_atomic, EFA_PROTO_RECEIPT_PKT, false},
		{EFA_PROTO_TXE, true, ofi_op_atomic_fetch, EFA_PROTO_ATOMRSP_PKT,
		 false},
		{EFA_PROTO_RXE, true, ofi_op_atomic_compare,
		 EFA_PROTO_EAGER_MSGRTM_PKT, false},
		{EFA_PROTO_RXE, true, ofi_op_write, EFA_PROTO_RECEIPT_PKT, false},
		{EFA_PROTO_RXE, false, ofi_op_tagged, EFA_PROTO_RECEIPT_PKT, false},
	};
	struct efa_proto_ope ope = {0};
	size_t i;

	(void) state;
	for (i = 0; i < ARRAY_SIZE(cases); i++) {
		ope.type = cases[i].type;
		ope.internal_flags =
			cases[i].internal ? EFA_PROTO_OPE_INTERNAL : 0;
		ope.op = cases[i].op;
		if (efa_proto_ope_is_internal_atomic_response(
			    &ope, cases[i].pkt_type) != cases[i].expected)
			fail_msg("predicate row %zu", i);
	}
}

enum test_proto_atomic_success {
	TEST_PROTO_ATOMIC_WRITE_SUCCESS,
	TEST_PROTO_ATOMIC_RECEIPT_SUCCESS,
	TEST_PROTO_ATOMIC_FETCH_SUCCESS,
};

static void test_proto_atomic_ordered_success_case(void **state,
						enum test_proto_atomic_success kind){

	struct efa_resource *resource = *state;
	struct efa_unit_test_atomic_ctx ctx;
	struct efa_proto_pke *request, *response, *response_rx;
	struct efa_proto_ope *rxe;
	struct efa_proto_rta_hdr *request_hdr;
	uint8_t *target, *source, *compare, *result;
	uint8_t old = 1;
	uint32_t expected_msg_id;
	size_t outstanding_before;
	size_t peer_outstanding_before;
	bool is_fetch = kind == TEST_PROTO_ATOMIC_FETCH_SUCCESS;
	bool is_receipt = kind == TEST_PROTO_ATOMIC_RECEIPT_SUCCESS;

	test_proto_atomic_setup_dispatch(resource, &ctx, &target, &source);
	compare = source + 16;
	result = compare + 16;
	target[0] = 1;
	source[0] = 2;
	result[0] = 0;
	will_return_int_always(efa_mock_efa_qp_post_send_return_mock, 0);

	expected_msg_id = ofi_recvwin_next_exp_id(&ctx.peer->robuf);
	if (is_fetch)
		request = test_proto_atomic_fetch_compare_post_success(
			&ctx, FI_SUM, 1, compare, result);
	else
		request = test_proto_atomic_post_success(
			&ctx, 1,
			FI_COMPLETION |
				(is_receipt ? FI_DELIVERY_COMPLETE : 0));
	request_hdr = efa_proto_pke_get_rta_hdr(request);
	outstanding_before = ctx.ep->efa_outstanding_tx_ops;
	peer_outstanding_before = ctx.peer->efa_outstanding_tx_ops;
	test_proto_atomic_dispatch(&ctx, request, expected_msg_id,
				   expected_msg_id + 1);

	assert_int_equal(target[0], is_fetch ? 3 : 2);
	if (kind == TEST_PROTO_ATOMIC_WRITE_SUCCESS) {
		assert_int_equal(
			efa_unit_test_get_ope_list_length(ctx.ep, EFA_PROTO_RXE),
			0);
		assert_int_equal(ctx.ep->efa_outstanding_tx_ops,
				 outstanding_before);
		efa_proto_pke_handle_send_completion(request);
		test_proto_atomic_read_success(&ctx, 1, FI_ATOMIC | FI_WRITE);
	} else {
		assert_int_equal(ctx.ep->efa_outstanding_tx_ops,
				 outstanding_before + 1);
		assert_int_equal(ctx.peer->efa_outstanding_tx_ops,
				 peer_outstanding_before + 1);
		response = test_proto_atomic_posted_pke(&ctx);
		rxe = response->ope;
		if (is_receipt) {
			assert_int_equal(efa_proto_pkt_type_of(response),
					 EFA_PROTO_RECEIPT_PKT);
			assert_int_equal(
				efa_proto_pke_get_receipt_hdr(response)->tx_id,
				request_hdr->send_id);
			test_proto_atomic_assert_response_rxe(
				rxe, ofi_op_atomic, 1, false);
			assert_ptr_equal(ctx.ep->ope_posted_ack_list.next,
					 &efa_proto_rxe(rxe)->ack_list_entry);
		} else {
			test_proto_atomic_assert_atomrsp(&ctx, response,
							 request, &old, 1,
							 ofi_op_atomic_fetch);
		}
		assert_int_equal(
			efa_unit_test_get_ope_list_length(ctx.ep, EFA_PROTO_RXE),
			1);
		response_rx = test_proto_atomic_request_rx(&ctx, response);
		efa_proto_pke_handle_send_completion(request);
		if (is_receipt)
			test_proto_atomic_assert_cq_empty(&ctx);
		efa_proto_pke_handle_send_completion(response);
		efa_proto_pke_proc_received(response_rx);
		if (is_fetch)
			assert_int_equal(result[0], 1);
		test_proto_atomic_read_success(
			&ctx, 1, FI_ATOMIC | (is_fetch ? FI_READ : FI_WRITE));
	}

	test_proto_atomic_refill_real_rx(&ctx, 1);
	test_proto_atomic_assert_clean(&ctx, ctx.next_msg_id + 1);
	test_proto_atomic_assert_cq_empty(&ctx);
	test_proto_atomic_assert_eq_empty(&ctx);
	efa_unit_test_buff_destruct(&ctx.send_buff);
}

#define TEST_PROTO_ATOMIC_CASE(name, helper, arg) \
	void name(void **state)                   \
	{                                         \
		helper(state, arg);               \
	}

TEST_PROTO_ATOMIC_CASE(test_proto_atomic_ordered_write_in_order,
		       test_proto_atomic_ordered_success_case,
		       TEST_PROTO_ATOMIC_WRITE_SUCCESS)
TEST_PROTO_ATOMIC_CASE(test_proto_atomic_ordered_dc_write_receipt_success,
		       test_proto_atomic_ordered_success_case,
		       TEST_PROTO_ATOMIC_RECEIPT_SUCCESS)
TEST_PROTO_ATOMIC_CASE(test_proto_atomic_ordered_fetch_immediate_lifecycle,
		       test_proto_atomic_ordered_success_case,
		       TEST_PROTO_ATOMIC_FETCH_SUCCESS)

void test_proto_atomic_ordered_fetch_reordered_lifecycle(void **state){
	struct efa_resource *resource = *state;
	struct efa_unit_test_atomic_ctx ctx;
	struct efa_proto_pke *fetch_pke, *gap_pke, *atomrsp_pke, *atomrsp_rx;
	struct efa_proto_pke *stored, **future_slot;
	uint8_t *target, *source, *compare, *result, *gap_target, *gap_source;
	uint8_t old = 1;
	uint32_t expected_msg_id, sender_next_msg_id;
	size_t outstanding_before, ooo_free_before;
	int saved_rx_copy_ooo, copy_ooo;

	saved_rx_copy_ooo = efa_env.rx_copy_ooo;
	efa_env.rx_copy_ooo = 1;
	test_proto_atomic_setup_dispatch(resource, &ctx, &target, &source);
	efa_env.rx_copy_ooo = saved_rx_copy_ooo;
	assert_non_null(ctx.ep->rx_ooo_pkt_pool);

	compare = source + 16;
	result = compare + 16;
	gap_target = result + 16;
	gap_source = gap_target + 16;
	will_return_int_always(efa_mock_efa_qp_post_send_return_mock, 0);

	for (copy_ooo = 0; copy_ooo <= 1; copy_ooo++) {
		target[0] = 1;
		source[0] = 2;
		result[0] = 0;
		gap_target[0] = 4;
		gap_source[0] = 5;
		ctx.ioc.addr = source;
		ctx.rma_ioc.addr = (uint64_t) target;
		ctx.rma_ioc.key = fi_mr_key(ctx.send_buff.mr);
		expected_msg_id = ofi_recvwin_next_exp_id(&ctx.peer->robuf);
		sender_next_msg_id = ctx.peer->next_msg_id;

		fetch_pke = test_proto_atomic_fetch_compare_post_success(
			&ctx, FI_SUM, 1, compare, result);
		outstanding_before = ctx.ep->efa_outstanding_tx_ops;
		ooo_free_before = test_proto_atomic_bufpool_free_count(
			ctx.ep->rx_ooo_pkt_pool);

		efa_env.rx_copy_ooo = copy_ooo;
		test_proto_atomic_dispatch(&ctx, fetch_pke, expected_msg_id + 1,
					   expected_msg_id);
		efa_env.rx_copy_ooo = saved_rx_copy_ooo;

		future_slot = ofi_recvwin_get_msg(&ctx.peer->robuf,
						  expected_msg_id + 1);
		stored = *future_slot;
		assert_non_null(stored);
		assert_ptr_equal(stored->handle_pke,
				 efa_proto_pke_proc_fetch_rta);
		assert_int_equal(target[0], 1);
		assert_int_equal(ctx.ep->efa_outstanding_tx_ops,
				 outstanding_before);
		assert_int_equal(
			efa_unit_test_get_ope_list_length(ctx.ep, EFA_PROTO_RXE),
			0);
		assert_int_equal(stored->alloc_type,
				 copy_ooo ? EFA_PROTO_PKE_FROM_OOO_POOL :
					    EFA_PROTO_PKE_FROM_EFA_RX_POOL);
		assert_int_equal(test_proto_atomic_bufpool_free_count(
					 ctx.ep->rx_ooo_pkt_pool),
				 ooo_free_before - copy_ooo);
		if (!copy_ooo)
			assert_true(stored->flags &
				    EFA_PROTO_PKE_HELD_BY_PROGRESS);
		test_proto_atomic_assert_real_rx_state(&ctx, 1, copy_ooo,
						       !copy_ooo);
		assert_int_equal(test_proto_atomic_bufpool_used_count(
					 ctx.ep->rx_unexp_pkt_pool),
				 0);
		test_proto_atomic_assert_srx_empty(&ctx);

		ctx.msg.op = FI_ATOMIC_WRITE;
		ctx.ioc.addr = gap_source;
		ctx.rma_ioc.addr = (uint64_t) gap_target;
		gap_pke =
			test_proto_atomic_post_success(&ctx, 1, FI_COMPLETION);
		test_proto_atomic_dispatch(&ctx, gap_pke, expected_msg_id,
					   expected_msg_id + 2);

		assert_int_equal(gap_target[0], gap_source[0]);
		assert_int_equal(target[0], 3);
		assert_null(*future_slot);
		assert_int_equal(ctx.ep->efa_outstanding_tx_ops,
				 outstanding_before + 2);
		atomrsp_pke = test_proto_atomic_posted_pke(&ctx);
		test_proto_atomic_assert_atomrsp(&ctx, atomrsp_pke, fetch_pke,
						 &old, 1, ofi_op_atomic_fetch);
		atomrsp_rx = test_proto_atomic_request_rx(&ctx, atomrsp_pke);

		efa_proto_pke_handle_send_completion(gap_pke);
		test_proto_atomic_read_success(&ctx, 1, FI_ATOMIC | FI_WRITE);
		efa_proto_pke_handle_send_completion(fetch_pke);
		efa_proto_pke_handle_send_completion(atomrsp_pke);
		efa_proto_pke_proc_received(atomrsp_rx);
		assert_int_equal(result[0], 1);
		test_proto_atomic_read_success(&ctx, 1, FI_ATOMIC | FI_READ);

		test_proto_atomic_refill_real_rx(&ctx, 2);
		test_proto_atomic_assert_clean(&ctx, sender_next_msg_id + 2);
		test_proto_atomic_assert_cq_empty(&ctx);
		test_proto_atomic_assert_eq_empty(&ctx);
	}

	efa_env.rx_copy_ooo = saved_rx_copy_ooo;
	efa_unit_test_buff_destruct(&ctx.send_buff);
}

void test_proto_atomic_write_post_and_complete(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_atomic_ctx ctx;
	struct efa_proto_ope probe = {0};
	struct efa_proto_ope *txe;
	struct efa_proto_pke *pke;
	struct efa_proto_rta_hdr *hdr;
	uint8_t expected[EFA_UNIT_TEST_ATOMIC_LEN];
	size_t exact;
	size_t hdr_size;
	int post_count;

	test_proto_atomic_setup(resource, &ctx);
	probe.ep = ctx.ep;
	probe.peer = ctx.peer;
	exact = efa_proto_proto_max_req_data_capacity(
		ctx.ep, efa_proto_pkt_type_get_req_hdr_size(
				EFA_PROTO_WRITE_RTA_PKT,
				efa_proto_proto_req_header_flags(probe.peer,
							       probe.fi_flags),
				1 /* rma_iov_count */));
	assert_true(exact > 0);
	assert_true(exact + 1 <= ctx.send_buff.size);
	memset(ctx.send_buff.buff, 0x5a, ctx.send_buff.size);

	g_efa_unit_test_mocks.efa_qp_post_send =
		efa_mock_efa_qp_post_send_return_mock;
	will_return_int_always(efa_mock_efa_qp_post_send_return_mock, 0);

	assert_int_equal(
		test_proto_atomic_post(&ctx, exact, FI_COMPLETION), 0);
	pke = test_proto_atomic_posted_pke(&ctx);
	txe = pke->ope;
	hdr = efa_proto_pke_get_rta_hdr(pke);
	hdr_size = efa_proto_pke_get_req_hdr_size(pke);
	assert_int_equal(efa_proto_pkt_type_of(pke), EFA_PROTO_WRITE_RTA_PKT);
	assert_ptr_equal(efa_proto_atomic_txe(txe)->atomic_proto,
			 &efa_proto_atomic_write_proto);
	assert_ptr_equal(txe->proto, &efa_proto_protocol_atomic);
	assert_ptr_equal(pke->handle_pke,
			 efa_proto_atomic_write_proto.handle_send_completion);
	assert_int_equal(hdr->atomic_datatype, FI_UINT8);
	assert_int_equal(hdr->atomic_op, FI_ATOMIC_WRITE);
	assert_memory_equal(pke->wiredata + hdr_size,
			    ctx.send_buff.buff, exact);

	efa_proto_pke_handle_send_completion(pke);
	test_proto_atomic_read_success(&ctx, exact, FI_ATOMIC | FI_WRITE);
	test_proto_atomic_assert_clean(&ctx, ctx.next_msg_id + 1);

	post_count = g_ibv_submitted_wr_id_cnt;
	assert_int_equal(
		test_proto_atomic_post(&ctx, exact + 1, FI_COMPLETION),
		-FI_EMSGSIZE);
	assert_int_equal(g_ibv_submitted_wr_id_cnt, post_count);
	test_proto_atomic_assert_clean(&ctx, ctx.next_msg_id + 1);
	test_proto_atomic_assert_cq_empty(&ctx);

	memset(ctx.send_buff.buff, 0xa5, sizeof(expected));
	memcpy(expected, ctx.send_buff.buff, sizeof(expected));
	assert_int_equal(
		fi_inject_atomic(resource->ep, ctx.send_buff.buff,
				 sizeof(expected), ctx.peer_addr,
				 EFA_UNIT_TEST_ATOMIC_REMOTE_ADDR,
				 EFA_UNIT_TEST_ATOMIC_REMOTE_KEY,
				 FI_UINT8, FI_ATOMIC_WRITE),
		0);
	pke = test_proto_atomic_posted_pke(&ctx);
	txe = pke->ope;
	hdr_size = efa_proto_pke_get_req_hdr_size(pke);
	assert_true(txe->internal_flags & EFA_PROTO_TXE_NO_COMPLETION);
	assert_ptr_equal(efa_proto_atomic_txe(txe)->atomic_proto,
			 &efa_proto_atomic_write_proto);
	assert_ptr_equal(pke->handle_pke,
			 efa_proto_atomic_write_proto.handle_send_completion);
	memset(ctx.send_buff.buff, 0, sizeof(expected));
	assert_memory_equal(pke->wiredata + hdr_size,
			    expected, sizeof(expected));

	efa_proto_pke_handle_send_completion(pke);
	test_proto_atomic_assert_clean(&ctx, ctx.next_msg_id + 2);
	test_proto_atomic_assert_cq_empty(&ctx);
	efa_unit_test_buff_destruct(&ctx.send_buff);
}

void test_proto_atomic_dc_write_completion_orders(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_atomic_ctx ctx;
	struct efa_proto_ope *txe;
	struct efa_proto_pke *req_pke;
	struct efa_proto_pke *receipt_pke;
	int send_first;

	test_proto_atomic_setup(resource, &ctx);
	memset(ctx.send_buff.buff, 0x5a, EFA_UNIT_TEST_ATOMIC_LEN);
	g_efa_unit_test_mocks.efa_qp_post_send =
		efa_mock_efa_qp_post_send_return_mock;
	will_return_int_always(efa_mock_efa_qp_post_send_return_mock, 0);

	for (send_first = 0; send_first <= 1; send_first++) {
		assert_int_equal(
			test_proto_atomic_post(
				&ctx, EFA_UNIT_TEST_ATOMIC_LEN,
				FI_DELIVERY_COMPLETE | FI_COMPLETION),
			0);
		req_pke = test_proto_atomic_posted_pke(&ctx);
		txe = req_pke->ope;
		assert_int_equal(efa_proto_pkt_type_of(req_pke),
				 EFA_PROTO_DC_WRITE_RTA_PKT);
		assert_int_equal(efa_proto_pke_get_rta_hdr(req_pke)->send_id,
				 txe->ope_id);
		assert_ptr_equal(
			req_pke->handle_pke,
			efa_proto_atomic_write_proto.handle_send_completion);
		receipt_pke = test_proto_atomic_receipt(&ctx, txe->ope_id);

		if (send_first) {
			efa_proto_pke_handle_send_completion(req_pke);
			assert_int_equal(efa_unit_test_get_ope_list_length(
						 ctx.ep, EFA_PROTO_TXE), 1);
			test_proto_atomic_assert_cq_empty(&ctx);
			efa_proto_proto_handle_receipt_recv(receipt_pke);
			test_proto_atomic_read_success(&ctx,
						       EFA_UNIT_TEST_ATOMIC_LEN,
						       FI_ATOMIC | FI_WRITE);
		} else {
			efa_proto_proto_handle_receipt_recv(receipt_pke);
			assert_true(txe->internal_flags &
				    EFA_PROTO_TXE_REMOTE_ACK_RECEIVED);
			assert_int_equal(efa_unit_test_get_ope_list_length(
						 ctx.ep, EFA_PROTO_TXE), 1);
			test_proto_atomic_read_success(&ctx,
						       EFA_UNIT_TEST_ATOMIC_LEN,
						       FI_ATOMIC | FI_WRITE);
			efa_proto_pke_handle_send_completion(req_pke);
		}

		test_proto_atomic_assert_clean(
			&ctx, ctx.next_msg_id + send_first + 1);
		test_proto_atomic_assert_cq_empty(&ctx);
	}

	efa_unit_test_buff_destruct(&ctx.send_buff);
}

void test_proto_atomic_write_sync_failures(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_atomic_ctx ctx;
	uint64_t flags[] = {
		FI_COMPLETION,
		FI_COMPLETION | FI_DELIVERY_COMPLETE,
	};
	size_t i;

	test_proto_atomic_setup(resource, &ctx);
	memset(ctx.send_buff.buff, 0x5a, EFA_UNIT_TEST_ATOMIC_LEN);
	g_efa_unit_test_mocks.efa_copy_from_hmem_iov =
		efa_mock_efa_copy_from_hmem_iov_return_mock;
	will_return_count(efa_mock_efa_copy_from_hmem_iov_return_mock,
			  -FI_EIO, ARRAY_SIZE(flags));

	for (i = 0; i < ARRAY_SIZE(flags); i++) {
		assert_int_equal(
			test_proto_atomic_post(
				&ctx, EFA_UNIT_TEST_ATOMIC_LEN, flags[i]),
			-FI_EIO);
		test_proto_atomic_assert_clean(&ctx, ctx.next_msg_id);
		test_proto_atomic_assert_cq_empty(&ctx);
	}

	g_efa_unit_test_mocks.efa_copy_from_hmem_iov =
		__real_efa_copy_from_hmem_iov;
	g_efa_unit_test_mocks.efa_qp_post_send =
		efa_mock_efa_qp_post_send_return_mock;
	will_return_int(efa_mock_efa_qp_post_send_return_mock, ENOMEM);
	assert_int_equal(
		test_proto_atomic_post(
			&ctx, EFA_UNIT_TEST_ATOMIC_LEN, FI_COMPLETION),
		-FI_EAGAIN);
	test_proto_atomic_assert_clean(&ctx, ctx.next_msg_id);
	test_proto_atomic_assert_cq_empty(&ctx);
	efa_unit_test_buff_destruct(&ctx.send_buff);
}

void test_proto_atomic_write_async_release_paths(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_atomic_ctx ctx;
	struct efa_proto_ope *txe;
	struct efa_proto_pke *pke;

	test_proto_atomic_setup(resource, &ctx);
	memset(ctx.send_buff.buff, 0x5a, EFA_UNIT_TEST_ATOMIC_LEN);
	g_efa_unit_test_mocks.efa_qp_post_send =
		efa_mock_efa_qp_post_send_return_mock;

	will_return_int(efa_mock_efa_qp_post_send_return_mock, 0);
	assert_int_equal(
		test_proto_atomic_post(
			&ctx, EFA_UNIT_TEST_ATOMIC_LEN, FI_COMPLETION),
		0);
	pke = test_proto_atomic_posted_pke(&ctx);
	efa_proto_pke_handle_tx_error(
		pke, EFA_IO_COMP_STATUS_LOCAL_ERROR_UNREACH_REMOTE);
	test_proto_atomic_read_error(
		&ctx, FI_EHOSTUNREACH,
		EFA_IO_COMP_STATUS_LOCAL_ERROR_UNREACH_REMOTE,
		FI_ATOMIC | FI_WRITE);
	test_proto_atomic_assert_clean(&ctx, ctx.next_msg_id + 1);
	test_proto_atomic_assert_cq_empty(&ctx);

	will_return_int(efa_mock_efa_qp_post_send_return_mock, 0);
	assert_int_equal(
		test_proto_atomic_post(
			&ctx, EFA_UNIT_TEST_ATOMIC_LEN, FI_COMPLETION),
		0);
	pke = test_proto_atomic_posted_pke(&ctx);
	txe = pke->ope;
	efa_proto_pke_handle_tx_error(
		pke, EFA_IO_COMP_STATUS_REMOTE_ERROR_RNR);
	assert_true(txe->internal_flags & EFA_PROTO_OPE_QUEUED_RNR);
	assert_int_equal(
		efa_unit_test_get_ope_list_length(ctx.ep, EFA_PROTO_TXE), 1);

	will_return_int(efa_mock_efa_qp_post_send_return_mock, EIO);
	assert_int_equal(efa_proto_ope_process_queued_ope(txe), -FI_EIO);
	test_proto_atomic_read_error(&ctx, FI_EIO, FI_EFA_ERR_PKT_POST,
				     FI_ATOMIC | FI_WRITE);
	test_proto_atomic_assert_clean(&ctx, ctx.next_msg_id + 2);
	test_proto_atomic_assert_cq_empty(&ctx);
	efa_unit_test_buff_destruct(&ctx.send_buff);
}

void test_proto_atomic_write_responder_rejects_invalid_request(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_atomic_ctx ctx;
	struct efa_proto_rta_hdr *rta_hdr;
	struct efa_proto_pke *req_pke, *req_rx;
	const struct {
		uint32_t op;
		uint32_t datatype;
		uint64_t flags;
	} invalid_hdrs[] = {
		{FI_ATOMIC_READ, FI_UINT8, FI_COMPLETION},
		{FI_BOR, FI_FLOAT, FI_COMPLETION},
		{OFI_SWAP_OP_LAST, FI_UINT8,
		 FI_COMPLETION | FI_DELIVERY_COMPLETE},
		{FI_SUM, OFI_DATATYPE_CNT, FI_COMPLETION},
	};
	uint8_t *target, *source;
	uint32_t next_msg_id;
	int submitted_before;
	size_t i;

	test_proto_atomic_setup(resource, &ctx);
	target = ctx.send_buff.buff;
	source = target + 16;
	ctx.ioc.addr = source;
	ctx.rma_ioc.addr = (uint64_t) target;
	g_efa_unit_test_mocks.efa_qp_post_send =
		efa_mock_efa_qp_post_send_return_mock;
	will_return_int_always(efa_mock_efa_qp_post_send_return_mock, 0);

	for (i = 0; i < ARRAY_SIZE(invalid_hdrs); i++) {
		target[0] = 1;
		source[0] = 2;
		next_msg_id = ctx.peer->next_msg_id;

		assert_int_equal(
			test_proto_atomic_post(
				&ctx, 1, invalid_hdrs[i].flags),
			0);
		req_pke = test_proto_atomic_posted_pke(&ctx);
		req_rx = test_proto_atomic_request_rx(&ctx, req_pke);
		rta_hdr = efa_proto_pke_get_rta_hdr(req_rx);
		rta_hdr->atomic_op = invalid_hdrs[i].op;
		rta_hdr->atomic_datatype = invalid_hdrs[i].datatype;
		submitted_before = g_ibv_submitted_wr_id_cnt;

		if (invalid_hdrs[i].flags & FI_DELIVERY_COMPLETE)
			assert_int_equal(
				efa_proto_pke_proc_dc_write_rta(req_rx),
				-FI_EINVAL);
		else
			assert_int_equal(
				efa_proto_pke_proc_write_rta(req_rx),
				-FI_EINVAL);
		assert_int_equal(target[0], 1);
		assert_int_equal(g_ibv_submitted_wr_id_cnt, submitted_before);
		test_proto_atomic_read_eq_error(
			&ctx, FI_EINVAL, FI_EFA_ERR_INVALID_DATATYPE);
		test_proto_atomic_fail_request(
			&ctx, req_pke, FI_ATOMIC | FI_WRITE,
			next_msg_id + 1);
	}

	/* Keep one case for WRITE_RTA's distinct RMA verification path. */
	target[0] = 1;
	source[0] = 2;
	/* EFA never assigns FI_KEY_NOTAVAIL to a registered MR. */
	ctx.rma_ioc.key = FI_KEY_NOTAVAIL;
	next_msg_id = ctx.peer->next_msg_id;
	assert_int_equal(test_proto_atomic_post(&ctx, 1, FI_COMPLETION), 0);
	req_pke = test_proto_atomic_posted_pke(&ctx);
	submitted_before = g_ibv_submitted_wr_id_cnt;
	req_rx = test_proto_atomic_request_rx(&ctx, req_pke);
	assert_int_equal(efa_proto_pke_proc_write_rta(req_rx), -FI_EINVAL);
	assert_int_equal(target[0], 1);
	assert_int_equal(g_ibv_submitted_wr_id_cnt, submitted_before);
	test_proto_atomic_read_eq_error(
		&ctx, FI_EINVAL, FI_EFA_ERR_RMA_ADDR);
	efa_proto_pke_handle_send_completion(req_pke);
	test_proto_atomic_read_success(&ctx, 1, FI_ATOMIC | FI_WRITE);
	test_proto_atomic_assert_clean(&ctx, next_msg_id + 1);
	test_proto_atomic_assert_cq_empty(&ctx);

	efa_unit_test_buff_destruct(&ctx.send_buff);
}

static void test_proto_atomic_complete_dc(struct efa_unit_test_atomic_ctx *ctx,
					  struct efa_proto_pke *req_pke,
					  size_t len)
{
	struct efa_proto_pke *receipt_pke;

	receipt_pke = test_proto_atomic_receipt(ctx, req_pke->ope->ope_id);
	efa_proto_pke_handle_send_completion(req_pke);
	test_proto_atomic_assert_cq_empty(ctx);
	efa_proto_proto_handle_receipt_recv(receipt_pke);
	test_proto_atomic_read_success(ctx, len, FI_ATOMIC | FI_WRITE);
}

/**
 * @brief A send error after RECEIPT keeps the reported success and releases
 * the PKE and TXE without writing an error CQ entry.
 */
void test_proto_atomic_dc_receipt_then_send_error(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_atomic_ctx ctx;
	struct efa_proto_pke *pke;

	test_proto_atomic_setup(resource, &ctx);
	memset(ctx.send_buff.buff, 0x5a, EFA_UNIT_TEST_ATOMIC_LEN);
	g_efa_unit_test_mocks.efa_qp_post_send =
		efa_mock_efa_qp_post_send_return_mock;
	will_return_int(efa_mock_efa_qp_post_send_return_mock, 0);

	assert_int_equal(
		test_proto_atomic_post(&ctx, EFA_UNIT_TEST_ATOMIC_LEN,
				       FI_COMPLETION | FI_DELIVERY_COMPLETE),
		0);
	pke = test_proto_atomic_posted_pke(&ctx);
	efa_proto_proto_handle_receipt_recv(
		test_proto_atomic_receipt(&ctx, pke->ope->ope_id));
	test_proto_atomic_read_success(&ctx, EFA_UNIT_TEST_ATOMIC_LEN,
				       FI_ATOMIC | FI_WRITE);

	efa_proto_pke_handle_tx_error(
		pke, EFA_IO_COMP_STATUS_LOCAL_ERROR_UNREACH_REMOTE);
	test_proto_atomic_assert_cq_empty(&ctx);
	test_proto_atomic_assert_clean(&ctx, ctx.next_msg_id + 1);
	efa_unit_test_buff_destruct(&ctx.send_buff);
}

/**
 * @brief FI_INJECT does not downgrade FI_DELIVERY_COMPLETE: the operand is
 * copied before return and success is reported once, on RECEIPT.
 */
void test_proto_atomic_inject_delivery_complete(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_atomic_ctx ctx;
	uint8_t expected[EFA_UNIT_TEST_ATOMIC_LEN];
	struct efa_proto_pke *pke;

	test_proto_atomic_setup(resource, &ctx);
	memset(ctx.send_buff.buff, 0xa5, sizeof(expected));
	memcpy(expected, ctx.send_buff.buff, sizeof(expected));
	g_efa_unit_test_mocks.efa_qp_post_send =
		efa_mock_efa_qp_post_send_return_mock;
	will_return_int(efa_mock_efa_qp_post_send_return_mock, 0);

	assert_int_equal(
		test_proto_atomic_post(&ctx, sizeof(expected),
				       FI_INJECT | FI_DELIVERY_COMPLETE |
					       FI_COMPLETION),
		0);
	memset(ctx.send_buff.buff, 0, sizeof(expected));
	pke = test_proto_atomic_posted_pke(&ctx);
	assert_int_equal(efa_proto_pkt_type_of(pke), EFA_PROTO_DC_WRITE_RTA_PKT);
	assert_int_equal(efa_proto_pke_get_rta_hdr(pke)->send_id,
			 pke->ope->ope_id);
	assert_memory_equal(pke->wiredata + efa_proto_pke_get_req_hdr_size(pke),
			    expected, sizeof(expected));

	test_proto_atomic_complete_dc(&ctx, pke, sizeof(expected));
	test_proto_atomic_assert_clean(&ctx, ctx.next_msg_id + 1);
	test_proto_atomic_assert_cq_empty(&ctx);
	efa_unit_test_buff_destruct(&ctx.send_buff);
}

void test_proto_atomic_fetch_compare_request(void **state) {
	struct efa_resource *resource = *state;
	const struct efa_proto_atomic_proto *protos[] = {
		&efa_proto_atomic_fetch_proto,
		&efa_proto_atomic_compare_proto,
	};
	enum fi_op ops[] = {FI_SUM, FI_CSWAP};
	int pkt_types[] = {EFA_PROTO_FETCH_RTA_PKT, EFA_PROTO_COMPARE_RTA_PKT};
	struct efa_unit_test_atomic_ctx ctx;
	struct efa_proto_ope probe = {0};
	struct efa_proto_pke *pke;
	struct efa_proto_rta_hdr *hdr;
	uint8_t *source, *compare, *result;
	size_t capacity, count, hdr_size, i;
	uint32_t next_msg_id, tx_id;
	int post_count;

	test_proto_atomic_setup(resource, &ctx);
	source = ctx.send_buff.buff;
	compare = source + ctx.ep->mtu_size;
	result = compare + ctx.ep->mtu_size;
	probe.ep = ctx.ep;
	probe.peer = ctx.peer;
	next_msg_id = ctx.next_msg_id;
	g_efa_unit_test_mocks.efa_qp_post_send =
		efa_mock_efa_qp_post_send_return_mock;
	will_return_int_always(efa_mock_efa_qp_post_send_return_mock, 0);

	for (i = 0; i < ARRAY_SIZE(ops); i++) {
		capacity = efa_proto_proto_max_req_data_capacity(
			ctx.ep, efa_proto_pkt_type_get_req_hdr_size(
					pkt_types[i],
					efa_proto_proto_req_header_flags(
						probe.peer, probe.fi_flags),
					1 /* rma_iov_count */));
		count = i ? capacity / 2 : capacity;
		memset(source, 0x10 + i, count);
		memset(compare, 0x20 + i, count);
		memset(result, 0, count);
		assert_int_equal(test_proto_atomic_fetch_compare_post(
					 &ctx, ops[i], count, compare, result,
					 FI_COMPLETION),
				 0);
		pke = test_proto_atomic_posted_pke(&ctx);
		hdr = efa_proto_pke_get_rta_hdr(pke);
		hdr_size = efa_proto_pke_get_req_hdr_size(pke);
		assert_int_equal(efa_proto_pkt_type_of(pke), pkt_types[i]);
		assert_ptr_equal(efa_proto_atomic_txe(pke->ope)->atomic_proto,
				 protos[i]);
		assert_ptr_equal(pke->ope->proto, &efa_proto_protocol_atomic);
		assert_ptr_equal(
			pke->handle_pke,
			protos[i]->handle_send_completion);
		assert_int_equal(hdr->recv_id, pke->ope->ope_id);
		assert_int_equal(hdr->rma_iov[0].len, count);
		assert_memory_equal(pke->wiredata + hdr_size, source, count);
		if (i)
			assert_memory_equal(pke->wiredata + hdr_size + count,
					    compare, count);
		assert_int_equal(pke->pkt_size, hdr_size + count * (i + 1));

		tx_id = pke->ope->ope_id;
		efa_proto_pke_handle_send_completion(pke);
		efa_proto_pke_handle_atomrsp_recv(
			test_proto_atomic_atomrsp(&ctx, tx_id, compare, count));
		test_proto_atomic_read_success(&ctx, count,
					       FI_ATOMIC | FI_READ);
		test_proto_atomic_assert_clean(&ctx, ++next_msg_id);

		post_count = g_ibv_submitted_wr_id_cnt;
		assert_int_equal(test_proto_atomic_fetch_compare_post(
					 &ctx, ops[i], count + 1, compare,
					 result, FI_COMPLETION),
				 -FI_EMSGSIZE);
		assert_int_equal(g_ibv_submitted_wr_id_cnt, post_count);
		test_proto_atomic_assert_clean(&ctx, next_msg_id);
		test_proto_atomic_assert_cq_empty(&ctx);
	}
	efa_unit_test_buff_destruct(&ctx.send_buff);
}

void test_proto_atomic_fetch_compare_completion(void **state) {
	struct efa_resource *resource = *state;
	struct efa_unit_test_atomic_ctx ctx;
	struct efa_proto_ope *txe;
	struct efa_proto_pke *req_pke, *atomrsp_pke;
	uint8_t *source, *compare, *result;
	uint8_t old[EFA_UNIT_TEST_ATOMIC_LEN];
	struct fi_eq_err_entry eq_err_entry = {0};
	uint32_t next_msg_id, tx_id;

	test_proto_atomic_setup(resource, &ctx);
	source = ctx.send_buff.buff;
	compare = source + ctx.ep->mtu_size;
	result = compare + ctx.ep->mtu_size;
	memset(source, 0x11, sizeof(old));
	memset(compare, 0x22, sizeof(old));
	memset(old, 0x33, sizeof(old));
	next_msg_id = ctx.next_msg_id;
	g_efa_unit_test_mocks.efa_qp_post_send =
		efa_mock_efa_qp_post_send_return_mock;
	will_return_int_always(efa_mock_efa_qp_post_send_return_mock, 0);

	memset(result, 0, sizeof(old));
	assert_int_equal(test_proto_atomic_fetch_compare_post(
				 &ctx, FI_CSWAP, sizeof(old), compare, result,
				 FI_COMPLETION),
			 0);
	req_pke = test_proto_atomic_posted_pke(&ctx);
	txe = req_pke->ope;
	efa_proto_pke_handle_atomrsp_recv(test_proto_atomic_atomrsp(
		&ctx, txe->ope_id, old, sizeof(old)));
	assert_memory_equal(result, old, sizeof(old));
	test_proto_atomic_read_success(&ctx, sizeof(old),
				       FI_ATOMIC | FI_READ);
	assert_int_equal(
		efa_unit_test_get_ope_list_length(ctx.ep, EFA_PROTO_TXE), 1);
	efa_proto_pke_handle_send_completion(req_pke);
	test_proto_atomic_assert_clean(&ctx, ++next_msg_id);
	test_proto_atomic_assert_cq_empty(&ctx);

	memset(result, 0, sizeof(old));
	assert_int_equal(test_proto_atomic_fetch_compare_post(
				 &ctx, FI_SUM, sizeof(old), compare, result,
				 FI_COMPLETION),
			 0);
	req_pke = test_proto_atomic_posted_pke(&ctx);
	txe = req_pke->ope;
	efa_proto_pke_handle_atomrsp_recv(test_proto_atomic_atomrsp(
		&ctx, txe->ope_id, old, sizeof(old) - 1));
	assert_true(txe->internal_flags & EFA_PROTO_TXE_REMOTE_ACK_RECEIVED);
	assert_memory_equal(result, (uint8_t[sizeof(old)]) {0}, sizeof(old));
	test_proto_atomic_read_error(
		&ctx, FI_ETRUNC, EFA_IO_COMP_STATUS_LOCAL_ERROR_BAD_LENGTH,
		FI_ATOMIC | FI_READ);
	efa_proto_pke_handle_send_completion(req_pke);
	test_proto_atomic_assert_clean(&ctx, ++next_msg_id);
	test_proto_atomic_assert_cq_empty(&ctx);

	memset(result, 0, sizeof(old));
	assert_int_equal(test_proto_atomic_fetch_compare_post(
				 &ctx, FI_CSWAP, sizeof(old), compare, result,
				 FI_COMPLETION),
			 0);
	req_pke = test_proto_atomic_posted_pke(&ctx);
	tx_id = req_pke->ope->ope_id;
	efa_proto_pke_handle_send_completion(req_pke);
	atomrsp_pke = test_proto_atomic_atomrsp(
		&ctx, tx_id, old, sizeof(old));
	atomrsp_pke->pkt_size--;
	efa_proto_pke_handle_atomrsp_recv(atomrsp_pke);
	assert_memory_equal(result, (uint8_t[sizeof(old)]) {0}, sizeof(old));
	test_proto_atomic_read_error(
		&ctx, FI_ETRUNC, EFA_IO_COMP_STATUS_LOCAL_ERROR_BAD_LENGTH,
		FI_ATOMIC | FI_READ);
	test_proto_atomic_assert_clean(&ctx, ++next_msg_id);
	test_proto_atomic_assert_cq_empty(&ctx);

	assert_int_equal(test_proto_atomic_fetch_compare_post(
				 &ctx, FI_SUM, sizeof(old), compare, result,
				 FI_COMPLETION),
			 0);
	req_pke = test_proto_atomic_posted_pke(&ctx);
	efa_proto_pke_handle_atomrsp_recv(test_proto_atomic_atomrsp(
		&ctx, req_pke->ope->ope_id, old, sizeof(old)));
	test_proto_atomic_read_success(&ctx, sizeof(old),
				       FI_ATOMIC | FI_READ);
	efa_proto_pke_handle_tx_error(
		req_pke, EFA_IO_COMP_STATUS_LOCAL_ERROR_UNREACH_REMOTE);
	test_proto_atomic_assert_clean(&ctx, ++next_msg_id);
	test_proto_atomic_assert_cq_empty(&ctx);

	memset(result, 0, sizeof(old));
	assert_int_equal(test_proto_atomic_fetch_compare_post(
				 &ctx, FI_CSWAP, sizeof(old), compare, result,
				 FI_COMPLETION),
			 0);
	req_pke = test_proto_atomic_posted_pke(&ctx);
	tx_id = req_pke->ope->ope_id;
	efa_proto_pke_handle_tx_error(
		req_pke, EFA_IO_COMP_STATUS_LOCAL_ERROR_UNREACH_REMOTE);
	test_proto_atomic_read_error(
		&ctx, FI_EHOSTUNREACH,
		EFA_IO_COMP_STATUS_LOCAL_ERROR_UNREACH_REMOTE,
		FI_ATOMIC | FI_READ);
	efa_proto_pke_handle_atomrsp_recv(test_proto_atomic_atomrsp(
		&ctx, tx_id, old, sizeof(old)));
	assert_memory_equal(result, (uint8_t[sizeof(old)]) {0}, sizeof(old));
	assert_int_equal(fi_eq_readerr(resource->eq, &eq_err_entry, 0),
			 -FI_EAGAIN);
	test_proto_atomic_assert_clean(&ctx, ++next_msg_id);
	test_proto_atomic_assert_cq_empty(&ctx);

	atomrsp_pke = test_proto_atomic_atomrsp(
		&ctx, UINT32_MAX, old, 0);
	atomrsp_pke->pkt_size =
		sizeof(struct efa_proto_atomrsp_hdr) - 1;
	efa_proto_pke_handle_atomrsp_recv(atomrsp_pke);
	test_proto_atomic_read_eq_error(
		&ctx, FI_ETRUNC,
		EFA_IO_COMP_STATUS_LOCAL_ERROR_BAD_LENGTH);
	test_proto_atomic_assert_clean(&ctx, next_msg_id);
	efa_unit_test_buff_destruct(&ctx.send_buff);
}

enum test_proto_atomic_response_failure {
	TEST_PROTO_ATOMIC_DIRECT_FAILURE,
	TEST_PROTO_ATOMIC_QUEUED_FAILURE,
	TEST_PROTO_ATOMIC_ASYNC_FAILURE,
	TEST_PROTO_ATOMIC_RNR_RETRY_FAILURE,
};

static const int test_proto_atomic_response_post_results[] = {EIO, ENOMEM, 0, 0};

static void test_proto_atomic_inject_response_failure(
	struct efa_unit_test_atomic_ctx *ctx, int pkt_type, uint32_t op,
	enum test_proto_atomic_response_failure failure,
	size_t request_outstanding, size_t request_peer_outstanding){
	struct efa_proto_pke *response;
	struct efa_proto_ope *rxe;
	bool is_async = failure == TEST_PROTO_ATOMIC_ASYNC_FAILURE;

	if (failure == TEST_PROTO_ATOMIC_DIRECT_FAILURE) {
		assert_true(dlist_empty(&ctx->ep->ope_queued_list));
	} else if (failure == TEST_PROTO_ATOMIC_QUEUED_FAILURE) {
		assert_false(dlist_empty(&ctx->ep->ope_queued_list));
		rxe = container_of(ctx->ep->ope_queued_list.next,
				   struct efa_proto_ope, queued_entry);
		test_proto_atomic_assert_response_rxe(
			rxe, op, 0, pkt_type == EFA_PROTO_ATOMRSP_PKT);
		assert_true(rxe->internal_flags & EFA_PROTO_OPE_QUEUED_CTRL);
		assert_int_equal(rxe->queued_ctrl_type, pkt_type);
		test_proto_atomic_assert_eq_empty(ctx);
		assert_int_equal(efa_proto_ope_process_queued_ope(rxe), -FI_EIO);
	} else {
		response = test_proto_atomic_posted_pke(ctx);
		assert_int_equal(efa_proto_pkt_type_of(response), pkt_type);
		rxe = response->ope;
		test_proto_atomic_assert_response_rxe(
			rxe, op, 1, pkt_type == EFA_PROTO_ATOMRSP_PKT);
		assert_int_equal(ctx->ep->efa_outstanding_tx_ops,
				 request_outstanding + 1);
		assert_int_equal(ctx->peer->efa_outstanding_tx_ops,
				 request_peer_outstanding + 1);
		if (is_async) {
			efa_proto_pke_handle_tx_error(
				response,
				EFA_IO_COMP_STATUS_LOCAL_ERROR_UNREACH_REMOTE);
		} else {
			efa_proto_pke_handle_tx_error(
				response, EFA_IO_COMP_STATUS_REMOTE_ERROR_RNR);
			assert_true(rxe->internal_flags &
				    EFA_PROTO_OPE_QUEUED_RNR);
			assert_ptr_equal(rxe->queued_pkts.next,
					 &response->entry);
			assert_int_equal(rxe->efa_outstanding_tx_ops, 0);
			assert_int_equal(ctx->ep->efa_rnr_queued_pkt_cnt, 1);
			assert_int_equal(ctx->peer->rnr_queued_pkt_cnt, 1);
			assert_int_equal(ctx->ep->efa_outstanding_tx_ops,
					 request_outstanding);
			assert_int_equal(ctx->peer->efa_outstanding_tx_ops,
					 request_peer_outstanding);
			test_proto_atomic_assert_eq_empty(ctx);
			will_return_int(efa_mock_efa_qp_post_send_return_mock,
					EIO);
			assert_int_equal(efa_proto_ope_process_queued_ope(rxe),
					 -FI_EIO);
		}
	}

	test_proto_atomic_read_eq_error(
		ctx, is_async ? FI_EHOSTUNREACH : FI_EIO,
		is_async ? EFA_IO_COMP_STATUS_LOCAL_ERROR_UNREACH_REMOTE :
			   FI_EFA_ERR_PKT_POST);
	test_proto_atomic_assert_eq_empty(ctx);
	assert_int_equal(
		efa_unit_test_get_ope_list_length(ctx->ep, EFA_PROTO_RXE), 0);
	assert_int_equal(
		test_proto_atomic_bufpool_free_count(ctx->ep->base_ep.rxe_pool),
		ctx->rxe_free);
	assert_int_equal(
		test_proto_atomic_bufpool_free_count(ctx->ep->rx_atomrsp_pool),
		ctx->atomrsp_free);
	assert_true(dlist_empty(&ctx->ep->ope_queued_list));
	assert_true(dlist_empty(&ctx->ep->ope_posted_ack_list));
	assert_int_equal(ctx->ep->efa_outstanding_tx_ops, request_outstanding);
	assert_int_equal(ctx->peer->efa_outstanding_tx_ops,
			 request_peer_outstanding);
	assert_int_equal(ctx->ep->efa_rnr_queued_pkt_cnt, 0);
	assert_int_equal(ctx->peer->rnr_queued_pkt_cnt, 0);
}

static void test_proto_atomic_response_failure_case(
	struct efa_unit_test_atomic_ctx *ctx, int pkt_type, enum fi_op op,
	enum test_proto_atomic_response_failure failure){
	struct efa_proto_pke *request;
	uint8_t *target = ctx->send_buff.buff;
	uint8_t *source = target + 16;
	uint8_t *compare = source + 16;
	uint8_t *result = compare + 16;
	uint32_t expected_msg_id = ofi_recvwin_next_exp_id(&ctx->peer->robuf);
	uint32_t sender_next_msg_id = ctx->peer->next_msg_id;
	uint32_t response_op;
	uint64_t cq_flags;
	uint8_t expected_target;
	size_t request_outstanding, request_peer_outstanding;
	bool is_receipt = pkt_type == EFA_PROTO_RECEIPT_PKT;

	target[0] = compare[0] = 1;
	source[0] = 2;
	result[0] = 0;
	will_return_int(efa_mock_efa_qp_post_send_return_mock, 0);
	will_return_int(efa_mock_efa_qp_post_send_return_mock,
			test_proto_atomic_response_post_results[failure]);
	if (failure == TEST_PROTO_ATOMIC_QUEUED_FAILURE)
		will_return_int(efa_mock_efa_qp_post_send_return_mock, EIO);
	ctx->msg.op = FI_ATOMIC_WRITE;
	if (is_receipt)
		request = test_proto_atomic_post_success(
			ctx, 1, FI_DELIVERY_COMPLETE | FI_COMPLETION);
	else
		request = test_proto_atomic_fetch_compare_post_success(
			ctx, op, 1, compare, result);
	response_op = is_receipt     ? ofi_op_atomic :
		      op == FI_CSWAP ? ofi_op_atomic_compare :
				       ofi_op_atomic_fetch;
	cq_flags = FI_ATOMIC | (is_receipt ? FI_WRITE : FI_READ);

	request_outstanding = ctx->ep->efa_outstanding_tx_ops;
	request_peer_outstanding = ctx->peer->efa_outstanding_tx_ops;
	test_proto_atomic_dispatch(ctx, request, expected_msg_id,
				   expected_msg_id + 1);
	expected_target = is_receipt ? 2 : 2 + (op == FI_SUM);
	assert_int_equal(target[0], expected_target);
	test_proto_atomic_inject_response_failure(ctx, pkt_type, response_op,
						  failure, request_outstanding,
						  request_peer_outstanding);
	assert_int_equal(target[0], expected_target);
	test_proto_atomic_refill_real_rx(ctx, 1);
	test_proto_atomic_fail_request(ctx, request, cq_flags,
				       sender_next_msg_id + 1);
}

void test_proto_atomic_responder_post_error(void **state){
	struct efa_resource *resource = *state;
	struct efa_unit_test_atomic_ctx ctx;
	static const enum fi_op ops[] = {
		FI_SUM,
		FI_CSWAP,
		FI_SUM,
		FI_SUM,
	};
	uint8_t *target, *source;
	enum test_proto_atomic_response_failure failure;

	test_proto_atomic_setup_dispatch(resource, &ctx, &target, &source);
	for (failure = TEST_PROTO_ATOMIC_DIRECT_FAILURE;
	     failure <= TEST_PROTO_ATOMIC_RNR_RETRY_FAILURE; failure++)
		test_proto_atomic_response_failure_case(
			&ctx, EFA_PROTO_ATOMRSP_PKT, ops[failure], failure);
	efa_unit_test_buff_destruct(&ctx.send_buff);
}

static void test_proto_atomic_dc_write_receipt_failure_cleanup_case(
	void **state, enum test_proto_atomic_response_failure failure){
	struct efa_resource *resource = *state;
	struct efa_unit_test_atomic_ctx ctx;
	uint8_t *target, *source;

	test_proto_atomic_setup_dispatch(resource, &ctx, &target, &source);
	test_proto_atomic_response_failure_case(&ctx, EFA_PROTO_RECEIPT_PKT,
						FI_ATOMIC_WRITE, failure);
	efa_unit_test_buff_destruct(&ctx.send_buff);
}

TEST_PROTO_ATOMIC_CASE(
	test_proto_atomic_dc_write_receipt_direct_failure_cleanup,
	test_proto_atomic_dc_write_receipt_failure_cleanup_case,
	TEST_PROTO_ATOMIC_DIRECT_FAILURE)
TEST_PROTO_ATOMIC_CASE(
	test_proto_atomic_dc_write_receipt_queued_ctrl_failure_cleanup,
	test_proto_atomic_dc_write_receipt_failure_cleanup_case,
	TEST_PROTO_ATOMIC_QUEUED_FAILURE)
TEST_PROTO_ATOMIC_CASE(test_proto_atomic_dc_write_receipt_async_failure_cleanup,
		       test_proto_atomic_dc_write_receipt_failure_cleanup_case,
		       TEST_PROTO_ATOMIC_ASYNC_FAILURE)
TEST_PROTO_ATOMIC_CASE(
	test_proto_atomic_dc_write_receipt_queued_rnr_failure_cleanup,
	test_proto_atomic_dc_write_receipt_failure_cleanup_case,
	TEST_PROTO_ATOMIC_RNR_RETRY_FAILURE)

#undef TEST_PROTO_ATOMIC_CASE

static ssize_t test_proto_atomic_unexpected_source_copy(void **desc, char *buff,
							size_t buff_size,
							const struct iovec *iov,
							size_t iov_count) {
	(void) desc;
	(void) buff;
	(void) buff_size;
	(void) iov;
	(void) iov_count;
	fail_msg("FI_ATOMIC_READ copied its source");
	return -FI_EIO;
}

void test_proto_atomic_read_null_source(void **state) {
	struct efa_resource *resource = *state;
	struct efa_unit_test_atomic_ctx ctx;
	struct efa_proto_pke *pke;
	struct efa_proto_ope *txe;
	struct fi_ioc result_ioc;
	char *result;
	uint8_t old[EFA_UNIT_TEST_ATOMIC_LEN];
	void *result_desc;
	uint32_t next_msg_id;
	size_t hdr_size;
	int api;

	test_proto_atomic_setup(resource, &ctx);
	result = (char *) ctx.send_buff.buff + 2 * ctx.ep->mtu_size;
	result_ioc.addr = result;
	result_ioc.count = sizeof(old);
	result_desc = ctx.desc;
	memset(old, 0x5a, sizeof(old));
	ctx.rma_ioc.count = sizeof(old);
	next_msg_id = ctx.next_msg_id;
	g_efa_unit_test_mocks.efa_copy_from_hmem_iov =
		test_proto_atomic_unexpected_source_copy;
	g_efa_unit_test_mocks.efa_qp_post_send =
		efa_mock_efa_qp_post_send_return_mock;
	will_return_int_always(efa_mock_efa_qp_post_send_return_mock, 0);

	for (api = 0; api < 2; api++) {
		memset(result, 0, sizeof(old));
		if (api == 0) {
			assert_int_equal(
				fi_fetch_atomic(
					resource->ep, NULL, sizeof(old), NULL,
					result, result_desc, ctx.peer_addr,
					EFA_UNIT_TEST_ATOMIC_REMOTE_ADDR,
					EFA_UNIT_TEST_ATOMIC_REMOTE_KEY,
					FI_UINT8, FI_ATOMIC_READ, &ctx),
				0);
		} else {
			assert_int_equal(
				fi_fetch_atomicv(
					resource->ep, NULL, NULL, 0,
					&result_ioc, &result_desc, 1,
					ctx.peer_addr,
					EFA_UNIT_TEST_ATOMIC_REMOTE_ADDR,
					EFA_UNIT_TEST_ATOMIC_REMOTE_KEY,
					FI_UINT8, FI_ATOMIC_READ, &ctx),
				0);
		}
		pke = test_proto_atomic_posted_pke(&ctx);
		txe = pke->ope;
		hdr_size = efa_proto_pke_get_req_hdr_size(pke);
		assert_ptr_equal(efa_proto_atomic_txe(txe)->atomic_proto,
				 &efa_proto_atomic_fetch_proto);
		assert_int_equal(txe->total_len, sizeof(old));
		assert_int_equal(txe->cq_entry.len, sizeof(old));
		assert_memory_equal(pke->wiredata + hdr_size,
				    (uint8_t[sizeof(old)]) {0}, sizeof(old));
		efa_proto_pke_handle_send_completion(pke);
		efa_proto_pke_handle_atomrsp_recv(test_proto_atomic_atomrsp(
			&ctx, txe->ope_id, old, sizeof(old)));
		assert_memory_equal(result, old, sizeof(old));
		test_proto_atomic_read_success(&ctx, sizeof(old),
					       FI_ATOMIC | FI_READ);
		test_proto_atomic_assert_clean(&ctx, ++next_msg_id);
	}
	efa_unit_test_buff_destruct(&ctx.send_buff);
}

static int test_proto_atomic_hmem_copy_from_calls;
static int test_proto_atomic_hmem_copy_to_calls;

static int test_proto_atomic_hmem_copy_from(uint64_t device, void *dest,
					    const void *src, size_t size)
{
	(void) device;
	test_proto_atomic_hmem_copy_from_calls++;
	memcpy(dest, src, size);
	return FI_SUCCESS;
}

static int test_proto_atomic_hmem_copy_to(uint64_t device, void *dest,
					  const void *src, size_t size)
{
	(void) device;
	(void) dest;
	(void) src;
	(void) size;
	test_proto_atomic_hmem_copy_to_calls++;
	return -FI_EIO;
}

void test_proto_atomic_compare_responder_iov(void **state) {
	struct efa_resource *resource = *state;
	struct efa_unit_test_atomic_ctx ctx;
	struct fi_ioc source_iov[2], compare_iov[2], result_iov[2];
	struct fi_rma_ioc rma_iov[2];
	struct fi_msg_atomic msg;
	struct efa_proto_pke *req_pke, *req_rx, *resp_pke, *resp_rx;
	void *desc[2], *compare_desc[2], *result_desc[2];
	uint8_t old[] = {1, 2}, updated[] = {11, 22};
	uint8_t *target, *source, *compare, *result;
	uint64_t key;
	int submitted_before;

	test_proto_atomic_setup(resource, &ctx);
	ctx.ep->base_ep.info->tx_attr->rma_iov_limit = 2;
	target = ctx.send_buff.buff;
	source = target + 16;
	compare = source + 16;
	result = compare + 16;
	target[0] = compare[0] = 1;
	target[1] = compare[1] = 2;
	source[0] = 11;
	source[1] = 22;
	result[0] = result[1] = 0;
	key = fi_mr_key(ctx.send_buff.mr);
	for (int i = 0; i < 2; i++) {
		source_iov[i] =
			(struct fi_ioc) {.addr = source + i, .count = 1};
		compare_iov[i] =
			(struct fi_ioc) {.addr = compare + i, .count = 1};
		result_iov[i] =
			(struct fi_ioc) {.addr = result + i, .count = 1};
		rma_iov[i] =
			(struct fi_rma_ioc) {.addr = (uint64_t) (target + i),
					     .count = 1,
					     .key = key};
		desc[i] = compare_desc[i] = result_desc[i] = ctx.desc;
	}
	msg = ctx.msg;
	msg.msg_iov = source_iov;
	msg.desc = desc;
	msg.iov_count = 2;
	msg.rma_iov = rma_iov;
	msg.rma_iov_count = 2;
	msg.op = FI_CSWAP;
	g_efa_unit_test_mocks.efa_qp_post_send =
		efa_mock_efa_qp_post_send_return_mock;
	will_return_int_always(efa_mock_efa_qp_post_send_return_mock, 0);

	assert_int_equal(fi_compare_atomicmsg(resource->ep, &msg, compare_iov,
					      compare_desc, 2, result_iov,
					      result_desc, 2, FI_COMPLETION),
			 0);
	req_pke = test_proto_atomic_posted_pke(&ctx);
	req_rx = test_proto_atomic_request_rx(&ctx, req_pke);
	submitted_before = g_ibv_submitted_wr_id_cnt;
	efa_proto_pke_proc_received(req_rx);
	assert_int_equal(g_ibv_submitted_wr_id_cnt, submitted_before + 1);
	resp_pke = test_proto_atomic_posted_pke(&ctx);
	test_proto_atomic_assert_atomrsp(&ctx, resp_pke, req_pke, old,
					 sizeof(old), ofi_op_atomic_compare);
	assert_memory_equal(target, updated, sizeof(updated));
	resp_rx = test_proto_atomic_request_rx(&ctx, resp_pke);
	efa_proto_pke_handle_send_completion(resp_pke);
	efa_proto_pke_handle_send_completion(req_pke);
	efa_proto_pke_proc_received(resp_rx);
	assert_memory_equal(result, old, sizeof(old));
	test_proto_atomic_read_success(&ctx, 2, FI_ATOMIC | FI_READ);
	test_proto_atomic_assert_clean(&ctx, ctx.next_msg_id + 1);
	test_proto_atomic_assert_cq_empty(&ctx);
	efa_unit_test_buff_destruct(&ctx.send_buff);
}

static void test_proto_atomic_responder_rejects_rma(
	struct efa_unit_test_atomic_ctx *ctx, enum fi_op op, int expected_err)
{
	struct efa_proto_pke *req_pke, *req_rx;
	uint8_t *target, *source, *compare, *result;
	uint32_t next_msg_id;
	int submitted_before;

	target = ctx->send_buff.buff;
	source = target + 16;
	compare = source + 16;
	result = compare + 16;
	target[0] = compare[0] = 1;
	source[0] = 2;
	result[0] = 0;
	ctx->ioc.addr = source;
	ctx->rma_ioc.addr = (uint64_t) target;
	next_msg_id = ctx->peer->next_msg_id;

	assert_int_equal(test_proto_atomic_fetch_compare_post(
				 ctx, op, 1, compare, result, FI_COMPLETION),
			 0);
	req_pke = test_proto_atomic_posted_pke(ctx);
	submitted_before = g_ibv_submitted_wr_id_cnt;
	req_rx = test_proto_atomic_request_rx(ctx, req_pke);

	assert_int_equal(
		test_proto_atomic_process_fetch_compare(req_rx, op),
		-expected_err);
	assert_int_equal(target[0], 1);
	assert_int_equal(result[0], 0);
	assert_int_equal(g_ibv_submitted_wr_id_cnt, submitted_before);
	test_proto_atomic_read_eq_error(
		ctx, expected_err, FI_EFA_ERR_RMA_ADDR);
	test_proto_atomic_fail_request(
		ctx, req_pke, FI_ATOMIC | FI_READ, next_msg_id + 1);
}

struct test_proto_atomic_invalid_hdr {
	uint32_t op;
	uint32_t datatype;
};

static void test_proto_atomic_responder_rejects_invalid_hdr(
	struct efa_unit_test_atomic_ctx *ctx, enum fi_op request_op,
	const struct test_proto_atomic_invalid_hdr *invalid_hdrs,
	size_t invalid_hdr_count)
{
	struct efa_proto_rta_hdr *rta_hdr;
	struct efa_proto_pke *req_pke, *req_rx;
	uint8_t *target, *source, *compare, *result;
	uint32_t next_msg_id;
	int submitted_before;
	size_t i;

	target = ctx->send_buff.buff;
	source = target + 16;
	compare = source + 16;
	result = compare + 16;
	ctx->ioc.addr = source;
	ctx->rma_ioc.addr = (uint64_t) target;

	for (i = 0; i < invalid_hdr_count; i++) {
		target[0] = compare[0] = 1;
		source[0] = 2;
		result[0] = 0;
		next_msg_id = ctx->peer->next_msg_id;

		assert_int_equal(test_proto_atomic_fetch_compare_post(
					 ctx, request_op, 1, compare, result,
					 FI_COMPLETION),
				 0);
		req_pke = test_proto_atomic_posted_pke(ctx);
		req_rx = test_proto_atomic_request_rx(ctx, req_pke);
		rta_hdr = efa_proto_pke_get_rta_hdr(req_rx);
		rta_hdr->atomic_op = invalid_hdrs[i].op;
		rta_hdr->atomic_datatype = invalid_hdrs[i].datatype;
		submitted_before = g_ibv_submitted_wr_id_cnt;

		assert_int_equal(
			test_proto_atomic_process_fetch_compare(
				req_rx, request_op),
			-FI_EINVAL);
		assert_int_equal(target[0], 1);
		assert_int_equal(result[0], 0);
		assert_int_equal(g_ibv_submitted_wr_id_cnt, submitted_before);
		test_proto_atomic_read_eq_error(ctx, FI_EINVAL,
						FI_EFA_ERR_INVALID_DATATYPE);
		test_proto_atomic_fail_request(
			ctx, req_pke, FI_ATOMIC | FI_READ,
			next_msg_id + 1);
	}
}

void test_proto_atomic_fetch_compare_responder_rejects_invalid_op_datatype(
	void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_atomic_ctx ctx;
	const struct test_proto_atomic_invalid_hdr fetch_invalid_hdrs[] = {
		{FI_CSWAP, FI_UINT8},
		{FI_BOR, FI_FLOAT},
		{OFI_SWAP_OP_LAST, FI_UINT8},
		{FI_SUM, OFI_DATATYPE_CNT},
	};
	const struct test_proto_atomic_invalid_hdr compare_invalid_hdrs[] = {
		{FI_SUM, FI_UINT8},
		{FI_MSWAP, FI_FLOAT},
	};

	test_proto_atomic_setup(resource, &ctx);
	g_efa_unit_test_mocks.efa_qp_post_send =
		efa_mock_efa_qp_post_send_return_mock;
	will_return_int_always(efa_mock_efa_qp_post_send_return_mock, 0);

	test_proto_atomic_responder_rejects_invalid_hdr(
		&ctx, FI_SUM, fetch_invalid_hdrs,
		ARRAY_SIZE(fetch_invalid_hdrs));
	test_proto_atomic_responder_rejects_invalid_hdr(
		&ctx, FI_CSWAP, compare_invalid_hdrs,
		ARRAY_SIZE(compare_invalid_hdrs));
	efa_unit_test_buff_destruct(&ctx.send_buff);
}

void test_proto_atomic_read_responder_accepts_read_only_mr(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_atomic_ctx ctx;
	struct efa_proto_atomrsp_pkt *atomrsp;
	struct efa_proto_pke *req_pke, *req_rx, *resp_pke, *resp_rx;
	struct efa_mr *efa_mr;
	enum fi_hmem_iface saved_iface;
	int (*saved_copy_from)(uint64_t, void *, const void *, size_t);
	int (*saved_copy_to)(uint64_t, void *, const void *, size_t);
	uint8_t *target, *result;
	uint32_t next_msg_id;
	int ret;

	test_proto_atomic_setup_with_mr_access(
		resource, &ctx, FI_REMOTE_READ);
	target = ctx.send_buff.buff;
	result = target + 16;
	target[0] = 0x5a;
	result[0] = 0;
	ctx.rma_ioc.addr = (uint64_t) target;
	ctx.rma_ioc.key = fi_mr_key(ctx.send_buff.mr);
	g_efa_unit_test_mocks.efa_qp_post_send =
		efa_mock_efa_qp_post_send_return_mock;
	will_return_int_always(efa_mock_efa_qp_post_send_return_mock, 0);

	test_proto_atomic_responder_rejects_rma(&ctx, FI_SUM, FI_EACCES);
	test_proto_atomic_responder_rejects_rma(&ctx, FI_CSWAP, FI_EACCES);
	next_msg_id = ctx.peer->next_msg_id;
	target[0] = 0x5a;
	result[0] = 0;

	assert_int_equal(test_proto_atomic_fetch_compare_post(
				 &ctx, FI_ATOMIC_READ, 1, NULL, result,
				 FI_COMPLETION),
			 0);
	req_pke = test_proto_atomic_posted_pke(&ctx);
	req_rx = test_proto_atomic_request_rx(&ctx, req_pke);
	efa_mr = container_of(ctx.send_buff.mr, struct efa_mr, mr_fid);
	saved_iface = efa_mr->iface;
	saved_copy_from = hmem_ops[FI_HMEM_CUDA].copy_from_hmem;
	saved_copy_to = hmem_ops[FI_HMEM_CUDA].copy_to_hmem;
	efa_mr->iface = FI_HMEM_CUDA;
	hmem_ops[FI_HMEM_CUDA].copy_from_hmem =
		test_proto_atomic_hmem_copy_from;
	hmem_ops[FI_HMEM_CUDA].copy_to_hmem =
		test_proto_atomic_hmem_copy_to;
	test_proto_atomic_hmem_copy_from_calls = 0;
	test_proto_atomic_hmem_copy_to_calls = 0;

	ret = efa_proto_pke_proc_fetch_rta(req_rx);

	efa_mr->iface = saved_iface;
	hmem_ops[FI_HMEM_CUDA].copy_from_hmem = saved_copy_from;
	hmem_ops[FI_HMEM_CUDA].copy_to_hmem = saved_copy_to;
	assert_int_equal(ret, 0);
	assert_int_equal(test_proto_atomic_hmem_copy_from_calls, 1);
	assert_int_equal(test_proto_atomic_hmem_copy_to_calls, 0);

	resp_pke = test_proto_atomic_posted_pke(&ctx);
	assert_int_equal(efa_proto_pkt_type_of(resp_pke),
			 EFA_PROTO_ATOMRSP_PKT);
	atomrsp = (struct efa_proto_atomrsp_pkt *) resp_pke->wiredata;
	assert_int_equal(atomrsp->data[0], target[0]);
	assert_int_equal(target[0], 0x5a);

	resp_rx = test_proto_atomic_atomrsp(
		&ctx, req_pke->ope->ope_id, atomrsp->data,
		atomrsp->hdr.seg_length);
	efa_proto_pke_handle_send_completion(resp_pke);
	efa_proto_pke_handle_send_completion(req_pke);
	efa_proto_pke_handle_atomrsp_recv(resp_rx);
	assert_int_equal(result[0], 0x5a);
	test_proto_atomic_read_success(&ctx, 1, FI_ATOMIC | FI_READ);
	test_proto_atomic_assert_clean(&ctx, next_msg_id + 1);
	test_proto_atomic_assert_cq_empty(&ctx);
	efa_unit_test_buff_destruct(&ctx.send_buff);
}

/**
 * @brief Set up an endpoint and a peer that the runt read protocol can be used
 *        with, and register a source buffer larger than the runt.
 *
 * Runting has only been qualified for the HMEM interfaces, so host memory has a
 * runt size of 0 by default and would never select the protocol. Overriding the
 * FI_HMEM_SYSTEM thresholds keeps this coverage runnable on an instance with no
 * GPU; efa_unit_test_mocks_teardown() restores g_efa_hmem_info from its backup
 * after every test, so the overrides do not leak.
 *
 * The spoofed device generation does have to be put back by hand, via
 * restore_proto_runtread_device_version(), which the caller must call as soon as
 * protocol selection is done -- cmocka longjmps out of a failing assertion, so
 * restoring at the end of a test would leak into every later test.
 *
 * Skips the test on a platform whose device cannot do RDMA read, since the whole
 * protocol is predicated on the receiver reading the tail.
 */
static struct efa_proto_ep *
setup_proto_runtread_test(struct efa_resource *resource,
			  struct efa_unit_test_buff *send_buff,
			  fi_addr_t *peer_addr, struct efa_proto_peer **peer,
			  uint32_t *saved_vendor_part_id)
{
	struct efa_hmem_info *info = &g_efa_hmem_info[FI_HMEM_SYSTEM];
	struct efa_proto_ep *ep;

	if (!efa_device_support_rdma_read()) {
		skip();
		return NULL;
	}

	ep = setup_proto_select_test(resource, peer_addr);
	efa_unit_test_buff_construct(send_buff, resource,
				     EFA_UNIT_TEST_PROTO_RUNTREAD_LEN);

	*peer = efa_proto_ep_get_peer_explicit(ep, *peer_addr);
	(*peer)->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;
	(*peer)->extra_info[0] |= EFA_PROTO_EXTRA_FEATURE_RDMA_READ;

	/*
	 * efa_proto_interop_rdma_read() also compares the two sides' device
	 * generations, so make them agree.
	 */
	*saved_vendor_part_id = g_efa_selected_device_list[0].ibv_attr.vendor_part_id;
	g_efa_selected_device_list[0].ibv_attr.vendor_part_id = 0xEFA1;
	(*peer)->device_version = 0xEFA1;
	ep->use_device_rdma = true;

	info->runt_size = EFA_UNIT_TEST_PROTO_RUNT_SIZE;
	efa_proto_protocol_runtread.min_size[FI_HMEM_SYSTEM] = EFA_UNIT_TEST_PROTO_RUNTREAD_LEN;
	efa_proto_protocol_longread.min_size[FI_HMEM_SYSTEM] = EFA_UNIT_TEST_PROTO_RUNTREAD_LEN;

	/* The medium protocol is tried first and must decline this size. */
	assert_true(EFA_UNIT_TEST_PROTO_RUNTREAD_LEN > efa_proto_protocol_medium.max_size[FI_HMEM_SYSTEM]);

	return ep;
}

static void restore_proto_runtread_device_version(uint32_t saved_vendor_part_id)
{
	g_efa_selected_device_list[0].ibv_attr.vendor_part_id =
		saved_vendor_part_id;
}

/**
 * @brief Test that the runt read protocol is selected for a message past the
 *        interface's minimum read size when the source buffer is registered.
 */
void test_proto_select_runtread_for_large_msg(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_buff send_buff;
	struct efa_proto_ep *ep;
	struct efa_proto_peer *peer;
	struct efa_proto_ope *txe;
	struct efa_proto_protocol *proto = NULL;
	fi_addr_t peer_addr;
	uint32_t saved_vendor_part_id;
	struct fi_msg msg = {0};
	struct iovec iov;
	int err;

	ep = setup_proto_runtread_test(resource, &send_buff, &peer_addr, &peer,
				       &saved_vendor_part_id);

	iov.iov_base = send_buff.buff;
	iov.iov_len = send_buff.size;
	efa_unit_test_construct_msg(&msg, &iov, 1, peer_addr, NULL, 0,
				    (void **) &send_buff.mr);

	txe = ofi_buf_alloc(ep->base_ep.txe_pool);
	assert_non_null(txe);

	err = efa_proto_proto_select_send_protocol(ep, peer, &msg, ofi_op_msg, 0,
						 txe, &proto);
	restore_proto_runtread_device_version(saved_vendor_part_id);

	assert_int_equal(err, 0);
	assert_non_null(proto);
	assert_ptr_equal(proto, &efa_proto_protocol_runtread);

	ofi_buf_free(txe);
	efa_unit_test_buff_destruct(&send_buff);
}

/**
 * @brief The runt read protocol sends the runt over several REQ packets, each
 *        carrying the read iov array the receiver needs for the tail.
 *
 * The receiver reassembles the runt from msg_length and seg_offset and learns
 * where the rest of the message lives from runt_length plus the read iov array
 * that follows the header, so a gap in the segments or a missing iov silently
 * corrupts its copy.
 */
void test_proto_runtread_construct_pkes_carries_read_iov(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_buff send_buff;
	struct efa_proto_ep *ep;
	struct efa_proto_peer *peer;
	struct efa_proto_ope_runt_sender *runt;
	struct efa_proto_ope *txe;
	struct efa_proto_protocol *proto = NULL;
	struct efa_proto_runtread_rtm_base_hdr *rtm_hdr;
	fi_addr_t peer_addr;
	uint32_t saved_vendor_part_id;
	struct fi_msg msg = {0};
	struct iovec iov;
	size_t i, expected_offset = 0;
	uint64_t pke_send_flags;
	int err;

	ep = setup_proto_runtread_test(resource, &send_buff, &peer_addr, &peer,
				       &saved_vendor_part_id);

	iov.iov_base = send_buff.buff;
	iov.iov_len = send_buff.size;
	efa_unit_test_construct_msg(&msg, &iov, 1, peer_addr, NULL, 0,
				    (void **) &send_buff.mr);

	txe = ofi_buf_alloc(ep->base_ep.txe_pool);
	assert_non_null(txe);

	/* Drive the same sequence efa_proto_msg_generic_send() drives. */
	err = efa_proto_proto_select_send_protocol(ep, peer, &msg, ofi_op_msg, 0,
						 txe, &proto);
	assert_int_equal(err, 0);
	assert_ptr_equal(proto, &efa_proto_protocol_runtread);

	efa_proto_proto_txe_fill(txe, ep, peer, &msg, ofi_op_msg, 0, 0, 0, proto);
	runt = efa_unit_test_runt_sender(txe);
	txe->msg_id = peer->next_msg_id++;

	err = proto->construct_tx_pkes(ep, txe, &pke_send_flags);
	restore_proto_runtread_device_version(saved_vendor_part_id);
	assert_int_equal(err, 0);

	/*
	 * The runt is only the head of the message; if it covered all of it the
	 * medium protocol should have won the selection.
	 */
	assert_int_equal(runt->bytes_runt, EFA_UNIT_TEST_PROTO_RUNT_SIZE);
	assert_true(runt->bytes_runt < txe->total_len);
	assert_true(ep->send_pkt_entry_vec_size > 1);
	assert_true(ep->send_pkt_entry_vec_size <= EFA_UNIT_TEST_PROTO_MAX_PKES);

	/*
	 * The peer-abort protocol reads txe->req_pkt_type to tell a two-sided RTM
	 * from an operation it does not handle.
	 */
	assert_int_equal(txe->req_pkt_type, EFA_PROTO_RUNTREAD_MSGRTM_PKT);

	for (i = 0; i < ep->send_pkt_entry_vec_size; ++i) {
		struct efa_proto_pke *pke = ep->send_pkt_entry_vec[i];
		struct fi_rma_iov *read_iov;

		assert_non_null(pke);
		assert_ptr_equal(
			pke->handle_pke,
			&efa_proto_proto_runtread_handle_rtm_send_completion);
		assert_ptr_equal(pke->ope, txe);
		assert_true(pke->payload_size > 0);

		rtm_hdr = efa_proto_pke_get_runtread_rtm_base_hdr(pke);
		assert_int_equal(rtm_hdr->msg_length, txe->total_len);
		assert_int_equal(rtm_hdr->runt_length, runt->bytes_runt);
		assert_int_equal(rtm_hdr->send_id, txe->ope_id);
		assert_int_equal(rtm_hdr->read_iov_count, txe->iov_count);
		assert_int_equal(rtm_hdr->seg_offset, expected_offset);

		/* The read iov array sits immediately after the REQ header. */
		read_iov = (struct fi_rma_iov *) (pke->wiredata +
						  efa_proto_pke_get_req_hdr_size(pke));
		assert_int_equal(read_iov[0].addr, (uint64_t) send_buff.buff);
		assert_int_equal(read_iov[0].len, send_buff.size);
		assert_int_equal(read_iov[0].key, fi_mr_key(send_buff.mr));

		expected_offset += pke->payload_size;
	}

	/* The REQ packets carry exactly the runt, no more and no less. */
	assert_int_equal(expected_offset, runt->bytes_runt);
	proto->handle_tx_pkes_posted(ep, txe);
	assert_int_equal(peer->num_runt_bytes_in_flight, runt->bytes_runt);

	for (i = 0; i < ep->send_pkt_entry_vec_size; ++i)
		efa_proto_pke_release_tx(ep->send_pkt_entry_vec[i]);
	efa_proto_txe_release(txe);
	assert_int_equal(peer->num_runt_bytes_in_flight, 0);
	efa_unit_test_buff_destruct(&send_buff);
}

/* The bound environment variables and the values the bounds tests give them */
static const char *const test_proto_bound_envs[][2] = {
	{ "FI_EFA_INTER_MAX_EAGER_MESSAGE_SIZE", "4000" },
	{ "FI_EFA_INTER_MAX_MEDIUM_MESSAGE_SIZE", "1000" },
	{ "FI_EFA_INTER_MIN_READ_MESSAGE_SIZE", "2000" },
	{ "FI_EFA_INTER_MAX_EAGER_WRITE_SIZE", "5000" },
	{ "FI_EFA_INTER_MIN_READ_WRITE_SIZE", "3000" },
};

void test_proto_bound_param_registration(void **state){
	struct fi_param *params;
	size_t i;
	int count, j;
	bool found;

	(void) state;
	assert_int_equal(fi_getparams(&params, &count), FI_SUCCESS);

	for (i = 0; i < ARRAY_SIZE(test_proto_bound_envs); ++i) {
		found = false;
		for (j = 0; j < count; ++j) {
			if (strcmp(params[j].name, test_proto_bound_envs[i][0]))
				continue;
			found = true;
			assert_int_equal(params[j].type, FI_PARAM_SIZE_T);
		}
		assert_true(found);
	}
	fi_freeparams(params);
}

/**
 * @brief Test the bound defaults of each policy, and that the bound
 *        environment variables set the bounds they map to, as the
 *        per-interface thresholds did: HMEM with p2p ignores the medium
 *        variable, and HMEM without p2p takes the host policy in its own slot.
 *        efa_unit_test_mocks_teardown() restores the bounds.
 */
void test_proto_bounds_env_mapping(void **state)
{
	size_t max_one_packet_longcts_size =
		g_efa_selected_device_list[0].ibv_port_attr.max_msg_sz -
		sizeof(struct efa_proto_longcts_msgrtm_hdr);
	size_t longcts_min = 4000 < max_one_packet_longcts_size ?
		max_one_packet_longcts_size + 1 : 0;
#if HAVE_CUDA || HAVE_NEURON || HAVE_ROCR
	size_t rm = g_efa_selected_device_list[0].ibv_port_attr.max_msg_sz - efa_proto_pkt_type_get_max_hdr_size() + 1;
#else
	size_t rm = 1;
#endif
	const struct {
		enum fi_hmem_iface target, policy;
		bool env;
		struct efa_proto_protocol *proto;
		size_t min, max;
	} cases[] = {
		{ FI_HMEM_SYSTEM, FI_HMEM_SYSTEM, false, &efa_proto_protocol_eager, 0, SIZE_MAX },
		{ FI_HMEM_SYSTEM, FI_HMEM_SYSTEM, false, &efa_proto_protocol_eager_write, 0, SIZE_MAX },
		{ FI_HMEM_SYSTEM, FI_HMEM_SYSTEM, false, &efa_proto_protocol_medium, 0, EFA_DEFAULT_INTER_MAX_MEDIUM_MESSAGE_SIZE },
		{ FI_HMEM_SYSTEM, FI_HMEM_SYSTEM, false, &efa_proto_protocol_runtread, EFA_DEFAULT_INTER_MIN_READ_MESSAGE_SIZE, SIZE_MAX },
		{ FI_HMEM_SYSTEM, FI_HMEM_SYSTEM, false, &efa_proto_protocol_longread, EFA_DEFAULT_INTER_MIN_READ_MESSAGE_SIZE, SIZE_MAX },
		{ FI_HMEM_SYSTEM, FI_HMEM_SYSTEM, false, &efa_proto_protocol_longcts, 0, SIZE_MAX },
		{ FI_HMEM_SYSTEM, FI_HMEM_SYSTEM, false, &efa_proto_protocol_longread_write, EFA_DEFAULT_INTER_MIN_READ_WRITE_SIZE, SIZE_MAX },
		{ FI_HMEM_SYSTEM, FI_HMEM_SYSTEM, true, &efa_proto_protocol_eager, 0, 4000 },
		{ FI_HMEM_SYSTEM, FI_HMEM_SYSTEM, true, &efa_proto_protocol_eager_write, 0, 5000 },
		{ FI_HMEM_SYSTEM, FI_HMEM_SYSTEM, true, &efa_proto_protocol_medium, 0, 1000 },
		{ FI_HMEM_SYSTEM, FI_HMEM_SYSTEM, true, &efa_proto_protocol_runtread, 2000, SIZE_MAX },
		{ FI_HMEM_SYSTEM, FI_HMEM_SYSTEM, true, &efa_proto_protocol_longread, 2000, SIZE_MAX },
		{ FI_HMEM_SYSTEM, FI_HMEM_SYSTEM, true, &efa_proto_protocol_longcts, longcts_min, SIZE_MAX },
		{ FI_HMEM_SYSTEM, FI_HMEM_SYSTEM, true, &efa_proto_protocol_longread_write, 3000, SIZE_MAX },
		{ FI_HMEM_CUDA, FI_HMEM_CUDA, false, &efa_proto_protocol_medium, 0, 0 },
		{ FI_HMEM_CUDA, FI_HMEM_CUDA, false, &efa_proto_protocol_longread, rm, SIZE_MAX },
		{ FI_HMEM_CUDA, FI_HMEM_CUDA, false, &efa_proto_protocol_longread_write, rm, SIZE_MAX },
		{ FI_HMEM_CUDA, FI_HMEM_CUDA, true, &efa_proto_protocol_eager, 0, 4000 },
		{ FI_HMEM_CUDA, FI_HMEM_CUDA, true, &efa_proto_protocol_eager_write, 0, 5000 },
		{ FI_HMEM_CUDA, FI_HMEM_CUDA, true, &efa_proto_protocol_medium, 0, 0 },
		{ FI_HMEM_CUDA, FI_HMEM_CUDA, true, &efa_proto_protocol_runtread, 2000, SIZE_MAX },
		{ FI_HMEM_CUDA, FI_HMEM_CUDA, true, &efa_proto_protocol_longread_write, 3000, SIZE_MAX },
		{ FI_HMEM_CUDA, FI_HMEM_SYSTEM, true, &efa_proto_protocol_medium, 0, 1000 },
		{ FI_HMEM_SYNAPSEAI, FI_HMEM_SYNAPSEAI, true, &efa_proto_protocol_eager, 0, 4000 },
		{ FI_HMEM_SYNAPSEAI, FI_HMEM_SYNAPSEAI, true, &efa_proto_protocol_eager_write, 0, 5000 },
		{ FI_HMEM_SYNAPSEAI, FI_HMEM_SYNAPSEAI, true, &efa_proto_protocol_medium, 0, 0 },
		{ FI_HMEM_SYNAPSEAI, FI_HMEM_SYNAPSEAI, true, &efa_proto_protocol_runtread, 1, SIZE_MAX },
		{ FI_HMEM_SYNAPSEAI, FI_HMEM_SYNAPSEAI, true, &efa_proto_protocol_longread, 1, SIZE_MAX },
		{ FI_HMEM_SYNAPSEAI, FI_HMEM_SYNAPSEAI, true, &efa_proto_protocol_longread_write, 1, SIZE_MAX },
	};
	size_t i, j;

	for (i = 0; i < ARRAY_SIZE(cases); i++) {
		for (j = 0; j < ARRAY_SIZE(test_proto_bound_envs); j++) {
			if (cases[i].env)
				setenv(test_proto_bound_envs[j][0], test_proto_bound_envs[j][1], 1);
			else
				unsetenv(test_proto_bound_envs[j][0]);
		}
		efa_proto_proto_init_bounds_for_iface(cases[i].target, cases[i].policy);
		/* Clear the variables before asserting, so a failure cannot leak them */
		for (j = 0; j < ARRAY_SIZE(test_proto_bound_envs); j++)
			unsetenv(test_proto_bound_envs[j][0]);

		assert_int_equal(cases[i].proto->min_size[cases[i].target], cases[i].min);
		assert_int_equal(cases[i].proto->max_size[cases[i].target], cases[i].max);
	}
}

/*
 * Check the inject size of the RDM prov info built with the current bounds, and
 * that an endpoint opened with it reports it for every inject option.
 */
static void test_proto_assert_inject_size(struct efa_resource *resource, size_t expected)
{
	const int optnames[] = { FI_OPT_INJECT_MSG_SIZE, FI_OPT_INJECT_TAGGED_SIZE, FI_OPT_INJECT_RMA_SIZE };
	struct fi_info *info;
	struct fid_ep *ep;
	size_t i, val, len;

	assert_int_equal(efa_prov_info_alloc_for_proto(&info, &g_efa_selected_device_list[0]), 0);
	assert_int_equal(info->tx_attr->inject_size, expected);
	fi_freeinfo(info);

	info = fi_dupinfo(resource->info);
	assert_non_null(info);
	info->tx_attr->inject_size = expected;
	assert_int_equal(fi_endpoint(resource->domain, info, &ep, NULL), 0);
	for (i = 0; i < ARRAY_SIZE(optnames); i++) {
		len = sizeof(val);
		assert_int_equal(fi_getopt(&ep->fid, FI_OPT_ENDPOINT, optnames[i], &val, &len), 0);
		assert_int_equal(val, expected);
	}
	assert_int_equal(fi_close(&ep->fid), 0);
	fi_freeinfo(info);
}

/**
 * @brief Test that the eager and eager_write MAX bounds leave the advertised
 *        inject size alone, since an FI_INJECT operation ignores them.
 */
void test_proto_bounds_keep_inject_size(void **state)
{
	struct efa_resource *resource = *state;
	struct fi_info *info;
	size_t inject_size;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	assert_int_equal(efa_prov_info_alloc_for_proto(&info, &g_efa_selected_device_list[0]), 0);
	inject_size = info->tx_attr->inject_size;
	fi_freeinfo(info);

	efa_proto_protocol_eager.max_size[FI_HMEM_SYSTEM] = 0;
	efa_proto_protocol_eager_write.max_size[FI_HMEM_SYSTEM] = 0;
	test_proto_assert_inject_size(resource, inject_size);
}
