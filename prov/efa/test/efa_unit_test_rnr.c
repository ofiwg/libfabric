/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "efa_unit_tests.h"
#include "proto/efa_proto_cq.h"
#include "efa_proto_pke_cmd.h"
#include "efa_proto_pke_utils.h"

void test_efa_rnr_queue_and_resend_impl(void **state, uint32_t op)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_buff send_buff;
	struct efa_ep_addr raw_addr;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_ope *txe;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_cq *efa_proto_cq;
	struct efa_ibv_cq *ibv_cq;
	size_t raw_addr_len = sizeof(raw_addr);
	fi_addr_t peer_addr;
	uint64_t wr_id;
	int ret;

	/* disable shm to force using efa device to send */
	efa_unit_test_resource_construct_rdm_shm_disabled(resource);
	efa_unit_test_buff_construct(&send_buff, resource, 4096 /* buff_size */);
	/* Create and register a fake peer */
	ret = fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len);
	assert_int_equal(ret, 0);
	raw_addr.qpn = 0;
	raw_addr.qkey = 0x1234;

	ret = fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL);
	assert_int_equal(ret, 1);

	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);
	/* Add mock for efa_qp_post_send */
	g_efa_unit_test_mocks.efa_qp_post_send = &efa_mock_efa_qp_post_send_return_mock;
	will_return_int_maybe(efa_mock_efa_qp_post_send_return_mock, 0);
	assert_int_equal(efa_unit_test_get_ope_list_length(efa_proto_ep, EFA_PROTO_TXE), 0);

	if (op == ofi_op_msg)
		ret = fi_send(resource->ep, send_buff.buff, send_buff.size, fi_mr_desc(send_buff.mr), peer_addr, NULL /* context */);
	else
		ret = fi_tsend(resource->ep, send_buff.buff, send_buff.size, fi_mr_desc(send_buff.mr), peer_addr, 1234, NULL /* context */);
	assert_int_equal(ret, 0);
	assert_true(efa_unit_test_get_ope_list_length(efa_proto_ep, EFA_PROTO_TXE) > 0);
	assert_int_equal(g_ibv_submitted_wr_id_cnt, 1);

	txe = efa_unit_test_get_first_ope(efa_proto_ep, EFA_PROTO_TXE);

	efa_proto_cq = container_of(resource->cq, struct efa_proto_cq, efa_cq.util_cq.cq_fid.fid);
	ibv_cq = &efa_proto_cq->efa_cq.ibv_cq;

	wr_id = (uint64_t) g_ibv_submitted_wr_id_vec[0];

	pkt_entry = efa_proto_cq_get_pke_from_wr_id(ibv_cq, wr_id);

	efa_proto_pke_set_ope(pkt_entry, txe);

	efa_proto_ep_record_tx_op_completed(efa_proto_ep, pkt_entry);

	efa_proto_ep_queue_rnr_pkt(efa_proto_ep, pkt_entry);
	assert_int_equal(pkt_entry->flags & EFA_PROTO_PKE_RNR_RETRANSMIT, EFA_PROTO_PKE_RNR_RETRANSMIT);
	assert_int_equal(efa_proto_ep->efa_rnr_queued_pkt_cnt, 1);
	assert_int_equal(efa_proto_ep_get_peer_explicit(efa_proto_ep, peer_addr)->rnr_queued_pkt_cnt, 1);
	assert_true(efa_proto_ep->needs_progress);
	assert_false(dlist_empty(&efa_proto_cq->progress_ep_list));
	/* First RNR must NOT put the peer in backoff. */
	assert_int_equal(efa_proto_ep_get_peer_explicit(efa_proto_ep, peer_addr)->flags & EFA_PROTO_PEER_IN_BACKOFF, 0);

	ret = efa_proto_ep_post_queued_pkts(efa_proto_ep, &txe->queued_pkts);
	assert_int_equal(ret, 0);
	assert_int_equal(pkt_entry->flags & EFA_PROTO_PKE_RNR_RETRANSMIT, EFA_PROTO_PKE_RNR_RETRANSMIT);
	assert_int_equal(efa_proto_ep->efa_rnr_queued_pkt_cnt, 0);
	assert_int_equal(efa_proto_ep_get_peer_explicit(efa_proto_ep, peer_addr)->rnr_queued_pkt_cnt, 0);

	/*
	 * Simulate the reposted packet receiving RNR a second time. Because the
	 * EFA_PROTO_PKE_RNR_RETRANSMIT flag survived the repost, this second RNR
	 * must now put the peer into backoff mode (exponential backoff). This
	 * is the behavior documented in efa_proto_ep_queue_rnr_pkt() ("The second
	 * time RNR is encountered, the endpoint will put the peer in backoff
	 * mode") and the regression this test guards against.
	 */
	efa_proto_ep_record_tx_op_completed(efa_proto_ep, pkt_entry);
	efa_proto_ep_queue_rnr_pkt(efa_proto_ep, pkt_entry);
	assert_int_equal(pkt_entry->flags & EFA_PROTO_PKE_RNR_RETRANSMIT, EFA_PROTO_PKE_RNR_RETRANSMIT);
	assert_int_equal(efa_proto_ep->efa_rnr_queued_pkt_cnt, 1);
	assert_int_equal(efa_proto_ep_get_peer_explicit(efa_proto_ep, peer_addr)->rnr_queued_pkt_cnt, 1);
	assert_int_equal(efa_proto_ep_get_peer_explicit(efa_proto_ep, peer_addr)->flags & EFA_PROTO_PEER_IN_BACKOFF,
			 EFA_PROTO_PEER_IN_BACKOFF);
	assert_int_not_equal(efa_proto_ep_get_peer_explicit(efa_proto_ep, peer_addr)->rnr_backoff_wait_time, 0);

	/*
	 * While the peer is in backoff, reposting must return -FI_EAGAIN and
	 * leave the packet queued with the queued-packet counters restored.
	 */
	ret = efa_proto_ep_post_queued_pkts(efa_proto_ep, &txe->queued_pkts);
	assert_int_equal(ret, -FI_EAGAIN);
	assert_true(pkt_entry->flags & EFA_PROTO_PKE_IN_OPE_QUEUED_PKTS);
	assert_int_equal(efa_proto_ep->efa_rnr_queued_pkt_cnt, 1);
	assert_int_equal(efa_proto_ep_get_peer_explicit(efa_proto_ep, peer_addr)->rnr_queued_pkt_cnt, 1);

	/* Simulate the backoff period expiring. */
	efa_proto_ep_get_peer_explicit(efa_proto_ep, peer_addr)->flags &= ~EFA_PROTO_PEER_IN_BACKOFF;

	/* Repost again and drive a successful send completion to clean up. */
	ret = efa_proto_ep_post_queued_pkts(efa_proto_ep, &txe->queued_pkts);
	assert_int_equal(ret, 0);
	assert_int_equal(efa_proto_ep->efa_rnr_queued_pkt_cnt, 0);
	assert_int_equal(efa_proto_ep_get_peer_explicit(efa_proto_ep, peer_addr)->rnr_queued_pkt_cnt, 0);
	assert_int_not_equal(efa_proto_ep_get_peer_explicit(efa_proto_ep, peer_addr)->rnr_backoff_wait_time, 0);

	efa_proto_pke_handle_send_completion(pkt_entry);
	assert_int_equal(efa_proto_ep_get_peer_explicit(efa_proto_ep, peer_addr)->rnr_backoff_wait_time, 0);
	assert_int_equal(efa_proto_ep_get_peer_explicit(efa_proto_ep, peer_addr)->flags & EFA_PROTO_PEER_IN_BACKOFF, 0);

	efa_unit_test_buff_destruct(&send_buff);
}

/**
 * @brief this test validate that during RNR queuing and resending,
 * the "rnr_queued_pkt_cnt" in endpoint and peer were properly updated,
 * so is the EFA_PROTO_PKE_RNR_RETRANSMIT flag.
 */
void test_efa_rnr_queue_and_resend_msg(void **state)
{
	return test_efa_rnr_queue_and_resend_impl(state, ofi_op_msg);
}

/**
 * @brief this test validate that during RNR queuing and resending,
 * the "rnr_queued_pkt_cnt" in endpoint and peer were properly updated,
 * so is the EFA_PROTO_PKE_RNR_RETRANSMIT flag for tagged messages
 */
void test_efa_rnr_queue_and_resend_tagged(void **state)
{
	return test_efa_rnr_queue_and_resend_impl(state, ofi_op_tagged);
}

/**
 * @brief Verify that a pkt is released when efa_proto_ep_post_queued_pkts
 * encounters a non-EAGAIN error on repost, so it does not leak.
 */
void test_efa_proto_ep_post_queued_pkts_releases_pkt_on_error(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_unit_test_buff send_buff;
	struct efa_ep_addr raw_addr;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_ope *txe;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_cq *efa_proto_cq;
	struct efa_ibv_cq *ibv_cq;
	size_t raw_addr_len = sizeof(raw_addr);
	fi_addr_t peer_addr;
	uint64_t wr_id;
	int ret;

	efa_unit_test_resource_construct_rdm_shm_disabled(resource);
	efa_unit_test_buff_construct(&send_buff, resource, 4096);

	ret = fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len);
	assert_int_equal(ret, 0);
	raw_addr.qpn = 0;
	raw_addr.qkey = 0x1234;
	ret = fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL);
	assert_int_equal(ret, 1);

	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep,
				  base_ep.util_ep.ep_fid);

	/* First send succeeds */
	g_efa_unit_test_mocks.efa_qp_post_send =
		&efa_mock_efa_qp_post_send_return_mock;
	will_return_int(efa_mock_efa_qp_post_send_return_mock, 0);

	ret = fi_send(resource->ep, send_buff.buff, send_buff.size,
		      fi_mr_desc(send_buff.mr), peer_addr, NULL);
	assert_int_equal(ret, 0);

	txe = efa_unit_test_get_first_ope(efa_proto_ep, EFA_PROTO_TXE);

	efa_proto_cq = container_of(resource->cq, struct efa_proto_cq,
				  efa_cq.util_cq.cq_fid.fid);
	ibv_cq = &efa_proto_cq->efa_cq.ibv_cq;
	wr_id = (uint64_t)g_ibv_submitted_wr_id_vec[0];
	pkt_entry = efa_proto_cq_get_pke_from_wr_id(ibv_cq, wr_id);
	pkt_entry->ope = txe;

	/* Simulate RNR: complete tx op, then queue for retransmit */
	efa_proto_ep_record_tx_op_completed(efa_proto_ep, pkt_entry);
	efa_proto_ep_queue_rnr_pkt(efa_proto_ep, pkt_entry);
	assert_false(dlist_empty(&txe->queued_pkts));

	/* Mock post_send to return fatal error on repost */
	g_efa_unit_test_mocks.efa_qp_post_send =
		&efa_mock_efa_qp_post_send_return_mock;
	will_return_int(efa_mock_efa_qp_post_send_return_mock, EIO);

	ret = efa_proto_ep_post_queued_pkts(efa_proto_ep, &txe->queued_pkts);
	assert_int_not_equal(ret, 0);
	assert_int_not_equal(ret, -FI_EAGAIN);

	/*
	 * The proof that the pkt was released is in the test teardown:
	 * ofi_bufpool_destroy asserts that all entries have been returned
	 * (use_cnt == 0); a leaked pkt makes that assertion fire during
	 * endpoint close.
	 */
	efa_unit_test_buff_destruct(&send_buff);
}
