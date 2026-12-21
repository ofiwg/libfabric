#include "efa_unit_tests.h"
#include "proto/efa_proto_pke_rtm.h"
#include "proto/efa_proto_pke_rta.h"
#include "proto/efa_proto_pke_rtw.h"
#include "proto/efa_proto_pke_utils.h"
#include "proto/efa_proto_pke_cmd.h"
#include "proto/efa_proto_pke_nonreq.h"
#include "proto/protocols/efa_proto_eager.h"
#include "proto/protocols/efa_proto_longcts.h"
#include "proto/protocols/efa_proto_runtread.h"

/**
 * @brief Build an eager RTM TX packet the way the send path does.
 *
 * The eager protocol allocates its own packet entry and publishes it in
 * ep->send_pkt_entry_vec, so the packet comes back from there rather than
 * being allocated here. Protocol selection is what fills in
 * txe->req_pkt_type, which construct_tx_pkes() writes into the packet
 * header, so run it rather than setting up a subset of the TXE by hand.
 *
 * A peer is inserted at address 0, matching what the callers remove.
 *
 * @param[in]	resource	test resource with an already constructed ep
 * @param[out]	txe_out		the TXE the packet was built from
 * @returns the packet entry, owned by the endpoint's TX pool
 */
static struct efa_proto_pke *
efa_unit_test_construct_eager_rtm_pke(struct efa_resource *resource,
				      struct efa_proto_ope **txe_out)
{
	static char buf[16];
	struct iovec iov = {
		.iov_base = buf,
		.iov_len = sizeof(buf)
	};
	struct fi_msg msg = {0};
	struct efa_proto_ep *ep;
	struct efa_proto_peer *peer;
	struct efa_proto_iface *proto = NULL;
	struct efa_proto_ope *txe;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	uint64_t pke_send_flags;
	fi_addr_t peer_addr;

	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	/* Create and register a fake peer */
	assert_int_equal(
		fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 0;
	raw_addr.qkey = 0x1234;
	assert_int_equal(
		fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL),
		1);
	peer = efa_proto_ep_get_peer_explicit(ep, peer_addr);
	assert_non_null(peer);

	msg.addr = peer_addr;
	msg.msg_iov = &iov;
	msg.iov_count = 1;

	txe = ofi_buf_alloc(ep->base_ep.txe_pool);
	assert_non_null(txe);
	efa_proto_txe_construct(txe, ep, peer, &msg, ofi_op_msg,
				&efa_proto_longcts, 0, 0);

	efa_proto_select_send_protocol(ep, peer, &msg, ofi_op_msg, 0, txe,
					   &proto);
	assert_ptr_equal(proto, &efa_proto_eager);

	assert_int_equal(efa_proto_eager_construct_tx_pkes(
				 ep, txe, &pke_send_flags),
			 0);
	assert_int_equal(ep->send_pkt_entry_vec_size, 1);

	*txe_out = txe;
	return ep->send_pkt_entry_vec[0];
}

/**
 * @brief Test that efa_proto_pke_handle_send_completion does not crash
 * when peer has been removed (use-after-free fix).
 *
 * Scenario: A pkt_entry is submitted, then the peer is removed via
 * fi_av_remove (which calls peer_destruct, setting pkt_entry->peer = NULL
 * and releasing the txe). When the send completion arrives later,
 * the handler must not dereference the freed ope.
 */
void test_efa_proto_pke_handle_send_completion_peer_removed(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_ope *txe;
	fi_addr_t peer_addr = 0;
	int err;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);

	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	/*
	 * Build the TX pkt_entry through the eager protocol, which allocates it
	 * and hands it back in ep->send_pkt_entry_vec. Also inserts a peer at
	 * addr 0.
	 */
	pkt_entry = efa_unit_test_construct_eager_rtm_pke(resource, &txe);
	assert_non_null(pkt_entry);
	assert_non_null(txe);

	/* Simulate device submission */
	efa_proto_ep_record_tx_op_submitted(efa_proto_ep, pkt_entry);

	/* Remove peer from AV, which triggers peer_destruct:
	 * - sets pkt_entry->peer = NULL
	 * - releases the txe (ope is now freed/reused)
	 */
	err = fi_av_remove(resource->av, &peer_addr, 1, 0);
	assert_int_equal(err, 0);
	assert_null(pkt_entry->peer);
	assert_null(pkt_entry->ope);
	assert_int_equal(efa_unit_test_get_ope_list_length(efa_proto_ep, EFA_PROTO_TXE), 0);

	/* Simulate the send completion arriving after peer removal.
	 * The handler must not dereference pkt_entry->ope since
	 * peer_destruct already released the txe.
	 */
	efa_proto_pke_handle_send_completion(pkt_entry);
}

/**
 * @brief Test that efa_proto_pke_handle_tx_error does not crash
 * when peer has been removed (use-after-free fix).
 *
 * Same scenario as above but for the error path.
 */
void test_efa_proto_pke_handle_tx_error_peer_removed(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_ope *txe;
	fi_addr_t peer_addr = 0;
	int err;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);

	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	/*
	 * Build the TX pkt_entry through the eager protocol, which allocates it
	 * and hands it back in ep->send_pkt_entry_vec. Also inserts a peer at
	 * addr 0.
	 */
	pkt_entry = efa_unit_test_construct_eager_rtm_pke(resource, &txe);
	assert_non_null(pkt_entry);
	assert_non_null(txe);

	/* Simulate device submission */
	efa_proto_ep_record_tx_op_submitted(efa_proto_ep, pkt_entry);

	/* Remove peer from AV */
	err = fi_av_remove(resource->av, &peer_addr, 1, 0);
	assert_int_equal(err, 0);
	assert_null(pkt_entry->peer);
	assert_null(pkt_entry->ope);
	assert_int_equal(efa_unit_test_get_ope_list_length(efa_proto_ep, EFA_PROTO_TXE), 0);

	/* Simulate a TX error arriving after peer removal.
	 * The handler must not dereference pkt_entry->ope since
	 * peer_destruct already released the txe.
	 */
	efa_proto_pke_handle_tx_error(pkt_entry, EFA_IO_COMP_STATUS_LOCAL_ERROR_QP_INTERNAL_ERROR);
}

/**
 * @brief Test the efa_proto_pke_release_rx_list function
 *
 * @param state
 */
void test_efa_proto_pke_release_rx_list(void **state)
{
    struct efa_resource *resource = *state;
    struct efa_proto_ep *efa_proto_ep;
    struct efa_proto_pke *pke, *curr;
    int i;

    efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);

    efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

    /* Fake a rx pkt entry */
    pke = efa_proto_pke_alloc(efa_proto_ep, efa_proto_ep->efa_rx_pkt_pool, EFA_PROTO_PKE_FROM_EFA_RX_POOL);
    assert_non_null(pke);
    efa_proto_ep->efa_rx_pkts_posted = efa_base_ep_get_rx_pool_size(&efa_proto_ep->base_ep);

    /* link multiple pkes to this pke */
    for (i = 1; i < 10; i++) {
        curr = efa_proto_pke_alloc(efa_proto_ep, efa_proto_ep->efa_rx_pkt_pool, EFA_PROTO_PKE_FROM_EFA_RX_POOL);
        assert_non_null(curr);
        efa_proto_pke_append(pke, curr);
    }

    /* Release all entries in the linked list */
    efa_proto_pke_release_rx_list(pke);

    /**
     * Now the rx pkt buffer pool should be empty so we can destroy it
     * Otherwise there will be an assertion error on the use cnt is
     * is non-zero
     */
    ofi_bufpool_destroy(efa_proto_ep->efa_rx_pkt_pool);
    efa_proto_ep->efa_rx_pkt_pool = NULL;
}

void test_efa_proto_pke_alloc_rta_rxe(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_pke *pke;
	struct efa_proto_ope *rxe;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	fi_addr_t peer_addr = 0;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);

	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep,
				  base_ep.util_ep.ep_fid);

	/* Fake a rx pkt entry */
	pke = efa_proto_pke_alloc(efa_proto_ep, efa_proto_ep->efa_rx_pkt_pool,
				EFA_PROTO_PKE_FROM_EFA_RX_POOL);
	assert_non_null(pke);
	efa_proto_ep->efa_rx_pkts_posted =
		efa_base_ep_get_rx_pool_size(&efa_proto_ep->base_ep);

	/* Create and register a fake peer */
	assert_int_equal(
		fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 0;
	raw_addr.qkey = 0x1234;
	assert_int_equal(
		fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL),
		1);

	struct efa_proto_peer *peer = efa_proto_ep_get_peer_explicit(efa_proto_ep, 0);
	pke->peer = peer;

	rxe = efa_proto_pke_alloc_rta_rxe(pke, ofi_op_atomic);
	assert_true(rxe->internal_flags & EFA_PROTO_OPE_INTERNAL);

	efa_proto_rxe_release(rxe);
	efa_proto_pke_release_rx(pke);
}

void test_efa_proto_pke_alloc_rtw_rxe(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_pke *pke;
	struct efa_proto_ope *rxe;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	fi_addr_t peer_addr = 0;
	struct efa_proto_base_hdr *base_hdr;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);

	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep,
				  base_ep.util_ep.ep_fid);

	/* Fake a rx pkt entry */
	pke = efa_proto_pke_alloc(efa_proto_ep, efa_proto_ep->efa_rx_pkt_pool,
				EFA_PROTO_PKE_FROM_EFA_RX_POOL);
	assert_non_null(pke);
	efa_proto_ep->efa_rx_pkts_posted =
		efa_base_ep_get_rx_pool_size(&efa_proto_ep->base_ep);

	/* Create and register a fake peer */
	assert_int_equal(
		fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 0;
	raw_addr.qkey = 0x1234;
	assert_int_equal(
		fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL),
		1);

	base_hdr = efa_proto_pke_get_base_hdr(pke);
	/* Clean the flags to avoid having garbage value */
	base_hdr->flags = 0;

	struct efa_proto_peer *peer = efa_proto_ep_get_peer_explicit(efa_proto_ep, 0);
	pke->peer = peer;

	rxe = efa_proto_pke_alloc_rtw_rxe(pke, &efa_proto_eager_write);

	assert_true(rxe->internal_flags & EFA_PROTO_OPE_INTERNAL);
	assert_ptr_equal(rxe->proto, &efa_proto_eager_write);
	assert_int_equal(efa_proto_ope_recv_progress(rxe)->bytes_received, 0);
	assert_int_equal(efa_proto_ope_recv_progress(rxe)->bytes_copied, 0);

	efa_proto_rxe_release(rxe);
	efa_proto_pke_release_rx(pke);
}

void test_efa_proto_pke_alloc_rtr_rxe(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_pke *pke;
	struct efa_proto_ope *rxe;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	fi_addr_t peer_addr = 0;
	struct efa_proto_rtr_hdr *rtr_hdr;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);

	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep,
				  base_ep.util_ep.ep_fid);

	/* Fake a rx pkt entry */
	pke = efa_proto_pke_alloc(efa_proto_ep, efa_proto_ep->efa_rx_pkt_pool,
				EFA_PROTO_PKE_FROM_EFA_RX_POOL);
	assert_non_null(pke);
	efa_proto_ep->efa_rx_pkts_posted =
		efa_base_ep_get_rx_pool_size(&efa_proto_ep->base_ep);

	/* Create and register a fake peer */
	assert_int_equal(
		fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 0;
	raw_addr.qkey = 0x1234;
	assert_int_equal(
		fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL),
		1);

	rtr_hdr = (struct efa_proto_rtr_hdr *) pke->wiredata;
	memset(rtr_hdr, 0, sizeof(*rtr_hdr));
	rtr_hdr->type = EFA_PROTO_SHORT_RTR_PKT;

	struct efa_proto_peer *peer = efa_proto_ep_get_peer_explicit(efa_proto_ep, 0);
	pke->peer = peer;

	rxe = efa_proto_pke_alloc_rtr_rxe(pke, &efa_proto_short_rtr);

	assert_true(rxe->internal_flags & EFA_PROTO_OPE_INTERNAL);
	assert_ptr_equal(rxe->proto, &efa_proto_short_rtr);
	assert_int_equal(
		efa_proto_rxe_read_rsp_send_progress(rxe)->bytes_sent, 0);
	assert_int_equal(
		efa_proto_rxe_read_rsp_send_progress(rxe)->bytes_acked, 0);

	efa_proto_rxe_release(rxe);
	efa_proto_pke_release_rx(pke);
}

void test_efa_proto_pke_get_unexp(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_pke *pkt_entry, *unexp_pkt_entry;
	struct efa_proto_ep *efa_proto_ep;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);

	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	pkt_entry = efa_proto_pke_alloc(efa_proto_ep, efa_proto_ep->efa_rx_pkt_pool,
				      EFA_PROTO_PKE_FROM_EFA_RX_POOL);
	assert_non_null(pkt_entry);
	efa_proto_ep->efa_rx_pkts_posted = efa_base_ep_get_rx_pool_size(&efa_proto_ep->base_ep);

	unexp_pkt_entry = efa_proto_pke_get_unexp(&pkt_entry);
	assert_non_null(unexp_pkt_entry);

#if ENABLE_DEBUG
	/* The unexp pkt entry should be inserted to the rx_pkt_list */
	assert_int_equal(efa_unit_test_get_dlist_length(&efa_proto_ep->rx_pkt_list), 1);
#endif
}

/**
 * @brief Test packet entry flag tracking for double linked list insertion/removal
 *
 * This test verifies that packet entries correctly track their insertion status
 * in outstanding_tx_pkts and queued_pkts lists using internal flags, and that
 * the release function properly removes them from the appropriate lists.
 *
 * @param state
 */
void test_efa_proto_pke_flag_tracking(void **state)
{
	struct efa_proto_recv_progress *receiver;
	struct efa_resource *resource = *state;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_peer *peer;
	struct efa_proto_ope *txe;
	struct fi_msg msg = {0};
	char buf[16];
	struct iovec iov = {
		.iov_base = buf,
		.iov_len = sizeof(buf)
	};
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(struct efa_ep_addr);
	fi_addr_t peer_addr;
	int err, numaddr;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);

	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	/* Create a fake peer */
	err = fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len);
	assert_int_equal(err, 0);
	raw_addr.qpn = 1;
	raw_addr.qkey = 0x1234;
	numaddr = fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL);
	assert_int_equal(numaddr, 1);
	peer = efa_proto_ep_get_peer_explicit(efa_proto_ep, peer_addr);
	assert_non_null(peer);

	/* Create a txe */
	msg.addr = peer_addr;
	msg.iov_count = 1;
	msg.msg_iov = &iov;
	msg.desc = NULL;
	txe = ofi_buf_alloc(efa_proto_ep->base_ep.txe_pool);
	assert_non_null(txe);
	/* A reused slot's receive copy state must not survive the fill. */
	txe->proto = &efa_proto_longcts_rtr;
	receiver = &((struct efa_proto_txe_rtr *) txe)->receiver;
	receiver->bytes_queued_blocking_copy = 64;
	receiver->cuda_copy_method = EFA_PROTO_CUDA_COPY_LOCALREAD;
	efa_proto_txe_init_buffers(efa_proto_ep, &msg, txe);
	efa_proto_longcts_rtr.fill_txe(txe, efa_proto_ep, peer, &msg,
				       ofi_op_read_req, 0, 0);
	assert_int_equal(receiver->bytes_queued_blocking_copy, 0);
	assert_int_equal(receiver->cuda_copy_method,
			 EFA_PROTO_CUDA_COPY_UNSPEC);

	/* Allocate a packet entry */
	pkt_entry = efa_proto_pke_alloc(efa_proto_ep, efa_proto_ep->efa_tx_pkt_pool, EFA_PROTO_PKE_FROM_EFA_TX_POOL);
	assert_non_null(pkt_entry);
	efa_proto_pke_set_ope(pkt_entry, txe);
	pkt_entry->peer = peer;

	/* Initially, packet should not be in any list */
	assert_int_equal(pkt_entry->flags & EFA_PROTO_PKE_IN_PEER_OUTSTANDING_TX_PKTS, 0);
	assert_int_equal(pkt_entry->flags & EFA_PROTO_PKE_IN_OPE_QUEUED_PKTS, 0);
	assert_true(dlist_empty(&peer->outstanding_tx_pkts));
	assert_true(dlist_empty(&txe->queued_pkts));

	/* Test insertion into outstanding_tx_pkts */
	efa_proto_ep_record_tx_op_submitted(efa_proto_ep, pkt_entry);
	assert_int_not_equal(pkt_entry->flags & EFA_PROTO_PKE_IN_PEER_OUTSTANDING_TX_PKTS, 0);
	assert_int_equal(pkt_entry->flags & EFA_PROTO_PKE_IN_OPE_QUEUED_PKTS, 0);
	assert_false(dlist_empty(&peer->outstanding_tx_pkts));
	assert_true(dlist_empty(&txe->queued_pkts));

	/* Test removal from outstanding_tx_pkts */
	efa_proto_ep_record_tx_op_completed(efa_proto_ep, pkt_entry);
	assert_int_equal(pkt_entry->flags & EFA_PROTO_PKE_IN_PEER_OUTSTANDING_TX_PKTS, 0);
	assert_int_equal(pkt_entry->flags & EFA_PROTO_PKE_IN_OPE_QUEUED_PKTS, 0);
	assert_true(dlist_empty(&peer->outstanding_tx_pkts));
	assert_true(dlist_empty(&txe->queued_pkts));

	/* Test insertion into queued_pkts */
	efa_proto_ep_queue_rnr_pkt(efa_proto_ep, pkt_entry);
	assert_int_equal(pkt_entry->flags & EFA_PROTO_PKE_IN_PEER_OUTSTANDING_TX_PKTS, 0);
	assert_int_not_equal(pkt_entry->flags & EFA_PROTO_PKE_IN_OPE_QUEUED_PKTS, 0);
	assert_true(dlist_empty(&peer->outstanding_tx_pkts));
	assert_false(dlist_empty(&txe->queued_pkts));

	/* Test that release_tx removes from queued_pkts */
	efa_proto_pke_release_tx(pkt_entry);
	assert_true(dlist_empty(&peer->outstanding_tx_pkts));
	assert_true(dlist_empty(&txe->queued_pkts));

	/* Clean up */
	efa_proto_txe_release(txe);
}


/**
 * @brief Test efa_proto_pke_proc_matched_eager_rtm releases pkt_entry on error.
 *
 * On error, efa_proto_pke_proc_matched_eager_rtm (via the copy layer) releases
 * pkt_entry; the caller releases only rxe. Verify no leak and no double free.
 *
 * @param state
 */
void test_efa_proto_pke_proc_matched_eager_rtm_error(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_ope *rxe;
	struct efa_proto_base_hdr *base_hdr;
	char buf[16];
	int err;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	pkt_entry = efa_proto_pke_alloc(efa_proto_ep, efa_proto_ep->efa_rx_pkt_pool, EFA_PROTO_PKE_FROM_EFA_RX_POOL);
	assert_non_null(pkt_entry);
	pkt_entry->payload_size = 1024;

	base_hdr = efa_proto_pke_get_base_hdr(pkt_entry);
	base_hdr->type = EFA_PROTO_EAGER_MSGRTM_PKT;

	rxe = efa_proto_ep_alloc_rxe(efa_proto_ep, NULL, ofi_op_msg,
				     &efa_proto_eager);
	assert_non_null(rxe);
	rxe->state = EFA_PROTO_RXE_MATCHED;
	rxe->internal_flags = 0;
	rxe->iov_count = 1;
	rxe->iov[0].iov_base = buf;
	rxe->iov[0].iov_len = sizeof buf;
	rxe->cq_entry.len = 1024;
	rxe->total_len = 1024;
	efa_proto_pke_set_ope(pkt_entry, rxe);

	g_efa_unit_test_mocks.efa_proto_pke_copy_payload_to_ope = &efa_mock_efa_proto_pke_copy_payload_to_ope_release_and_return_mock;
	will_return_int(efa_mock_efa_proto_pke_copy_payload_to_ope_release_and_return_mock, -FI_EINVAL);

	err = efa_proto_pke_proc_matched_eager_rtm(pkt_entry);
	assert_int_not_equal(err, 0);

	/* The copy layer (mock) released pkt_entry on error; the caller releases
	 * only rxe. Releasing pkt_entry here would be a double free. */
	efa_proto_rxe_release(rxe);
}

/**
 * @brief Helper function to create a medium RTM packet
 */
static struct efa_proto_pke *create_medium_rtm_pkt(struct efa_proto_ep *ep, uint32_t msg_id,
                                                 uint64_t msg_length, uint64_t seg_offset,
                                                 size_t payload_size)
{
	struct efa_proto_pke *pkt;
	struct efa_proto_base_hdr *base_hdr;
	struct efa_proto_medium_rtm_base_hdr *medium_hdr;
	static char payload[1024];

	pkt = efa_proto_pke_alloc(ep, ep->efa_rx_pkt_pool, EFA_PROTO_PKE_FROM_EFA_RX_POOL);
	if (!pkt)
		return NULL;

	pkt->payload = payload;
	pkt->payload_size = payload_size;
	pkt->next = NULL;

	base_hdr = efa_proto_pke_get_base_hdr(pkt);
	base_hdr->type = EFA_PROTO_MEDIUM_MSGRTM_PKT;

	medium_hdr = efa_proto_pke_get_medium_rtm_base_hdr(pkt);
	medium_hdr->hdr.flags = EFA_PROTO_REQ_MSG;
	medium_hdr->hdr.msg_id = msg_id;
	medium_hdr->msg_length = msg_length;
	medium_hdr->seg_offset = seg_offset;

	return pkt;
}

/**
 * @brief Test efa_proto_pke_proc_matched_mulreq_rtm releases the (first/only) pkt
 * on error. The copy layer releases the packet on error; the caller releases
 * rxe only. Verify no leak and no double free.
 *
 * @param state
 */
void test_efa_proto_pke_proc_matched_mulreq_rtm_first_packet_error(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_ope *rxe;
	char buf[16];
	int err;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	pkt_entry = create_medium_rtm_pkt(efa_proto_ep, 1, 1024, 0, 512);
	assert_non_null(pkt_entry);

	rxe = efa_proto_ep_alloc_rxe(efa_proto_ep, NULL, ofi_op_msg,
				     &efa_proto_medium);
	assert_non_null(rxe);
	rxe->state = EFA_PROTO_RXE_MATCHED;
	rxe->internal_flags = 0;
	rxe->iov_count = 1;
	rxe->iov[0].iov_base = buf;
	rxe->iov[0].iov_len = sizeof buf;
	rxe->cq_entry.len = 1024;
	rxe->total_len = 1024;
	efa_proto_ope_recv_progress(rxe)->bytes_received = 0;
	efa_proto_ope_recv_progress(rxe)->bytes_received_via_mulreq = 0;
	efa_proto_pke_set_ope(pkt_entry, rxe);

	g_efa_unit_test_mocks.efa_proto_pke_copy_payload_to_ope = &efa_mock_efa_proto_pke_copy_payload_to_ope_release_and_return_mock;
	will_return_int(efa_mock_efa_proto_pke_copy_payload_to_ope_release_and_return_mock, -FI_EINVAL);

	err = efa_proto_pke_proc_matched_mulreq_rtm(
		pkt_entry, efa_proto_ope_recv_progress(rxe));
	assert_int_not_equal(err, 0);

	/* The copy layer (mock) released the (first/only) pkt on error; the
	 * caller releases only rxe. Releasing pkt_entry here would be a double
	 * free. */
	efa_proto_rxe_release(rxe);
}

/**
 * @brief Test efa_proto_pke_proc_matched_mulreq_rtm correctly handles selective
 * packet failures using CMocka will_return. First packet succeeds, second fails.
 *
 * @param state
 */
void test_efa_proto_pke_proc_matched_mulreq_rtm_second_packet_error(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_pke *pkt_entry, *second_pkt;
	struct efa_proto_ope *rxe;
	char buf[1024];
	int err;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	pkt_entry = create_medium_rtm_pkt(efa_proto_ep, 1, 1024, 0, 512);
	assert_non_null(pkt_entry);

	second_pkt = create_medium_rtm_pkt(efa_proto_ep, 1, 1024, 512, 512);
	assert_non_null(second_pkt);
	pkt_entry->next = second_pkt;

	rxe = efa_proto_ep_alloc_rxe(efa_proto_ep, NULL, ofi_op_msg,
				     &efa_proto_medium);
	assert_non_null(rxe);
	rxe->state = EFA_PROTO_RXE_MATCHED;
	rxe->internal_flags = 0;
	rxe->iov_count = 1;
	rxe->iov[0].iov_base = buf;
	rxe->iov[0].iov_len = sizeof buf;
	rxe->cq_entry.len = 2048;
	rxe->total_len = 2048;
	efa_proto_ope_recv_progress(rxe)->bytes_received = 0;
	efa_proto_ope_recv_progress(rxe)->bytes_received_via_mulreq = 0;
	efa_proto_pke_set_ope(pkt_entry, rxe);

	g_efa_unit_test_mocks.efa_proto_pke_copy_payload_to_ope = &efa_mock_efa_proto_pke_copy_payload_to_ope_release_and_return_mock;

	will_return_int(efa_mock_efa_proto_pke_copy_payload_to_ope_release_and_return_mock, 0);          /* first pkt: success, NOT freed by mock */
	will_return_int(efa_mock_efa_proto_pke_copy_payload_to_ope_release_and_return_mock, -FI_EINVAL); /* second pkt: error, freed by mock */

	err = efa_proto_pke_proc_matched_mulreq_rtm(
		pkt_entry, efa_proto_ope_recv_progress(rxe));
	assert_int_not_equal(err, 0);

	/* First pkt: mock simulated success without releasing, so the test still
	 * owns it. Second pkt: released by the copy layer (mock) on error. */
	efa_proto_pke_release_rx(pkt_entry);   /* first pkt only */
	efa_proto_rxe_release(rxe);
}

/**
 * @brief Helper function to create a RUNTREAD MSGRTM packet from the rx pool
 */
static struct efa_proto_pke *create_runtread_msgrtm_pkt(struct efa_proto_ep *ep, uint32_t msg_id,
						      uint64_t msg_length, uint64_t runt_length, size_t payload_size)
{
	struct efa_proto_pke *pkt;
	struct efa_proto_base_hdr *base_hdr;
	struct efa_proto_runtread_rtm_base_hdr *runtread_hdr;
	static char payload[1024];

	pkt = efa_proto_pke_alloc(ep, ep->efa_rx_pkt_pool, EFA_PROTO_PKE_FROM_EFA_RX_POOL);
	if (!pkt)
		return NULL;

	pkt->payload = payload;
	pkt->payload_size = payload_size;
	pkt->next = NULL;

	base_hdr = efa_proto_pke_get_base_hdr(pkt);
	base_hdr->type = EFA_PROTO_RUNTREAD_MSGRTM_PKT;

	runtread_hdr = efa_proto_pke_get_runtread_rtm_base_hdr(pkt);
	runtread_hdr->hdr.flags = EFA_PROTO_REQ_MSG;
	runtread_hdr->hdr.msg_id = msg_id;
	runtread_hdr->msg_length = msg_length;
	runtread_hdr->send_id = 0;
	runtread_hdr->read_iov_count = 0;
	runtread_hdr->seg_offset = 0;
	runtread_hdr->runt_length = runt_length;

	return pkt;
}

/**
 * @brief The function must release the WHOLE chain via efa_proto_pke_release_rx_list().
 * Verify: the rxe, built in a slot that held a read length, starts with no read
 * posted, the call returns the truncation error, and BOTH packets are returned
 * to the rx pool.
 * @param state
 */
void test_efa_proto_pke_proc_matched_mulreq_rtm_runtread_trunc_chain(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_pke *pkt_entry, *pkt_entry2;
	struct efa_proto_ope *rxe, *dirty;
	struct efa_proto_peer peer = {};
	char buf[16];
	size_t to_post_before;
	int err;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	pkt_entry  = create_runtread_msgrtm_pkt(efa_proto_ep, 1, 1024, 256, 512);
	assert_non_null(pkt_entry);
	pkt_entry2 = create_runtread_msgrtm_pkt(efa_proto_ep, 1, 1024, 256, 512);
	assert_non_null(pkt_entry2);
	pkt_entry->next = pkt_entry2;

	/* Leave a read length in a free slot, as a runt read rxe does */
	dirty = ofi_buf_alloc(efa_proto_ep->base_ep.rxe_pool);
	assert_non_null(dirty);
	((struct efa_proto_rxe_read_msg *) dirty)
		->reader.read.bytes_read_total_len = 768;
	ofi_buf_free(dirty);

	rxe = efa_proto_ep_alloc_rxe(efa_proto_ep, NULL, ofi_op_msg,
				     &efa_proto_runtread);
	assert_ptr_equal(rxe, dirty);
	/* the runt read init_rxe() marks the rxe as having no read posted */
	assert_int_equal(efa_proto_rxe_reader(rxe)->read.bytes_read_total_len,
			 0);
	rxe->state = EFA_PROTO_RXE_MATCHED;
	rxe->internal_flags = 0;
	/* Undersized receive: iov total (16) < total_len (1024) -> ofi_truncate_iov
	 * returns -FI_ETRUNC inside efa_proto_ope_prepare_to_post_read(). */
	rxe->iov_count = 1;
	rxe->iov[0].iov_base = buf;
	rxe->iov[0].iov_len = sizeof buf;
	rxe->desc[0] = NULL;
	rxe->cq_entry.len = sizeof buf;
	rxe->total_len = 1024;
	efa_proto_ope_recv_progress(rxe)->bytes_received = 0;
	efa_proto_ope_recv_progress(rxe)->bytes_received_via_mulreq = 0;
	dlist_init(&peer.rxe_list);
	pkt_entry->peer = &peer;
	pkt_entry2->peer = &peer;
	efa_proto_pke_set_ope(pkt_entry, rxe);
	to_post_before = efa_proto_ep->efa_rx_pkts_to_post;
	err = efa_proto_runtread.handle_unexp_pke_match(pkt_entry);
	assert_int_equal(err, -FI_ETRUNC);
	assert_int_equal(efa_proto_ep->efa_rx_pkts_to_post, to_post_before + 2);
	efa_proto_rxe_release(rxe);
}

/**
 * @brief Test that flush_queued_blocking_copy_to_hmem releases all pkt entries
 * when a copy-size mismatch is detected, avoiding a memory leak.
 * @param state
 */
void test_efa_proto_pke_flush_queued_blocking_copy_to_hmem_copy_size_mismatch(void **state){
	struct efa_resource *resource = *state;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_pke *pkt_entry[2];
	struct efa_proto_ope *rxe;
	struct efa_proto_mr mock_mr = {0};
	char buf[1024];
	size_t pkts_to_post_before;
	int ret;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	mock_mr.efa_mr.iface = FI_HMEM_CUDA;
	mock_mr.device = 0;
	mock_mr.flags = 0;

	rxe = efa_proto_ep_alloc_rxe(efa_proto_ep, NULL, ofi_op_msg,
				     &efa_proto_longcts);
	assert_non_null(rxe);
	rxe->iov_count = 1;
	rxe->iov[0].iov_base = buf;
	rxe->iov[0].iov_len = sizeof(buf);
	rxe->cq_entry.len = sizeof(buf);
	rxe->desc[0] = &mock_mr;
	rxe->total_len = sizeof(buf);

	for (int i = 0; i < 2; i++) {
		pkt_entry[i] = efa_proto_pke_alloc(efa_proto_ep, efa_proto_ep->efa_rx_pkt_pool, EFA_PROTO_PKE_FROM_EFA_RX_POOL);
		assert_non_null(pkt_entry[i]);
		pkt_entry[i]->payload = pkt_entry[i]->wiredata;
		pkt_entry[i]->payload_size = 64;
		efa_proto_pke_set_ope(pkt_entry[i], rxe);

		/* Replicate efa_proto_pke_queued_copy_payload_to_hmem() */
		efa_proto_ep->queued_copy_vec[i].pkt_entry = pkt_entry[i];
		efa_proto_ep->queued_copy_vec[i].data = pkt_entry[i]->payload;
		efa_proto_ep->queued_copy_vec[i].data_size = pkt_entry[i]->payload_size;
		efa_proto_ep->queued_copy_vec[i].data_offset = 0;
		efa_proto_ep->queued_copy_num++;
		efa_proto_ope_recv_progress(rxe)->bytes_queued_blocking_copy +=
			pkt_entry[i]->payload_size;
		efa_proto_pke_mark_held(pkt_entry[i]);
	}

	/* Mock ofi_copy_to_hmem_iov to return 0 to trigger the copy-size mismatch error path */
	g_efa_unit_test_mocks.ofi_copy_to_hmem_iov = &efa_mock_ofi_copy_to_hmem_iov_return_mock;
	will_return_always(efa_mock_ofi_copy_to_hmem_iov_return_mock, 0);

	/*
	 * efa_proto_pke_release_rx() increments efa_rx_pkts_to_post for entries allocated from EFA_RX_POOL.
	 * Snapshot before the call to verify: The 2 queued pkt entries were released back to the pool (i.e. no leak).
	 */
	pkts_to_post_before = efa_proto_ep->efa_rx_pkts_to_post;

	ret = efa_proto_ep_flush_queued_blocking_copy_to_hmem(efa_proto_ep);
	assert_int_equal(ret, -FI_EIO);
	assert_int_equal(efa_proto_ep->queued_copy_num, 0);
	assert_int_equal(efa_proto_ep->efa_rx_pkts_to_post - pkts_to_post_before, 2);
	assert_int_equal(
		efa_proto_ope_recv_progress(rxe)->bytes_queued_blocking_copy,
		0);

	efa_proto_rxe_release(rxe);
}

/**
 * @brief Releasing an rxe must purge its still-queued blocking copies.
 *
 * The blocking-copy batch spans transfers, so an rxe torn down early
 * leaves stale entries a later flush would dereference.
 *
 * We queue two segments for rxe A and one for rxe B, release A, and verify:
 *   - A's two entries are gone (queued_copy_num drops 3 -> 1),
 *   - the surviving entry belongs to B,
 *   - A's two packets are returned to the RX pool (no leak),
 *   - A's bytes_queued_blocking_copy is zeroed.
 */
void test_efa_proto_rxe_release_purges_queued_blocking_copy(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_pke *pkt_a[2], *pkt_b;
	struct efa_proto_ope *rxe_a, *rxe_b;
	struct efa_proto_ope *txe[2];
	struct efa_proto_mr mock_mr = {0};
	char buf_a[1024], buf_b[1024];
	size_t pkts_to_post_before;
	int i, n;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	mock_mr.efa_mr.iface = FI_HMEM_CUDA;
	mock_mr.device = 0;
	mock_mr.flags = 0;

	rxe_a = efa_proto_ep_alloc_rxe(efa_proto_ep, NULL, ofi_op_msg,
				       &efa_proto_longcts);
	assert_non_null(rxe_a);
	rxe_a->iov_count = 1;
	rxe_a->iov[0].iov_base = buf_a;
	rxe_a->iov[0].iov_len = sizeof(buf_a);
	rxe_a->cq_entry.len = sizeof(buf_a);
	rxe_a->desc[0] = &mock_mr;
	rxe_a->total_len = sizeof(buf_a);

	rxe_b = efa_proto_ep_alloc_rxe(efa_proto_ep, NULL, ofi_op_msg,
				       &efa_proto_longcts);
	assert_non_null(rxe_b);
	rxe_b->iov_count = 1;
	rxe_b->iov[0].iov_base = buf_b;
	rxe_b->iov[0].iov_len = sizeof(buf_b);
	rxe_b->cq_entry.len = sizeof(buf_b);
	rxe_b->desc[0] = &mock_mr;
	rxe_b->total_len = sizeof(buf_b);

	/* Queue two blocking copies for rxe_a, then one for rxe_b, replicating
	 * efa_proto_pke_queued_copy_payload_to_hmem() without triggering a flush. */
	for (i = 0; i < 2; i++) {
		pkt_a[i] = efa_proto_pke_alloc(efa_proto_ep, efa_proto_ep->efa_rx_pkt_pool, EFA_PROTO_PKE_FROM_EFA_RX_POOL);
		assert_non_null(pkt_a[i]);
		pkt_a[i]->payload = pkt_a[i]->wiredata;
		pkt_a[i]->payload_size = 64;
		efa_proto_pke_set_ope(pkt_a[i], rxe_a);
		efa_proto_ep->queued_copy_vec[efa_proto_ep->queued_copy_num].pkt_entry = pkt_a[i];
		efa_proto_ep->queued_copy_vec[efa_proto_ep->queued_copy_num].data = pkt_a[i]->payload;
		efa_proto_ep->queued_copy_vec[efa_proto_ep->queued_copy_num].data_size = pkt_a[i]->payload_size;
		efa_proto_ep->queued_copy_vec[efa_proto_ep->queued_copy_num].data_offset = 0;
		efa_proto_ep->queued_copy_num++;
		efa_proto_ope_recv_progress(rxe_a)
			->bytes_queued_blocking_copy += pkt_a[i]->payload_size;
		efa_proto_pke_mark_held(pkt_a[i]);
	}

	pkt_b = efa_proto_pke_alloc(efa_proto_ep, efa_proto_ep->efa_rx_pkt_pool, EFA_PROTO_PKE_FROM_EFA_RX_POOL);
	assert_non_null(pkt_b);
	pkt_b->payload = pkt_b->wiredata;
	pkt_b->payload_size = 64;
	efa_proto_pke_set_ope(pkt_b, rxe_b);
	efa_proto_ep->queued_copy_vec[efa_proto_ep->queued_copy_num].pkt_entry = pkt_b;
	efa_proto_ep->queued_copy_vec[efa_proto_ep->queued_copy_num].data = pkt_b->payload;
	efa_proto_ep->queued_copy_vec[efa_proto_ep->queued_copy_num].data_size = pkt_b->payload_size;
	efa_proto_ep->queued_copy_vec[efa_proto_ep->queued_copy_num].data_offset = 0;
	efa_proto_ep->queued_copy_num++;
	efa_proto_ope_recv_progress(rxe_b)->bytes_queued_blocking_copy +=
		pkt_b->payload_size;
	efa_proto_pke_mark_held(pkt_b);

	assert_int_equal(efa_proto_ep->queued_copy_num, 3);

	pkts_to_post_before = efa_proto_ep->efa_rx_pkts_to_post;

	/* Release rxe_a: its two queued copies must be purged, rxe_b's kept. */
	efa_proto_rxe_release(rxe_a);

	assert_int_equal(efa_proto_ep->queued_copy_num, 1);
	assert_ptr_equal(efa_proto_ep->queued_copy_vec[0].pkt_entry, pkt_b);
	assert_int_equal(efa_proto_ep->efa_rx_pkts_to_post - pkts_to_post_before, 2);
	assert_int_equal(
		efa_proto_ope_recv_progress(rxe_b)->bytes_queued_blocking_copy,
		64);

	/* No stale reference to rxe_a remains. */
	for (n = 0; n < efa_proto_ep->queued_copy_num; n++)
		assert_ptr_not_equal(efa_proto_ep->queued_copy_vec[n].pkt_entry->ope, rxe_a);

	/* Clean up rxe_b's surviving entry. */
	efa_proto_ope_recv_progress(rxe_b)->bytes_queued_blocking_copy -=
		pkt_b->payload_size;
	efa_proto_pke_release_rx(pkt_b);
	efa_proto_ep->queued_copy_num = 0;
	efa_proto_rxe_release(rxe_b);

	for (i = 0; i < 2; i++) {
		/* only an emulated read txe receives data */
		txe[i] = efa_unit_test_alloc_txe_of_proto(
			resource, ofi_op_read_req,
			&efa_proto_longcts_rtr);
		assert_non_null(txe[i]);
		efa_proto_ope_recv_progress(txe[i])->cuda_copy_method =
			EFA_PROTO_CUDA_COPY_BLOCKING;
		efa_proto_ep->blocking_copy_rxe_num++;
		pkt_b = efa_proto_pke_alloc(efa_proto_ep, efa_proto_ep->efa_rx_pkt_pool, EFA_PROTO_PKE_FROM_EFA_RX_POOL);
		assert_non_null(pkt_b);
		pkt_b->payload_size = 64;
		efa_proto_pke_set_ope(pkt_b, txe[i]);
		efa_proto_ep->queued_copy_vec[i] = (struct efa_proto_ep_queued_copy) {.pkt_entry = pkt_b};
		efa_proto_ope_recv_progress(txe[i])
			->bytes_queued_blocking_copy = pkt_b->payload_size;
		efa_proto_pke_mark_held(pkt_b);
	}
#if ENABLE_DEBUG
	dlist_insert_tail(&txe[0]->pending_recv_entry, &efa_proto_ep->ope_recv_list);
	efa_proto_ep->pending_recv_counter++;
#endif
	efa_proto_ep->queued_copy_num = 2;
	pkts_to_post_before = efa_proto_ep->efa_rx_pkts_to_post;
	assert_false(efa_proto_txe_handle_error(txe[0], FI_EIO, EFA_IO_COMP_STATUS_LOCAL_ERROR_UNRESP_REMOTE));
	assert_int_equal(efa_proto_ep->queued_copy_num, 1);
	assert_ptr_equal(efa_proto_ep->queued_copy_vec[0].pkt_entry->ope, txe[1]);
	assert_int_equal(efa_proto_ep->efa_rx_pkts_to_post - pkts_to_post_before,
			 1);
	assert_int_equal(
		efa_proto_ope_recv_progress(txe[0])->bytes_queued_blocking_copy,
		0);
	assert_int_equal(efa_proto_ope_recv_progress(txe[0])->cuda_copy_method,
			 EFA_PROTO_CUDA_COPY_UNSPEC);
	assert_int_equal(efa_proto_ep->blocking_copy_rxe_num, 1);
	efa_proto_txe_release_error_if_drained(txe[0]);
#if ENABLE_DEBUG
	assert_true(dlist_empty(&efa_proto_ep->ope_recv_list));
	assert_int_equal(efa_proto_ep->pending_recv_counter, 0);
#endif
}

/**
 * @brief Verify efa_proto_prov_errno_is_peer_abort() classifies the
 *        in-scope and out-of-scope provider errnos correctly.
 */
void test_efa_proto_prov_errno_is_peer_abort(void **state)
{
	int prov_errno;

	(void) state;

	/* Device completion statuses: the two peer-abort codes live here. */
	for (prov_errno = EFA_IO_COMP_STATUS_START;
	     prov_errno < EFA_IO_COMP_STATUS_MAX; prov_errno++) {
		bool expected =
			prov_errno == EFA_IO_COMP_STATUS_REMOTE_ERROR_BAD_ADDRESS ||
			prov_errno == EFA_IO_COMP_STATUS_REMOTE_ERROR_ABORT ||
			prov_errno == EFA_IO_COMP_STATUS_REMOTE_ERROR_BAD_DEST_QPN;
		assert_int_equal(efa_proto_prov_errno_is_peer_abort(prov_errno),
				 expected);
	}

	/* Proprietary provider errnos: none are peer-abort. */
	for (prov_errno = EFA_PROV_ERRNO_START;
	     prov_errno < EFA_PROV_ERRNO_MAX; prov_errno++)
		assert_false(efa_proto_prov_errno_is_peer_abort(prov_errno));
}

/**
 * @brief Verify efa_proto_pkt_is_rxe_remote_read() classifies packet
 *        types correctly.
 */
void test_efa_proto_pkt_is_rxe_remote_read(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *ep;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_base_hdr *base_hdr;
	struct efa_proto_rma_context_pkt *ctx_pkt;
	struct efa_proto_ope rxe_ope = { .type = EFA_PROTO_RXE };
	struct efa_proto_ope txe_ope = { .type = EFA_PROTO_TXE };

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	pkt_entry = efa_proto_pke_alloc(ep, ep->efa_tx_pkt_pool,
				      EFA_PROTO_PKE_FROM_EFA_TX_POOL);
	assert_non_null(pkt_entry);
	pkt_entry->ope = &rxe_ope;

	base_hdr = (struct efa_proto_base_hdr *) pkt_entry->wiredata;

	/* Receiver-initiated RDMA READ context packet — in scope */
	ctx_pkt = (struct efa_proto_rma_context_pkt *) pkt_entry->wiredata;
	ctx_pkt->type = EFA_PROTO_RMA_CONTEXT_PKT;
	ctx_pkt->context_type = EFA_PROTO_RDMA_READ_CONTEXT;
	assert_true(efa_proto_pkt_is_rxe_remote_read(pkt_entry));

	/* Same RDMA READ context, but owned by a txe (one-sided
	 * fi_read) — out of scope: the ope->type guard must reject it. */
	pkt_entry->ope = &txe_ope;
	assert_false(efa_proto_pkt_is_rxe_remote_read(pkt_entry));
	pkt_entry->ope = &rxe_ope;

	/* Sender-initiated RDMA WRITE context packet — out of scope */
	ctx_pkt->context_type = EFA_PROTO_RDMA_WRITE_CONTEXT;
	assert_false(efa_proto_pkt_is_rxe_remote_read(pkt_entry));

	/* Receiver-side control SENDs that ride on an rxe — out of
	 * scope for this helper (they are not routed through the
	 * peer-abort handler today; if that changes, extend or split
	 * this helper). */
	memset(pkt_entry->wiredata, 0,
	       sizeof(struct efa_proto_rma_context_pkt) + 64);
	base_hdr->type = EFA_PROTO_CTS_PKT;
	assert_false(efa_proto_pkt_is_rxe_remote_read(pkt_entry));

	base_hdr->type = EFA_PROTO_EOR_PKT;
	assert_false(efa_proto_pkt_is_rxe_remote_read(pkt_entry));

	base_hdr->type = EFA_PROTO_RECEIPT_PKT;
	assert_false(efa_proto_pkt_is_rxe_remote_read(pkt_entry));

	/* Sender-side / non-rxe-protocol packets — out of scope */
	base_hdr->type = EFA_PROTO_HANDSHAKE_PKT;
	assert_false(efa_proto_pkt_is_rxe_remote_read(pkt_entry));

	base_hdr->type = EFA_PROTO_CTSDATA_PKT;
	assert_false(efa_proto_pkt_is_rxe_remote_read(pkt_entry));

	base_hdr->type = EFA_PROTO_READRSP_PKT;
	assert_false(efa_proto_pkt_is_rxe_remote_read(pkt_entry));

	base_hdr->type = EFA_PROTO_READ_NACK_PKT;
	assert_false(efa_proto_pkt_is_rxe_remote_read(pkt_entry));

	base_hdr->type = EFA_PROTO_EAGER_MSGRTM_PKT;
	assert_false(efa_proto_pkt_is_rxe_remote_read(pkt_entry));

	base_hdr->type = EFA_PROTO_LONGCTS_TAGRTM_PKT;
	assert_false(efa_proto_pkt_is_rxe_remote_read(pkt_entry));

	base_hdr->type = EFA_PROTO_LONGREAD_MSGRTM_PKT;
	assert_false(efa_proto_pkt_is_rxe_remote_read(pkt_entry));

	efa_proto_pke_release_tx(pkt_entry);
}

/**
 * @brief Verify efa_proto_pke_init_peer_error_for_ope() sets the optional
 *        op_id hint only for the RX->TX direction.
 *
 * The wire always carries msg_id. op_id is an optional hint, set to
 * EFA_PROTO_OPE_ID_INVALID when the emitter knows no id.
 *   - rxe (LONGREAD direction, receiver -> sender): op_id = rxe->remote_ope_id,
 *     set once the RTM carried it (the TX side needs it to resolve its
 *     txe).
 *   - txe (sender -> receiver): the sender never learns the receiver's
 *     rxe index, so the emit is always msg_id-only (no hint).
 */
void test_efa_proto_pke_init_peer_error_for_ope_ope_index(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *ep;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_peer_error_hdr *hdr;
	struct efa_proto_rxe_read_msg rxe = {0};
	struct efa_proto_txe_longcts_msg txe = {0};

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	/* rxe (LONGREAD direction): op_id = remote_ope_id, always valid. */
	rxe.msg.recv.rxe.base.type = EFA_PROTO_RXE;
	rxe.msg.recv.rxe.base.op = ofi_op_msg;
	rxe.msg.recv.rxe.base.proto = &efa_proto_longread;
	rxe.msg.recv.rxe.base.ep = ep;
	rxe.msg.recv.rxe.base.remote_ope_id = 0x1234;
	rxe.msg.recv.rxe.base.msg_id = 0x42;
	rxe.peer_error_prov_errno = EFA_IO_COMP_STATUS_REMOTE_ERROR_BAD_ADDRESS;
	pkt_entry = efa_proto_pke_alloc(ep, ep->efa_tx_pkt_pool,
				      EFA_PROTO_PKE_FROM_EFA_TX_POOL);
	assert_non_null(pkt_entry);
	assert_int_equal(efa_proto_pke_init_peer_error_for_ope(
				 pkt_entry, &rxe.msg.recv.rxe.base), 0);
	hdr = efa_proto_pke_get_peer_error_hdr(pkt_entry);
	assert_int_equal(hdr->type, EFA_PROTO_PEER_ERROR_PKT);
	assert_int_not_equal(hdr->op_id, EFA_PROTO_OPE_ID_INVALID);
	assert_int_equal(hdr->op_id, rxe.msg.recv.rxe.base.remote_ope_id);
	assert_int_equal(hdr->msg_id, rxe.msg.recv.rxe.base.msg_id);
	assert_int_equal(hdr->emitter_ope_type, EFA_PROTO_RXE);
	assert_int_equal(hdr->prov_errno,
			 EFA_IO_COMP_STATUS_REMOTE_ERROR_BAD_ADDRESS);
	efa_proto_pke_release_tx(pkt_entry);

	/* txe (LONGCTS direction): the sender never learns the receiver's
	 * rxe index, so the emit is msg_id-only (no op_id hint). */
	txe.msg.base.type = EFA_PROTO_TXE;
	txe.msg.base.op = ofi_op_msg;
	txe.msg.base.proto = &efa_proto_longcts;
	txe.msg.base.ep = ep;
	txe.msg.base.req_pkt_type = EFA_PROTO_LONGCTS_MSGRTM_PKT;
	txe.msg.base.msg_id = 0x43;
	txe.msg.peer_error_prov_errno =
		EFA_IO_COMP_STATUS_LOCAL_ERROR_INVALID_LKEY;
	pkt_entry = efa_proto_pke_alloc(ep, ep->efa_tx_pkt_pool,
				      EFA_PROTO_PKE_FROM_EFA_TX_POOL);
	assert_non_null(pkt_entry);
	assert_int_equal(efa_proto_pke_init_peer_error_for_ope(
				 pkt_entry, &txe.msg.base), 0);
	hdr = efa_proto_pke_get_peer_error_hdr(pkt_entry);
	assert_int_equal(hdr->op_id, EFA_PROTO_OPE_ID_INVALID);
	assert_int_equal(hdr->msg_id, txe.msg.base.msg_id);
	assert_int_equal(hdr->emitter_ope_type, EFA_PROTO_TXE);
	assert_int_equal(hdr->prov_errno,
			 EFA_IO_COMP_STATUS_LOCAL_ERROR_INVALID_LKEY);
	efa_proto_pke_release_tx(pkt_entry);
}

/**
 * @brief Verify an rxe that never learned the sender's id emits msg_id only.
 *
 * op_id is a hint the receiver only has once a REQ packet carried it. An
 * unlearned id must be advertised as unusable rather than shipped as a
 * number the sender would resolve against an unrelated txe.
 */
void test_efa_proto_pke_init_peer_error_for_ope_unlearned_op_id(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *ep;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_peer_error_hdr *hdr;
	struct efa_proto_rxe_read_msg rxe = {0};

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	rxe.msg.recv.rxe.base.type = EFA_PROTO_RXE;
	rxe.msg.recv.rxe.base.op = ofi_op_msg;
	rxe.msg.recv.rxe.base.proto = &efa_proto_longread;
	rxe.msg.recv.rxe.base.ep = ep;
	rxe.msg.recv.rxe.base.remote_ope_id = EFA_PROTO_OPE_ID_INVALID;
	rxe.msg.recv.rxe.base.msg_id = 0x42;
	rxe.peer_error_prov_errno = EFA_IO_COMP_STATUS_REMOTE_ERROR_BAD_ADDRESS;

	pkt_entry = efa_proto_pke_alloc(ep, ep->efa_tx_pkt_pool,
				      EFA_PROTO_PKE_FROM_EFA_TX_POOL);
	assert_non_null(pkt_entry);
	assert_int_equal(efa_proto_pke_init_peer_error_for_ope(
				 pkt_entry, &rxe.msg.recv.rxe.base), 0);
	hdr = efa_proto_pke_get_peer_error_hdr(pkt_entry);
	assert_int_equal(hdr->op_id, EFA_PROTO_OPE_ID_INVALID);
	assert_int_equal(hdr->msg_id, rxe.msg.recv.rxe.base.msg_id);
	assert_int_equal(hdr->emitter_ope_type, EFA_PROTO_RXE);
	efa_proto_pke_release_tx(pkt_entry);
}

/**
 * @brief Build a CTS packet entry naming @p send_id, as if just received.
 */
static struct efa_proto_pke *
efa_unit_test_alloc_cts_pke(struct efa_proto_ep *ep, uint32_t send_id,
			    uint64_t recv_length)
{
	struct efa_proto_pke *pke;
	struct efa_proto_cts_hdr *cts_hdr;

	pke = efa_proto_pke_alloc(ep, ep->efa_rx_pkt_pool,
				EFA_PROTO_PKE_FROM_EFA_RX_POOL);
	assert_non_null(pke);
	ep->efa_rx_pkts_posted = efa_base_ep_get_rx_pool_size(&ep->base_ep);

	cts_hdr = (struct efa_proto_cts_hdr *) pke->wiredata;
	cts_hdr->type = EFA_PROTO_CTS_PKT;
	cts_hdr->version = EFA_PROTO_VERSION;
	cts_hdr->flags = 0;
	cts_hdr->send_id = send_id;
	cts_hdr->recv_id = 0;
	cts_hdr->recv_length = recv_length;

	return pke;
}

/**
 * @brief Verify a CTS grants its window to the ope its id names.
 *
 * A CTS names a txe in the longcts msg and write directions and an rxe in the
 * emulated longcts read direction, and the two pools have independent index
 * spaces, so both have to resolve from the id alone.
 */
void test_efa_proto_pke_handle_cts_recv_grants_window(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *ep;
	struct efa_proto_ope *txe, *rxe;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	txe = efa_unit_test_alloc_txe(resource, ofi_op_msg);
	assert_non_null(txe);
	efa_proto_longcts_handle_cts_recv(
		efa_unit_test_alloc_cts_pke(ep, txe->local_ope_id, 4096));
	assert_int_equal(efa_unit_test_longcts_sender(txe)->window, 4096);
	assert_int_equal(txe->state, EFA_PROTO_OPE_SEND);

	/* the emulated longcts read direction, where a CTS names an rxe */
	rxe = efa_unit_test_alloc_rxe(resource, ofi_op_read_rsp);
	assert_non_null(rxe);
	efa_proto_longcts_handle_cts_recv(
		efa_unit_test_alloc_cts_pke(ep, rxe->local_ope_id, 2048));
	assert_int_equal(efa_proto_rxe_read_rsp_send_progress(rxe)->window,
			 2048);
	assert_int_equal(rxe->state, EFA_PROTO_OPE_SEND);

	efa_proto_txe_release(txe);
	efa_proto_rxe_release(rxe);
}

/**
 * @brief Verify a CTS naming a released txe is dropped, not misapplied.
 *
 * A CTS is never retransmitted, so it can arrive after its sender gave up on
 * the transfer and the pool handed the txe's slot to an unrelated one. The
 * new occupant must be left exactly as it was.
 */
void test_efa_proto_pke_handle_cts_recv_drops_stale_id(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *ep;
	struct efa_proto_ope *txe, *reused;
	uint32_t stale_id;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	txe = efa_unit_test_alloc_txe(resource, ofi_op_msg);
	assert_non_null(txe);
	stale_id = txe->local_ope_id;
	efa_proto_txe_release(txe);

	/* nothing holds the slot, so the CTS has nowhere to land */
	efa_proto_longcts_handle_cts_recv(
		efa_unit_test_alloc_cts_pke(ep, stale_id, 4096));
	assert_true(dlist_empty(&ep->ope_longcts_send_list));

	/* the slot's next occupant must not inherit the grant */
	reused = efa_unit_test_alloc_txe(resource, ofi_op_msg);
	assert_non_null(reused);
	assert_int_equal(efa_proto_txe_id_index(reused->local_ope_id),
			 efa_proto_txe_id_index(stale_id));
	assert_int_not_equal(reused->local_ope_id, stale_id);

	efa_proto_longcts_handle_cts_recv(
		efa_unit_test_alloc_cts_pke(ep, stale_id, 4096));
	assert_int_equal(efa_unit_test_longcts_sender(reused)->window, 0);
	assert_int_equal(reused->state, EFA_PROTO_TXE_REQ);
	assert_true(dlist_empty(&ep->ope_longcts_send_list));

	/* the same CTS with the current id is applied */
	efa_proto_longcts_handle_cts_recv(
		efa_unit_test_alloc_cts_pke(ep, reused->local_ope_id, 4096));
	assert_int_equal(efa_unit_test_longcts_sender(reused)->window, 4096);
	assert_int_equal(reused->state, EFA_PROTO_OPE_SEND);

	efa_proto_txe_release(reused);
}

static void efa_unit_test_recv_late_longcts_pkt(struct efa_proto_ep *ep,
					      uint32_t tx_id, bool ctsdata)
{
	struct efa_proto_pke *pke;
	struct efa_proto_ctsdata_hdr *hdr;

	if (!ctsdata) {
		efa_proto_longcts_handle_cts_recv(
			efa_unit_test_alloc_cts_pke(ep, tx_id, 4096));
		return;
	}

	pke = efa_proto_pke_alloc(ep, ep->efa_rx_pkt_pool,
				EFA_PROTO_PKE_FROM_EFA_RX_POOL);
	assert_non_null(pke);
	hdr = efa_proto_pke_get_ctsdata_hdr(pke);
	*hdr = (struct efa_proto_ctsdata_hdr) {
		.type = EFA_PROTO_CTSDATA_PKT,
		.version = EFA_PROTO_VERSION,
		.recv_id = tx_id,
	};
	efa_proto_longcts_handle_ctsdata_recv(pke);
}

void test_efa_proto_pke_handle_late_longcts_drains_txe(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_iface proto = { .release_txe_on_error = true };
	struct efa_proto_ep *ep;
	struct efa_proto_ope *txe, *rxe;
	uint32_t tx_id, rx_id;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	for (int i = 0; i < 2; i++) {
		bool ctsdata = i == 1;

		txe = efa_unit_test_alloc_txe(resource,
					      ctsdata ? ofi_op_read_req : ofi_op_msg);
		assert_non_null(txe);
		tx_id = txe->local_ope_id;
		txe->proto = &proto;
		txe->state = EFA_PROTO_OPE_ERR;
		txe->efa_outstanding_tx_ops = 1;

		efa_unit_test_recv_late_longcts_pkt(ep, tx_id, ctsdata);
		assert_ptr_equal(efa_proto_ep_live_txe_from_id(ep, tx_id), txe);

		txe->efa_outstanding_tx_ops = 0;
		txe->internal_flags |= EFA_PROTO_OPE_PEER_ABORT_PENDING;
		efa_unit_test_recv_late_longcts_pkt(ep, tx_id, ctsdata);
		assert_ptr_equal(efa_proto_ep_live_txe_from_id(ep, tx_id), txe);

		txe->internal_flags &= ~EFA_PROTO_OPE_PEER_ABORT_PENDING;
		efa_unit_test_recv_late_longcts_pkt(ep, tx_id, ctsdata);
		assert_null(efa_proto_ep_live_txe_from_id(ep, tx_id));

		rxe = efa_unit_test_alloc_rxe(resource,
					      ctsdata ? ofi_op_msg : ofi_op_read_rsp);
		assert_non_null(rxe);
		rx_id = rxe->local_ope_id;
		rxe->proto = &proto;
		rxe->state = EFA_PROTO_OPE_ERR;

		efa_unit_test_recv_late_longcts_pkt(ep, rx_id, ctsdata);
		assert_ptr_equal(efa_proto_ep_live_ope_from_id(ep, rx_id), rxe);
		efa_proto_rxe_release(rxe);
	}
}

/**
 * @brief Verify efa_proto_pke_init_peer_error_for_ope() emits msg_id ONLY
 *        (no op_id hint) for a medium txe.
 *
 * A medium txe exchanges no CTS, so the sender never learns the receiver's
 * rxe index. The emit carries msg_id (op_id = txe->msg_id is irrelevant;
 * OP_ID_VALID is clear) and the receiver decides the outcome from its own
 * state. Crucially this holds regardless of bytes_acked: the sender no
 * longer classifies whether the receiver is owed a completion (a device TX
 * error can fire after data landed), so both a partial and a zero-byte
 * abort produce the identical msg_id-only wire.
 */
void test_efa_proto_pke_init_peer_error_for_ope_medium_msg_id(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *ep;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_peer_error_hdr *hdr;
	struct efa_proto_txe_medium_msg txe = {0};
	uint64_t bytes_acked_cases[] = {128, 0};
	int i;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	txe.msg.base.type = EFA_PROTO_TXE;
	txe.msg.base.proto = &efa_proto_medium;
	txe.msg.base.ep = ep;
	txe.msg.base.req_pkt_type = EFA_PROTO_MEDIUM_MSGRTM_PKT;
	txe.msg.base.msg_id = 0x99;
	txe.msg.peer_error_prov_errno =
		EFA_IO_COMP_STATUS_LOCAL_ERROR_INVALID_LKEY;

	for (i = 0; i < 2; i++) {
		txe.bytes_acked = bytes_acked_cases[i];
		pkt_entry = efa_proto_pke_alloc(ep, ep->efa_tx_pkt_pool,
					      EFA_PROTO_PKE_FROM_EFA_TX_POOL);
		assert_non_null(pkt_entry);
		assert_int_equal(
			efa_proto_pke_init_peer_error_for_ope(pkt_entry,
							    &txe.msg.base),
			0);
		hdr = efa_proto_pke_get_peer_error_hdr(pkt_entry);
		assert_int_equal(hdr->op_id, EFA_PROTO_OPE_ID_INVALID);
		assert_int_equal(hdr->msg_id, txe.msg.base.msg_id);
		assert_int_equal(hdr->emitter_ope_type, EFA_PROTO_TXE);
		assert_int_equal(hdr->prov_errno,
				 EFA_IO_COMP_STATUS_LOCAL_ERROR_INVALID_LKEY);
		efa_proto_pke_release_tx(pkt_entry);
	}
}

/**
 * @brief Verify efa_proto_pke_init_peer_error_for_ope() emits msg_id ONLY
 *        for a runtread txe -- with or without a READ remainder, and
 *        regardless of bytes_acked.
 *
 * Runtread exchanges no CTS, so there is no remote_ope_id; its runt
 * RTM(s) carry user data backed by the user MR and can be
 * flushed/cancelled before the
 * receiver matches. The emit is always msg_id-only (OP_ID_VALID clear); the
 * receiver decides whether a completion is owed from its own rxe/reorder
 * state, so the sender does not branch on bytes_runt or bytes_acked.
 */
void test_efa_proto_pke_init_peer_error_for_ope_runtread(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *ep;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_peer_error_hdr *hdr;
	struct efa_proto_txe_runtread_msg txe = {0};
	int i;
	struct { size_t total_len; size_t bytes_runt; uint64_t bytes_acked; } cases[] = {
		{ 4096, 4096, 128 },     /* runt-only, partial acked */
		{ 4096, 4096, 0 },       /* runt-only, nothing acked */
		{ 1048576, 4096, 128 },  /* with READ remainder, partial acked */
		{ 1048576, 4096, 0 },    /* with READ remainder, nothing acked */
	};

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	txe.msg.base.type = EFA_PROTO_TXE;
	txe.msg.base.proto = &efa_proto_runtread;
	txe.msg.base.ep = ep;
	txe.msg.base.req_pkt_type = EFA_PROTO_RUNTREAD_MSGRTM_PKT;
	txe.msg.base.msg_id = 0x99;
	txe.msg.peer_error_prov_errno =
		EFA_IO_COMP_STATUS_LOCAL_ERROR_INVALID_LKEY;

	for (i = 0; i < 4; i++) {
		txe.msg.base.total_len = cases[i].total_len;
		txe.runt.bytes_runt = cases[i].bytes_runt;
		txe.runt.bytes_acked = cases[i].bytes_acked;
		pkt_entry = efa_proto_pke_alloc(ep, ep->efa_tx_pkt_pool,
					      EFA_PROTO_PKE_FROM_EFA_TX_POOL);
		assert_non_null(pkt_entry);
		assert_int_equal(
			efa_proto_pke_init_peer_error_for_ope(pkt_entry,
							    &txe.msg.base),
			0);
		hdr = efa_proto_pke_get_peer_error_hdr(pkt_entry);
		assert_int_equal(hdr->op_id, EFA_PROTO_OPE_ID_INVALID);
		assert_int_equal(hdr->msg_id, txe.msg.base.msg_id);
		assert_int_equal(hdr->emitter_ope_type, EFA_PROTO_TXE);
		efa_proto_pke_release_tx(pkt_entry);
	}
}

/**
 * @brief Verify efa_proto_pke_init_peer_error_for_ope() emits msg_id ONLY
 *        for an EAGER two-sided RTM txe.
 *
 * EAGER exchanges no CTS, so the emit is msg_id-only (OP_ID_VALID clear).
 * The receiver decides from its own state whether the recv is owed a
 * completion.
 */
void test_efa_proto_pke_init_peer_error_for_ope_eager_skip(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *ep;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_peer_error_hdr *hdr;
	struct efa_proto_txe_msg txe = {0};

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	txe.base.type = EFA_PROTO_TXE;
	txe.base.op = ofi_op_msg;
	txe.base.proto = &efa_proto_eager;
	txe.base.ep = ep;
	txe.base.req_pkt_type = EFA_PROTO_EAGER_MSGRTM_PKT;
	txe.base.msg_id = 0x99;
	txe.peer_error_prov_errno = EFA_IO_COMP_STATUS_LOCAL_ERROR_INVALID_LKEY;

	pkt_entry = efa_proto_pke_alloc(ep, ep->efa_tx_pkt_pool,
				      EFA_PROTO_PKE_FROM_EFA_TX_POOL);
	assert_non_null(pkt_entry);
	assert_int_equal(efa_proto_pke_init_peer_error_for_ope(pkt_entry,
							       &txe.base), 0);
	hdr = efa_proto_pke_get_peer_error_hdr(pkt_entry);
	assert_int_equal(hdr->type, EFA_PROTO_PEER_ERROR_PKT);
	assert_int_equal(hdr->op_id, EFA_PROTO_OPE_ID_INVALID);
	assert_int_equal(hdr->msg_id, txe.base.msg_id);
	assert_int_equal(hdr->emitter_ope_type, EFA_PROTO_TXE);
	assert_int_equal(hdr->prov_errno,
			 EFA_IO_COMP_STATUS_LOCAL_ERROR_INVALID_LKEY);
	efa_proto_pke_release_tx(pkt_entry);
}


/**
 * @brief Verify efa_proto_pke_copy_payload_to_ope routes Neuron (Trainium)
 * receive buffers through the RDMA local-read path rather than a CPU/HMEM copy.
 *
 * On trn2 a CPU (nrt) copy of the host bounce buffer into HBM is not ordered
 * against a later EFA access (different PCIe paths); moving the data with an
 * RDMA local read keeps it on the EFA/sidelink path. This test locks in the
 * dispatch: for a FI_HMEM_NEURON receive MR, copy_payload_to_ope must call
 * efa_proto_rxe_post_local_read_or_queue (which invokes efa_proto_pke_read and, on
 * success, holds the rx pkt and creates an internal read txe), not the blocking
 * hmem copy. efa_proto_pke_read is mocked so no real device read is issued.
 */
static void test_efa_proto_pke_copy_payload_neuron_uses_rdma_read_impl(
	struct efa_resource *resource, int pke_read_return)
{
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_pke *pkt_entry;
	struct efa_proto_ope *rxe;
	struct efa_proto_txe_device_read *device_read;
	struct efa_proto_peer *peer;
	struct efa_proto_mr neuron_mr = {0};
	struct efa_proto_base_hdr *base_hdr;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	fi_addr_t peer_addr;
	char buf[16];
	size_t held_before, to_post_before;
	ssize_t ret;
	struct iovec iov = {
		.iov_base = buf,
		.iov_len = sizeof buf
	};

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep,
				  base_ep.util_ep.ep_fid);

	/* Insert a peer so the recv-completion path has a valid
	 * the rxe's peer fi_addr to report the completion against. */
	assert_int_equal(fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 1;
	raw_addr.qkey = 0x1234;
	assert_int_equal(fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL), 1);
	peer = efa_proto_ep_get_peer_explicit(efa_proto_ep, peer_addr);
	assert_non_null(peer);

	/*
	 * Drive the real copy_payload_to_ope and local-read path; only
	 * efa_proto_pke_read is mocked (it is in a different translation unit than
	 * efa_proto_rxe_post_local_read_or_queue, so it can be wrapped).
	 */
	g_efa_unit_test_mocks.efa_proto_pke_read = &efa_mock_efa_proto_pke_read_return_mock;

	/* Fake an rdma-read-capable device so the local-read path is taken. */
	efa_proto_ep_domain(efa_proto_ep)->device->max_rdma_size = efa_env.efa_read_segment_size;

	pkt_entry = efa_proto_pke_alloc(efa_proto_ep, efa_proto_ep->efa_rx_pkt_pool,
				      EFA_PROTO_PKE_FROM_EFA_RX_POOL);
	assert_non_null(pkt_entry);
	pkt_entry->payload = pkt_entry->wiredata;
	pkt_entry->payload_size = sizeof buf;

	/*
	 * copy_payload_to_ope reads the base header type via
	 * efa_proto_pke_get_segment_offset, which asserts the type carries data.
	 * Stamp an eager MSGRTM header: a data-bearing type with no seg_offset
	 * field, so the offset resolves to 0.
	 */
	base_hdr = efa_proto_pke_get_base_hdr(pkt_entry);
	base_hdr->type = EFA_PROTO_EAGER_MSGRTM_PKT;

	rxe = efa_proto_ep_alloc_rxe(efa_proto_ep, peer, ofi_op_tagged,
				     &efa_proto_longcts);
	assert_non_null(rxe);

	/* Receive buffer described by a Neuron (Trainium HBM) memory region. */
	neuron_mr.efa_mr.iface = FI_HMEM_NEURON;
	rxe->desc[0] = &neuron_mr.efa_mr;
	rxe->iov_count = 1;
	rxe->iov[0] = iov;
	rxe->cq_entry.len = sizeof buf;
	rxe->total_len = sizeof buf;
	efa_proto_pke_set_ope(pkt_entry, rxe);

	/* No internal read txe should exist before the copy is dispatched. */
	assert_int_equal(efa_unit_test_get_ope_list_length(efa_proto_ep, EFA_PROTO_TXE), 0);

	held_before = efa_proto_ep->efa_rx_pkts_held;
	to_post_before = efa_proto_ep->efa_rx_pkts_to_post;

	will_return(efa_mock_efa_proto_pke_read_return_mock, pke_read_return);

	ret = efa_proto_pke_copy_payload_to_ope(pkt_entry, rxe);
	assert_int_equal(ret, pke_read_return);

	if (pke_read_return == FI_SUCCESS) {
		struct efa_proto_pke *context_pkt;
		struct efa_proto_ope *txe;

		/*
		 * RDMA local read was posted: the rx pkt is held pending read
		 * completion and an internal read txe was created. This proves
		 * the neuron branch used the RDMA path, not a CPU copy (a CPU
		 * copy would neither hold the pkt nor create a txe).
		 */
		assert_int_equal(efa_proto_ep->efa_rx_pkts_held, held_before + 1);
		assert_true(pkt_entry->flags & EFA_PROTO_PKE_HELD_BY_PROGRESS);

		assert_int_equal(efa_unit_test_get_ope_list_length(efa_proto_ep, EFA_PROTO_TXE), 1);
		txe = efa_unit_test_get_first_ope(efa_proto_ep, EFA_PROTO_TXE);
		assert_non_null(txe);
		assert_true(txe->internal_flags & EFA_PROTO_OPE_INTERNAL);
		device_read = efa_proto_device_read_txe(txe);
		assert_ptr_equal(device_read->local_read_pkt_entry, pkt_entry);

		/* Drive the read completion to release the held pkt and txe. */
		pkt_entry->payload_size = sizeof buf;
		context_pkt = ofi_bufpool_get_ibuf(efa_proto_ep->efa_tx_pkt_pool, 0);
		context_pkt->flags |= EFA_PROTO_PKE_LOCAL_READ;
		efa_proto_pke_handle_rma_completion(context_pkt);

		assert_int_equal(efa_proto_ep->efa_rx_pkts_held, held_before);
		assert_int_equal(efa_proto_ep->efa_rx_pkts_to_post, to_post_before + 1);
		assert_int_equal(efa_unit_test_get_ope_list_length(efa_proto_ep, EFA_PROTO_TXE), 0);
	} else {
		/*
		 * On a failed post, the local-read path owns and releases the rx
		 * pkt and tears down the internal txe. The caller must not
		 * release the pkt again.
		 */
		assert_int_equal(efa_proto_ep->efa_rx_pkts_held, held_before);
		assert_int_equal(efa_proto_ep->efa_rx_pkts_to_post, to_post_before + 1);
		assert_int_equal(efa_unit_test_get_ope_list_length(efa_proto_ep, EFA_PROTO_TXE), 0);
	}
}

/**
 * @brief Neuron receive buffers dispatch to RDMA local read (success path).
 */
void test_efa_proto_pke_copy_payload_neuron_uses_rdma_read(void **state)
{
	struct efa_resource *resource = *state;

	test_efa_proto_pke_copy_payload_neuron_uses_rdma_read_impl(resource, FI_SUCCESS);
}

/**
 * @brief Neuron receive buffers dispatch to RDMA local read; a failed post is
 * reported to the caller and the rx pkt is released by the local-read path.
 */
void test_efa_proto_pke_copy_payload_neuron_rdma_read_error(void **state)
{
	struct efa_resource *resource = *state;

	test_efa_proto_pke_copy_payload_neuron_uses_rdma_read_impl(resource, -FI_ENOMR);
}

/* Check the EQ error for a packet of a protocol that does not take it */
static void efa_unit_test_assert_unexpected_pke_eq_error(
	struct efa_resource *resource)
{
	struct fi_eq_err_entry eq_err_entry;

	assert_int_equal(fi_eq_readerr(resource->eq, &eq_err_entry, 0),
			 sizeof(eq_err_entry));
	assert_int_equal(eq_err_entry.err, FI_EIO);
	assert_int_equal(eq_err_entry.prov_errno, FI_EFA_ERR_INVALID_PKT_TYPE);
}

/* Receive a packet of pkt_type whose id names the ope ope_id */
static void efa_unit_test_recv_pke_naming_ope(struct efa_proto_ep *ep,
					      int pkt_type, uint32_t ope_id)
{
	struct efa_proto_pke *pke;
	void *hdr;

	pke = efa_proto_pke_alloc(ep, ep->efa_rx_pkt_pool,
				  EFA_PROTO_PKE_FROM_EFA_RX_POOL);
	assert_non_null(pke);
	hdr = pke->wiredata;
	memset(hdr, 0, sizeof(struct efa_proto_cts_hdr));
	efa_proto_pke_get_base_hdr(pke)->type = pkt_type;
	efa_proto_pke_get_base_hdr(pke)->version = EFA_PROTO_VERSION;
	pke->pkt_size = sizeof(struct efa_proto_cts_hdr);

	switch (pkt_type) {
	case EFA_PROTO_CTS_PKT:
		((struct efa_proto_cts_hdr *) hdr)->send_id = ope_id;
		((struct efa_proto_cts_hdr *) hdr)->recv_length = 4096;
		efa_proto_longcts_handle_cts_recv(pke);
		return;
	case EFA_PROTO_CTSDATA_PKT:
		((struct efa_proto_ctsdata_hdr *) hdr)->recv_id = ope_id;
		efa_proto_longcts_handle_ctsdata_recv(pke);
		return;
	case EFA_PROTO_EOR_PKT:
		((struct efa_proto_eor_hdr *) hdr)->send_id = ope_id;
		efa_proto_handle_eor_recv(pke);
		return;
	case EFA_PROTO_READ_NACK_PKT:
		((struct efa_proto_read_nack_hdr *) hdr)->send_id = ope_id;
		efa_proto_pke_handle_read_nack_recv(pke);
		return;
	case EFA_PROTO_READRSP_PKT:
		((struct efa_proto_readrsp_hdr *) hdr)->recv_id = ope_id;
		efa_proto_pke_handle_readrsp_recv(pke);
		return;
	default:
		assert_int_equal(pkt_type, EFA_PROTO_ATOMRSP_PKT);
		((struct efa_proto_atomrsp_hdr *) hdr)->recv_id = ope_id;
		efa_proto_pke_handle_atomrsp_recv(pke);
	}
}

/**
 * @brief Verify a packet that names a live ope of a protocol that does not
 * take it writes an EQ error and is released.
 *
 * Covers each packet type that names an ope, sent to an ope whose protocol
 * has no handler for the ope's type, and the packet types each protocol
 * handler does not take.
 */
void test_efa_proto_pke_ope_pkt_of_other_proto_eq_error(void **state)
{
	struct efa_resource *resource = *state;
	struct {
		int pkt_type;
		uint32_t op;
		bool rxe;
		struct efa_proto_iface *proto;
	} cases[] = {
		{ EFA_PROTO_CTS_PKT, ofi_op_msg, false,
		  &efa_proto_eager },
		{ EFA_PROTO_EOR_PKT, ofi_op_msg, false,
		  &efa_proto_eager },
		{ EFA_PROTO_READ_NACK_PKT, ofi_op_msg, false,
		  &efa_proto_medium },
		{ EFA_PROTO_READRSP_PKT, ofi_op_msg, false,
		  &efa_proto_eager },
		{ EFA_PROTO_ATOMRSP_PKT, ofi_op_msg, false,
		  &efa_proto_eager },
		{ EFA_PROTO_CTSDATA_PKT, ofi_op_msg, true,
		  &efa_proto_eager },
		{ EFA_PROTO_EOR_PKT, ofi_op_msg, false,
		  &efa_proto_longcts },
		{ EFA_PROTO_CTS_PKT, ofi_op_msg, true,
		  &efa_proto_longcts },
		{ EFA_PROTO_EOR_PKT, ofi_op_write, false,
		  &efa_proto_longcts_write },
		{ EFA_PROTO_CTS_PKT, ofi_op_write, true,
		  &efa_proto_longcts_write },
		{ EFA_PROTO_EOR_PKT, ofi_op_read_req, false,
		  &efa_proto_longcts_rtr },
		{ EFA_PROTO_CTSDATA_PKT, ofi_op_read_rsp, true,
		  &efa_proto_longcts_rtr },
		{ EFA_PROTO_CTSDATA_PKT, ofi_op_read_req, false,
		  &efa_proto_short_rtr },
		{ EFA_PROTO_CTS_PKT, ofi_op_msg, false,
		  &efa_proto_longread },
		{ EFA_PROTO_CTS_PKT, ofi_op_write, false,
		  &efa_proto_longread_write },
		{ EFA_PROTO_CTS_PKT, ofi_op_msg, false,
		  &efa_proto_runtread },
		{ EFA_PROTO_CTS_PKT, ofi_op_atomic, false,
		  &efa_proto_atomic },
	};
	struct efa_proto_peer *peer;
	struct efa_proto_ope *ope;
	struct efa_proto_ep *ep;
	size_t before, i;
	int ope_state;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	/* inserts the peer */
	ope = efa_unit_test_alloc_rxe(resource, ofi_op_msg);
	assert_non_null(ope);
	peer = ope->peer;
	efa_proto_rxe_release(ope);

	for (i = 0; i < ARRAY_SIZE(cases); i++) {
		if (cases[i].rxe)
			ope = efa_proto_ep_alloc_rxe(ep, peer, cases[i].op,
						     cases[i].proto);
		else
			ope = efa_unit_test_alloc_txe_of_proto(
				resource, cases[i].op, cases[i].proto);
		assert_non_null(ope);
		ope_state = ope->state;
		before = ep->efa_rx_pkts_to_post;

		efa_unit_test_recv_pke_naming_ope(ep, cases[i].pkt_type,
						  ope->local_ope_id);

		assert_int_equal(ep->efa_rx_pkts_to_post, before + 1);
		efa_unit_test_assert_unexpected_pke_eq_error(resource);
		assert_int_equal(ope->state, ope_state);
		assert_true(dlist_empty(&ep->ope_longcts_send_list));
		if (cases[i].rxe)
			efa_proto_rxe_release(ope);
		else
			efa_proto_txe_release(ope);
	}
}

/**
 * @brief Verify a runt read RTM whose msg_id names the rxe of a medium message
 * writes an EQ error and leaves the rxe alone, whether the rxe is matched or
 * still holds unexpected packets.
 */
void test_efa_proto_pke_mulreq_rtm_of_other_proto_eq_error(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_pke *pke, *unexp_pke;
	struct efa_proto_peer *peer;
	struct efa_proto_ope *rxe;
	struct efa_proto_ep *ep;
	size_t before;
	int i;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	ep = container_of(resource->ep, struct efa_proto_ep,
			  base_ep.util_ep.ep_fid);

	/* inserts the peer */
	rxe = efa_unit_test_alloc_rxe(resource, ofi_op_msg);
	assert_non_null(rxe);
	peer = rxe->peer;
	efa_proto_rxe_release(rxe);

	for (i = 0; i < 2; i++) {
		bool matched = i == 0;

		/* the rxe the first medium RTM of msg_id 1 allocated */
		rxe = efa_proto_ep_alloc_rxe(ep, peer, ofi_op_msg,
					     &efa_proto_medium);
		assert_non_null(rxe);
		rxe->msg_id = 1;
		rxe->total_len = 1024;
		unexp_pke = NULL;
		if (matched) {
			rxe->state = EFA_PROTO_RXE_MATCHED;
		} else {
			unexp_pke = create_medium_rtm_pkt(ep, 1, 1024, 0, 512);
			assert_non_null(unexp_pke);
			rxe->state = EFA_PROTO_RXE_UNEXP;
			efa_proto_rxe_msg(rxe)->unexp_pkt = unexp_pke;
		}
		efa_proto_rxe_map_insert(&peer->rxe_map, rxe->msg_id, rxe);

		pke = create_runtread_msgrtm_pkt(ep, 1, 1024, 512, 512);
		assert_non_null(pke);
		pke->peer = peer;
		before = ep->efa_rx_pkts_to_post;
		efa_proto_pke_handle_mulreq_rtm_recv(
			pke, &efa_proto_runtread);

		assert_int_equal(ep->efa_rx_pkts_to_post, before + 1);
		efa_unit_test_assert_unexpected_pke_eq_error(resource);
		assert_ptr_equal(efa_proto_rxe_map_lookup(&peer->rxe_map, 1),
				 rxe);
		assert_ptr_equal(rxe->proto, &efa_proto_medium);
		assert_int_equal(rxe->state, matched ? EFA_PROTO_RXE_MATCHED :
						       EFA_PROTO_RXE_UNEXP);
		assert_int_equal(
			efa_proto_ope_recv_progress(rxe)->bytes_received, 0);
		if (unexp_pke) {
			assert_ptr_equal(efa_proto_rxe_msg(rxe)->unexp_pkt,
					 unexp_pke);
			assert_null(unexp_pke->next);
			efa_proto_rxe_msg(rxe)->unexp_pkt = NULL;
			efa_proto_pke_release_rx(unexp_pke);
		}
		efa_proto_rxe_release(rxe);
	}
}
