/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "efa_gtest_common_helpers.h"
#include "efa_gtest_proto_srx_utils.h"
#include "efa.h"
#include "efa_env.h"
#include "proto/efa_proto_ep.h"
#include "proto/efa_proto_msg.h"
#include "proto/efa_proto_pke_rtm.h"
#include "proto/efa_proto_srx.h"
#include "proto/protocols/efa_proto_proto_eager.h"

static int efa_test_srx_callback_invocations;

static ssize_t efa_test_srx_callback(struct efa_proto_pke *pke)
{
	(void) pke;
	efa_test_srx_callback_invocations++;
	return 0;
}

static void efa_test_srx_construct_eager(struct efa_proto_pke *pke)
{
	struct efa_proto_eager_msgrtm_hdr hdr = {0};
	struct efa_proto_req_opt_connid_hdr connid = {0};

	hdr.hdr.version = EFA_PROTO_PROTOCOL_VERSION;
	hdr.hdr.type = EFA_PROTO_EAGER_MSGRTM_PKT;
	hdr.hdr.flags = EFA_PROTO_PKT_CONNID_HDR | EFA_PROTO_REQ_MSG;
	connid.connid = 0x1234;
	memcpy(pke->wiredata, &hdr, sizeof hdr);
	memcpy(pke->wiredata + sizeof hdr, &connid, sizeof connid);
	pke->pkt_size = sizeof hdr + sizeof connid;
}

int efa_test_srx_dispatches_receive_callback(
	struct fid_ep *ep_fid, struct fid_av *av, int unexpected,
	struct efa_test_srx_dispatch_result *out)
{
	struct efa_proto_ep *ep = container_of(
		ep_fid, struct efa_proto_ep, base_ep.util_ep.ep_fid);
	struct util_srx_ctx *srx = efa_proto_ep_get_peer_srx_ctx(ep);
	struct efa_proto_protocol *proto = &efa_proto_protocol_eager;
	efa_proto_pke_callback saved_callback = proto->handle_unexp_pke_match;
	struct efa_proto_ope *rxe;
	struct iovec iov = {0};
	void *desc = NULL;
	fi_addr_t peer_addr;
	int saved_rx_copy_unexp = efa_env.rx_copy_unexp;
	int ret;

	memset(out, 0, sizeof *out);
	if (efa_test_av_insert_self(ep_fid, av, &peer_addr) != 1)
		return -FI_EINVAL;
	struct efa_proto_peer *peer =
		efa_proto_ep_get_peer_explicit(ep, peer_addr);

	if (!peer)
		return -FI_EINVAL;

	if (!unexpected) {
		ret = util_srx_generic_recv(ep->peer_srx_ep, &iov, &desc, 1, 0,
					    NULL, 0);
		if (ret)
			return ret;
	}

	struct efa_proto_pke *pke =
		efa_proto_pke_alloc(ep, ep->efa_rx_pkt_pool,
				  EFA_PROTO_PKE_FROM_EFA_RX_POOL);

	if (!pke)
		return -FI_ENOMEM;
	ep->efa_rx_pkts_posted = efa_base_ep_get_rx_pool_size(&ep->base_ep);
	pke->peer = peer;
	pke->proto = proto;
	efa_test_srx_construct_eager(pke);
	efa_test_srx_callback_invocations = 0;

	ofi_genlock_lock(srx->lock);
	if (unexpected) {
		efa_env.rx_copy_unexp = 0;
		ret = efa_proto_pke_proc_rtm_after_robuf(pke);
		rxe = pke->ope;
		out->was_unexpected = rxe && rxe->state == EFA_PROTO_RXE_UNEXP;
		out->callback_set = pke->handle_pke != NULL;
		pke->handle_pke = efa_test_srx_callback;
	} else {
		proto->handle_unexp_pke_match = efa_test_srx_callback;
		ret = efa_proto_pke_proc_rtm_after_robuf(pke);
		proto->handle_unexp_pke_match = saved_callback;
		rxe = pke->ope;
	}
	ofi_genlock_unlock(srx->lock);
	efa_env.rx_copy_unexp = saved_rx_copy_unexp;
	if (ret)
		return ret;

	if (unexpected) {
		ret = util_srx_generic_recv(ep->peer_srx_ep, &iov, &desc, 1, 0,
					    NULL, 0);
		if (ret)
			return ret;
	}

	out->callback_invocations = efa_test_srx_callback_invocations;
	out->matched = rxe->state == EFA_PROTO_RXE_MATCHED;
	out->unexpected_packet_cleared =
		efa_proto_rxe_msg(rxe)->unexp_pkt == NULL;

	ofi_genlock_lock(srx->lock);
	efa_proto_pke_release_rx(pke);
	efa_proto_rxe_release(rxe);
	ofi_genlock_unlock(srx->lock);
	return 0;
}

int efa_test_srx_directed_match_honors_post_order(
	struct fid_ep *ep_fid, struct fid_av *av, int tagged,
	struct efa_test_srx_directed_match_result *out)
{
	struct efa_proto_ep *ep = container_of(
		ep_fid, struct efa_proto_ep, base_ep.util_ep.ep_fid);
	struct util_srx_ctx *srx = efa_proto_ep_get_peer_srx_ctx(ep);
	struct fid_peer_srx *peer_srx = util_get_peer_srx(ep->peer_srx_ep);
	struct fi_peer_match_attr attr = {0};
	struct fi_peer_rx_entry *peer_rxe;
	struct fi_context2 ctx[2];
	struct iovec iov = {0};
	void *desc = NULL;
	fi_addr_t peer_addr;
	uint64_t tag = 0x1234;
	int i, ret;

	memset(out, 0, sizeof *out);
	if (efa_test_av_insert_self(ep_fid, av, &peer_addr) != 1)
		return -FI_EINVAL;
	out->dir_recv = srx->dir_recv;

	for (i = 0; i < 2; i++) {
		fi_addr_t addr = i ? peer_addr : FI_ADDR_UNSPEC;

		ret = tagged ? util_srx_generic_trecv(ep->peer_srx_ep, &iov,
						      &desc, 1, addr, &ctx[i],
						      tag, 0, 0)
			     : util_srx_generic_recv(ep->peer_srx_ep, &iov,
						     &desc, 1, addr, &ctx[i],
						     0);
		if (ret)
			return ret;
	}

	attr.addr = peer_addr;
	attr.tag = tag;
	ofi_genlock_lock(srx->lock);
	for (i = 0; i < 2; i++) {
		ret = tagged ? peer_srx->owner_ops->get_tag(peer_srx, &attr,
							    &peer_rxe)
			     : peer_srx->owner_ops->get_msg(peer_srx, &attr,
							    &peer_rxe);
		if (ret)
			break;
		out->matched_context[i] = peer_rxe->context;
		if (peer_rxe->context != &ctx[i]) {
			ret = -FI_EOTHER;
			break;
		}
		peer_srx->owner_ops->free_entry(peer_rxe);
	}
	if (!ret) {
		out->queues_empty =
			tagged ? slist_empty(&srx->tag_queue) &&
					 slist_empty(ofi_array_at(
						 &srx->src_trecv_queues,
						 peer_addr))
			       : slist_empty(&srx->msg_queue) &&
					 slist_empty(ofi_array_at(
						 &srx->src_recv_queues,
						 peer_addr));
	}
	ofi_genlock_unlock(srx->lock);
	out->posted_context[0] = &ctx[0];
	out->posted_context[1] = &ctx[1];
	return ret == -FI_EOTHER ? 0 : ret;
}
