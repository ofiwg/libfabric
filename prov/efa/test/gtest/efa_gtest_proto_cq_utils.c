/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "efa.h"
#include "efa_av.h"
#include "efa_base_ep.h"
#include "efa_cq.h"
#include "proto/efa_proto_av.h"
#include "proto/efa_proto_cq.h"
#include "proto/efa_proto_ep.h"
#include "proto/efa_proto_peer.h"
#include "proto/efa_proto_pke.h"
#include "proto/efa_proto_pke_nonreq.h"
#include "proto/efa_proto_protocol.h"
#include "efa_gtest_proto_cq_utils.h"

static struct efa_proto_ep *efa_test_proto_cq_ep(struct fid_ep *ep)
{
	return container_of(ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);
}

static struct efa_av *efa_test_proto_cq_av(struct fid_av *av)
{
	return container_of(av, struct efa_av, util_av.av_fid);
}

int efa_test_proto_cq_race_setup(struct fid_ep *ep, struct fid_av *av,
			       struct fid_cq *cq, int with_connid,
			       struct efa_test_proto_cq_race_ctx *ctx)
{
	struct efa_proto_ep *efa_proto_ep = efa_test_proto_cq_ep(ep);
	struct efa_proto_handshake_hdr *handshake_hdr;
	struct efa_proto_handshake_opt_connid_hdr *connid_hdr;
	struct efa_proto_handshake_opt_device_version_hdr *device_version_hdr;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	struct efa_proto_pke *pke;
	int nex = (EFA_PROTO_NUM_EXTRA_FEATURE_OR_REQUEST - 1) / 64 + 1;
	size_t offset;
	int ret;

	memset(ctx, 0, sizeof(*ctx));
	ctx->ep = ep;
	ctx->av = av;
	ctx->cq = cq;
	ctx->racing_addr = FI_ADDR_NOTAVAIL;

	ret = fi_getname(&ep->fid, &raw_addr, &raw_addr_len);
	if (ret)
		return ret;

	memcpy(ctx->src_gid.raw, raw_addr.raw, sizeof(ctx->src_gid.raw));
	ctx->qpn = raw_addr.qpn + 1;
	ctx->qkey = raw_addr.qkey;
	ctx->ahn = efa_proto_ep->self_ah->ahn;

	pke = efa_proto_pke_alloc(efa_proto_ep, efa_proto_ep->efa_rx_pkt_pool,
				EFA_PROTO_PKE_FROM_EFA_RX_POOL);
	if (!pke)
		return -FI_ENOMEM;

	handshake_hdr = (struct efa_proto_handshake_hdr *) pke->wiredata;
	memset(handshake_hdr, 0, sizeof(*handshake_hdr));
	handshake_hdr->type = EFA_PROTO_HANDSHAKE_PKT;
	handshake_hdr->version = EFA_PROTO_PROTOCOL_VERSION;
	/* The handshake handler reads the device version unconditionally */
	handshake_hdr->flags = EFA_PROTO_HANDSHAKE_DEVICE_VERSION_HDR;
	if (with_connid)
		handshake_hdr->flags |= EFA_PROTO_PKT_CONNID_HDR;
	handshake_hdr->nextra_p3 = nex + 3;
	handshake_hdr->extra_info[0] = EFA_TEST_PROTO_CQ_EXTRA_INFO_SENTINEL;
	ctx->nextra_p3 = handshake_hdr->nextra_p3;

	offset = sizeof(*handshake_hdr) + nex * sizeof(uint64_t);
	if (with_connid) {
		connid_hdr = (struct efa_proto_handshake_opt_connid_hdr *)
				     (pke->wiredata + offset);
		connid_hdr->connid = ctx->qkey;
		offset += sizeof(*connid_hdr);
	}
	device_version_hdr = (struct efa_proto_handshake_opt_device_version_hdr *)
				     (pke->wiredata + offset);
	device_version_hdr->device_version = EFA_TEST_PROTO_CQ_DEVICE_VERSION;
	offset += sizeof(*device_version_hdr);

	pke->pkt_size = offset;
	ctx->pke = pke;
	ctx->pkt_size = offset;
	ctx->wr_id = (uint64_t) pke | (uint64_t) pke->gen;

	/*
	 * RX packet entries are normally allocated and posted by the progress
	 * engine, which grows the pool on its first run and sets
	 * efa_rx_pkts_posted to the pool size. Mimic that for the entry
	 * fabricated above, so the recv completion's accounting stays balanced.
	 */
	efa_proto_ep->efa_rx_pkts_posted =
		efa_base_ep_get_rx_pool_size(&efa_proto_ep->base_ep);

	return 0;
}

fi_addr_t efa_test_proto_cq_race_insert(struct efa_test_proto_cq_race_ctx *ctx)
{
	struct efa_proto_ep *efa_proto_ep = efa_test_proto_cq_ep(ctx->ep);
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	struct efa_proto_peer *peer;
	fi_addr_t fi_addr = FI_ADDR_NOTAVAIL;

	if (fi_getname(&ctx->ep->fid, &raw_addr, &raw_addr_len))
		return FI_ADDR_NOTAVAIL;
	raw_addr.qpn = ctx->qpn;
	raw_addr.qkey = ctx->qkey;

	if (fi_av_insert(ctx->av, &raw_addr, 1, &fi_addr, 0, NULL) != 1)
		return FI_ADDR_NOTAVAIL;

	/*
	 * Suppress the handshake the recv path would post to a peer it has not
	 * handshaken with, which would leave an outstanding TX op behind.
	 */
	peer = efa_proto_ep_get_peer_explicit(efa_proto_ep, fi_addr);
	if (!peer)
		return FI_ADDR_NOTAVAIL;
	peer->flags |= EFA_PROTO_PEER_HANDSHAKE_SENT;

	ctx->racing_addr = fi_addr;
	return fi_addr;
}

int efa_test_proto_cq_race_poll(struct efa_test_proto_cq_race_ctx *ctx)
{
	struct efa_proto_cq *efa_proto_cq =
		container_of(ctx->cq, struct efa_proto_cq, efa_cq.util_cq.cq_fid);
	int ret;

	ofi_genlock_lock(&efa_proto_cq->efa_cq.util_cq.ep_list_lock);
	ret = efa_proto_cq_poll_ibv_cq(1, &efa_proto_cq->efa_cq.ibv_cq);
	ofi_genlock_unlock(&efa_proto_cq->efa_cq.util_cq.ep_list_lock);

	return ret;
}

int efa_test_proto_cq_reports_sgid(struct efa_ibv_cq *ibv_cq)
{
#if HAVE_EFADV_CQ_EX
	return ibv_cq->ibv_cq_ex_type == EFADV_CQ;
#else
	return 0;
#endif
}

void efa_test_proto_cq_peer_state(struct fid_ep *ep, fi_addr_t addr,
				struct efa_test_proto_cq_peer_state *out)
{
	struct efa_proto_ep *efa_proto_ep = efa_test_proto_cq_ep(ep);
	struct efa_proto_peer *peer;

	memset(out, 0, sizeof(*out));
	out->explicit_fi_addr = FI_ADDR_NOTAVAIL;
	out->implicit_fi_addr = FI_ADDR_NOTAVAIL;

	peer = efa_proto_ep_peer_map_lookup(efa_proto_ep->fi_addr_to_peer_map, addr);
	if (!peer)
		return;

	out->peer_exists = 1;
	out->handshake_received =
		!!(peer->flags & EFA_PROTO_PEER_HANDSHAKE_RECEIVED);
	out->nextra_p3 = peer->nextra_p3;
	out->extra_info0 = peer->extra_info[0];
	out->device_version = peer->device_version;
	out->explicit_fi_addr = efa_proto_peer_av_index(peer);
	out->implicit_fi_addr = efa_proto_peer_implicit_fi_addr(peer);
}

size_t efa_test_proto_cq_implicit_av_count(struct fid_av *av)
{
	struct efa_proto_av *proto_av =
		(struct efa_proto_av *) efa_test_proto_cq_av(av);

	/* implicit_av_size is the configured capacity, not the entry count */
	return HASH_CNT(hh, proto_av->util_av_implicit.hash);
}

struct efa_proto_pke *efa_test_proto_cq_alloc_rx_pke(struct fid_ep *ep_fid,
						 uint64_t *wr_id)
{
	struct efa_proto_ep *ep = efa_test_proto_cq_ep(ep_fid);
	struct efa_proto_pke *pke;

	pke = efa_proto_pke_alloc(ep, ep->efa_rx_pkt_pool,
				EFA_PROTO_PKE_FROM_EFA_RX_POOL);
	if (pke)
		*wr_id = (uint64_t) pke | (uint64_t) pke->gen;
	return pke;
}

void efa_test_proto_cq_bump_pke_gen(struct efa_proto_pke *pke)
{
	pke->gen = (pke->gen + 1) & EFA_PROTO_GEN_MASK;
}

struct efa_proto_pke *efa_test_proto_cq_lookup_wr_id(uint64_t wr_id)
{
	return efa_proto_cq_get_pke_from_wr_id_solicited(wr_id);
}

void efa_test_proto_cq_release_rx_pke(struct efa_proto_pke *pke)
{
	efa_proto_pke_release_rx(pke);
}
