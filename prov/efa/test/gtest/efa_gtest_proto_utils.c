/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All
 * rights reserved. */

#include "efa_gtest_common_helpers.h"
#include "efa_gtest_proto_utils.h"
#include "efa.h"
#include "ofi_mem.h"
#include "proto/efa_proto_ep.h"
#include "proto/efa_proto_ope.h"
#include "proto/efa_proto_pke.h"
#include "proto/efa_proto_pke_cmd.h"
#include "proto/efa_proto_domain.h"
#include "proto/efa_proto_pke_nonreq.h"
#include "proto/efa_proto_pke_rtm.h"
#include "proto/efa_proto_pkt_type.h"
#include "proto/efa_proto_iface.h"
#include "proto/protocols/efa_proto_short_rtr.h"
#include "proto/efa_proto_rma_fiops.h"
#include "proto/efa_proto_cq.h"
#include "proto/protocols/efa_proto_eager.h"
#include "proto/protocols/efa_proto_eager_write.h"
#include "proto/protocols/efa_proto_longcts.h"
#include "proto/protocols/efa_proto_longcts_rtr.h"
#include "proto/protocols/efa_proto_longcts_write.h"
#include "proto/protocols/efa_proto_longread.h"
#include "proto/protocols/efa_proto_longread_write.h"
#include "proto/protocols/efa_proto_medium.h"
#include "proto/protocols/efa_proto_runtread.h"
#include "proto/protocols/efa_proto_rma_pending.h"
#include "proto/protocols/efa_proto_device_read.h"
#include "proto/efa_proto_wire.h"
#include <rdma/fi_errno.h>
#include <stdlib.h>
#include <string.h>

struct efa_test_proto_ctx {
	struct efa_proto_ep *ep;
	struct efa_proto_peer *peer;
	fi_addr_t peer_addr;
	void *buf;
	size_t len;
	struct fid_mr *mr;
};

static ssize_t efa_test_proto_after_robuf(struct efa_proto_pke *pke)
{
	(void) pke;
	return -FI_EAGAIN;
}

static ssize_t efa_test_proto_unexpected_match(struct efa_proto_pke *pke)
{
	(void) pke;
	return 0;
}

void efa_test_proto_callbacks_preserve_return_values(
	struct efa_test_proto_rx_callback_result *out)
{
	struct efa_proto_iface proto = {
		.handle_unexp_pke_match = efa_test_proto_unexpected_match,
	};
	struct efa_proto_pke pke = {0};

	pke.handle_pke = efa_test_proto_after_robuf;
	out->after_robuf_ret = pke.handle_pke(&pke);
	pke.handle_pke = proto.handle_unexp_pke_match;
	out->unexpected_match_ret = pke.handle_pke(&pke);
}

static struct efa_proto_ep *efa_test_proto_ep(struct fid_ep *ep)
{
	return container_of(ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);
}

int efa_test_proto_use_p2p_for_host_and_cuda(struct fid_ep *ep, bool cuda_p2p,
					     int p2p_opt)
{
	struct efa_proto_ep *efa_proto_ep = efa_test_proto_ep(ep);
	struct efa_proto_mr cuda_mr = {0};
	void *desc[2] = { NULL, &cuda_mr };
	bool saved_p2p;
	int saved_opt, ret;

	/* efa_proto_ep_use_p2p_for_mr() reads only the iface of the MR */
	cuda_mr.efa_mr.iface = FI_HMEM_CUDA;

	saved_p2p = g_efa_hmem_info[FI_HMEM_CUDA].p2p_supported_by_device;
	saved_opt = efa_proto_ep->hmem_p2p_opt;
	g_efa_hmem_info[FI_HMEM_CUDA].p2p_supported_by_device = cuda_p2p;
	efa_proto_ep->hmem_p2p_opt = p2p_opt;

	ret = efa_proto_ep_use_p2p_for_iovs(efa_proto_ep, desc, 2);

	g_efa_hmem_info[FI_HMEM_CUDA].p2p_supported_by_device = saved_p2p;
	efa_proto_ep->hmem_p2p_opt = saved_opt;
	return ret;
}

static size_t efa_test_proto_ope_list_count(struct efa_proto_ep *ep)
{
	struct dlist_entry *item;
	size_t count = 0;

	dlist_foreach(&ep->base_ep.ope_list, item)
		count++;

	return count;
}

/*
 * Insert a handshaked peer that will not be routed to shm, so a send reaches
 * the EFA protocol path.
 */
static int efa_test_proto_setup_peer(struct fid_ep *ep, struct fid_av *av,
				     struct efa_test_proto_ctx *ctx)
{
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	int ret;

	ctx->ep = efa_test_proto_ep(ep);

	/*
	 * Own GID with a different QPN, not a fabricated GID: these tests run
	 * against the real device, which rejects an AH for a GID that is not on
	 * the fabric, and a different QPN is enough to keep the peer from being
	 * self.
	 */
	ret = fi_getname(&ep->fid, &raw_addr, &raw_addr_len);
	if (ret)
		return ret;
	raw_addr.qpn = 1;
	raw_addr.qkey = 0x1234;
	if (fi_av_insert(av, &raw_addr, 1, &ctx->peer_addr, 0, NULL) != 1)
		return -FI_EINVAL;

	ctx->peer = efa_proto_ep_get_peer_explicit(ctx->ep, ctx->peer_addr);
	if (!ctx->peer)
		return -FI_EINVAL;

	ctx->peer->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;
	container_of(efa_av_addr_to_entry(ctx->peer->ep->base_ep.av, efa_proto_peer_av_index(ctx->peer)),
		     struct efa_proto_av_entry, efa_av_entry)->shm_fi_addr = FI_ADDR_NOTAVAIL;
	return 0;
}

static int efa_test_proto_setup_buf(struct fid_domain *domain,
				    struct efa_test_proto_ctx *ctx, size_t len)
{
	int err;

	ctx->len = len;
	ctx->buf = malloc(len);
	if (!ctx->buf)
		return -FI_ENOMEM;
	memset(ctx->buf, 0, len);

	err = fi_mr_reg(domain, ctx->buf, len, FI_SEND | FI_RECV, 0, 0, 0,
			&ctx->mr, NULL);
	if (err) {
		free(ctx->buf);
		ctx->buf = NULL;
		return err;
	}
	return 0;
}

static void efa_test_proto_teardown_buf(struct efa_test_proto_ctx *ctx)
{
	if (ctx->mr) {
		fi_close(&ctx->mr->fid);
		ctx->mr = NULL;
	}
	free(ctx->buf);
	ctx->buf = NULL;
}

int efa_test_proto_medium_len_in_band(struct fid_ep *ep, size_t len)
{
	struct efa_proto_ep *efa_proto_ep = efa_test_proto_ep(ep);

	return len > efa_proto_ep->mtu_size &&
	       len <= efa_proto_medium.max_size[FI_HMEM_SYSTEM];
}

int efa_test_proto_peer_abort_prov_errno(void)
{
	return FI_EFA_ERR_PEER_ABORTED;
}

int efa_test_proto_medium_msgrtm_pkt_type(void)
{
	return EFA_PROTO_MEDIUM_MSGRTM_PKT;
}

static struct efa_proto_iface * const efa_test_send_protocols[] = {
	&efa_proto_eager,
	&efa_proto_medium,
	&efa_proto_runtread,
	&efa_proto_longread,
	&efa_proto_longcts,
};

struct efa_test_proto_bounds {
	size_t min_size[OFI_HMEM_MAX];
	size_t max_size[OFI_HMEM_MAX];
};

static struct efa_proto_iface *efa_test_proto_find_send(const char *name)
{
	size_t i;

	if (!name)
		return NULL;

	for (i = 0; i < ARRAY_SIZE(efa_test_send_protocols); ++i) {
		if (!strcmp(name, efa_test_send_protocols[i]->name))
			return efa_test_send_protocols[i];
	}

	return NULL;
}

struct efa_test_proto_force_state {
	struct efa_test_proto_bounds bounds[ARRAY_SIZE(efa_test_send_protocols)];
	struct efa_proto_iface *restore_proto;
};

/* Force @forced, as FI_EFA_RDM_FORCE_SEND_PROTO would, saving what it changes. */
static void efa_test_proto_force_begin(const char *forced,
				       struct efa_test_proto_force_state *st)
{
	size_t i;

	st->restore_proto = efa_test_proto_find_send(efa_env.rdm_force_send_proto);
	if (!st->restore_proto)
		st->restore_proto = &efa_proto_eager;

	for (i = 0; i < ARRAY_SIZE(efa_test_send_protocols); ++i) {
		memcpy(st->bounds[i].min_size, efa_test_send_protocols[i]->min_size, sizeof(st->bounds[i].min_size));
		memcpy(st->bounds[i].max_size, efa_test_send_protocols[i]->max_size, sizeof(st->bounds[i].max_size));
	}

	efa_proto_configure_force_send(forced);
}

/* Restore both the protocol ordering and the force configuration. */
static void efa_test_proto_force_end(struct efa_test_proto_force_state *st)
{
	size_t i;

	efa_proto_configure_force_send(st->restore_proto->name);
	efa_proto_configure_force_send(efa_env.rdm_force_send_proto);
	for (i = 0; i < ARRAY_SIZE(efa_test_send_protocols); ++i) {
		memcpy(efa_test_send_protocols[i]->min_size, st->bounds[i].min_size, sizeof(st->bounds[i].min_size));
		memcpy(efa_test_send_protocols[i]->max_size, st->bounds[i].max_size, sizeof(st->bounds[i].max_size));
	}
}

int efa_test_proto_force_select_send(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	const char *forced, struct efa_test_proto_select_result *out)
{
	struct efa_test_proto_force_state st;
	int err;

	efa_test_proto_force_begin(forced, &st);
	err = efa_test_proto_select(ep, av, domain, 0, 0, 1, 0, out);
	efa_test_proto_force_end(&st);
	return err;
}
int efa_test_proto_medium_plan(struct fid_ep *ep, struct fid_av *av,
			       enum fi_hmem_iface iface, int align128,
			       size_t total_len, int leave_one_tx_pkt,
			       struct efa_test_proto_plan_result *out)
{
	struct efa_proto_ep *efa_proto_ep = efa_test_proto_ep(ep);
	struct efa_proto_mr mock_mr;
	struct efa_proto_ope mock_txe;
	struct efa_proto_peer mock_peer = {};
	size_t saved_outstanding, pkt_entry_cnt = 0;
	size_t data_sizes[EFA_TEST_PROTO_MAX_PKES] = {0};
	bool saved_align128;
	size_t i;

	memset(out, 0, sizeof(*out));
	memset(&mock_mr, 0, sizeof(mock_mr));
	mock_mr.efa_mr.iface = iface;

	memset(&mock_txe, 0, sizeof(mock_txe));
	mock_txe.ep = efa_proto_ep;
	mock_txe.peer = &mock_peer;
	mock_txe.total_len = total_len;
	mock_txe.iov_count = 1;
	mock_txe.iov[0].iov_base = NULL;
	mock_txe.iov[0].iov_len = total_len;
	mock_txe.desc[0] = &mock_mr;

	saved_align128 = efa_proto_ep->sendrecv_in_order_aligned_128_bytes;
	saved_outstanding = efa_proto_ep->efa_outstanding_tx_ops;
	efa_proto_ep->sendrecv_in_order_aligned_128_bytes = !!align128;
	if (leave_one_tx_pkt)
		efa_proto_ep->efa_outstanding_tx_ops =
			efa_proto_ep->efa_max_outstanding_tx_ops - 1;

	out->ret = efa_proto_medium_plan_tx_pkes(efa_proto_ep, &mock_txe,
						    EFA_PROTO_MEDIUM_MSGRTM_PKT,
						    &pkt_entry_cnt, data_sizes);

	efa_proto_ep->sendrecv_in_order_aligned_128_bytes = saved_align128;
	efa_proto_ep->efa_outstanding_tx_ops = saved_outstanding;

	if (out->ret)
		return 0;

	if (pkt_entry_cnt > EFA_TEST_PROTO_MAX_PKES)
		return -FI_ETOOSMALL;

	out->pkt_entry_cnt = pkt_entry_cnt;
	for (i = 0; i < pkt_entry_cnt; ++i)
		out->data_sizes[i] = data_sizes[i];

	return 0;
}

/*
 * Select, fill and construct on a caller-owned txe, then snapshot the packets.
 * Packets are released here so the caller can construct again on the same txe.
 */
static int efa_test_proto_medium_build(struct efa_test_proto_ctx *ctx,
				       struct efa_proto_ope *txe,
				       int assign_msg_id,
				       struct efa_test_proto_construct_result *out)
{
	struct efa_proto_ep *ep = ctx->ep;
	struct efa_proto_iface *proto = NULL;
	struct fi_msg msg = {0};
	struct iovec iov;
	void *desc;
	size_t i;
	int err;
	uint64_t pke_send_flags;

	memset(out, 0, sizeof(*out));

	iov.iov_base = ctx->buf;
	iov.iov_len = ctx->len;
	desc = fi_mr_desc(ctx->mr);
	msg.msg_iov = &iov;
	msg.desc = &desc;
	msg.iov_count = 1;
	msg.addr = ctx->peer_addr;

	if (assign_msg_id) {
		err = efa_proto_select_send_protocol(
			ep, ctx->peer, &msg, ofi_op_msg, 0, txe, &proto);
		if (err)
			return err;

		out->selected_medium = (proto == &efa_proto_medium);
		if (!out->selected_medium)
			return 0;
		out->txe_filled = 1;

		efa_proto_txe_fill(txe, ep, ctx->peer, &msg, ofi_op_msg, 0,
				       0, 0, proto);
		txe->msg_id = ctx->peer->next_msg_id++;
	} else {
		out->selected_medium = (txe->proto == &efa_proto_medium);
		proto = txe->proto;
	}

	out->ret = proto->construct_tx_pkes(ep, txe, &pke_send_flags);
	if (out->ret)
		return 0;

	out->req_pkt_type = txe->req_pkt_type;
	out->total_len = txe->total_len;
	out->pke_cnt = ep->send_pkt_entry_vec_size;
	if (out->pke_cnt > EFA_TEST_PROTO_MAX_PKES)
		return -FI_ETOOSMALL;

	for (i = 0; i < out->pke_cnt; ++i) {
		struct efa_proto_pke *pke = ep->send_pkt_entry_vec[i];
		struct efa_proto_medium_rtm_base_hdr *hdr;

		if (pke->handle_pke ==
		    &efa_proto_medium_handle_rtm_send_completion)
			out->callbacks_set++;
		if (pke->ope == txe)
			out->ope_backrefs_set++;

		hdr = efa_proto_pke_get_medium_rtm_base_hdr(pke);
		out->msg_lengths[i] = hdr->msg_length;
		out->seg_offsets[i] = hdr->seg_offset;
		out->payload_sizes[i] = pke->payload_size;
	}

	for (i = 0; i < out->pke_cnt; ++i)
		efa_proto_pke_release_tx(ep->send_pkt_entry_vec[i]);

	return 0;
}

int efa_test_proto_medium_construct(struct fid_ep *ep, struct fid_av *av,
				    struct fid_domain *domain,
				    struct efa_test_proto_construct_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	struct efa_proto_ope *txe;
	int err;

	err = efa_test_proto_setup_peer(ep, av, &ctx);
	if (err)
		return err;

	err = efa_test_proto_setup_buf(domain, &ctx, EFA_TEST_PROTO_MEDIUM_LEN);
	if (err)
		return err;

	txe = ofi_buf_alloc(ctx.ep->base_ep.txe_pool);
	if (!txe) {
		efa_test_proto_teardown_buf(&ctx);
		return -FI_ENOMEM;
	}

	err = efa_test_proto_medium_build(&ctx, txe, 1, out);

	/*
	 * efa_proto_txe_release() unlinks list entries that only
	 * efa_proto_txe_construct_common() initialises, so a txe the build bailed
	 * out of before the fill goes straight back to the pool.
	 */
	if (out->txe_filled)
		efa_proto_txe_release(txe);
	else
		ofi_buf_free(txe);
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

int efa_test_proto_medium_construct_repost(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	struct efa_test_proto_construct_result *first,
	struct efa_test_proto_construct_result *second)
{
	struct efa_test_proto_ctx ctx = {0};
	struct efa_proto_ope *txe;
	int err;

	err = efa_test_proto_setup_peer(ep, av, &ctx);
	if (err)
		return err;

	err = efa_test_proto_setup_buf(domain, &ctx, EFA_TEST_PROTO_MEDIUM_LEN);
	if (err)
		return err;

	txe = ofi_buf_alloc(ctx.ep->base_ep.txe_pool);
	if (!txe) {
		efa_test_proto_teardown_buf(&ctx);
		return -FI_ENOMEM;
	}

	err = efa_test_proto_medium_build(&ctx, txe, 1, first);
	if (!err && !first->ret)
		err = efa_test_proto_medium_build(&ctx, txe, 0, second);

	if (first->txe_filled)
		efa_proto_txe_release(txe);
	else
		ofi_buf_free(txe);
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

/*
 * fi_send a medium message and snapshot the packets it posted. The callbacks
 * release the packet they are given, so they must be read beforehand.
 */
static int efa_test_proto_medium_send(struct efa_test_proto_ctx *ctx,
				      struct fid_ep *ep,
				      struct efa_proto_pke **pkes,
				      size_t *pke_cnt)
{
	size_t i;
	int err;

	err = fi_send(ep, ctx->buf, ctx->len, fi_mr_desc(ctx->mr),
		      ctx->peer_addr, NULL);
	if (err)
		return err;

	*pke_cnt = ctx->ep->send_pkt_entry_vec_size;
	if (*pke_cnt < 2 || *pke_cnt > EFA_TEST_PROTO_MAX_PKES)
		return -FI_ETOOSMALL;

	for (i = 0; i < *pke_cnt; ++i) {
		pkes[i] = ctx->ep->send_pkt_entry_vec[i];
		if (!pkes[i] || !pkes[i]->handle_pke)
			return -FI_EINVAL;
	}
	return 0;
}

int efa_test_proto_medium_completion(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	struct efa_test_proto_completion_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	struct efa_proto_pke *pkes[EFA_TEST_PROTO_MAX_PKES];
	struct efa_proto_ope *txe;
	size_t i;
	int err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup_peer(ep, av, &ctx);
	if (err)
		return err;

	err = efa_test_proto_setup_buf(domain, &ctx, EFA_TEST_PROTO_MEDIUM_LEN);
	if (err)
		return err;

	err = efa_test_proto_medium_send(&ctx, ep, pkes, &out->pke_cnt);
	if (err)
		goto out;

	out->ope_list_after_send = efa_test_proto_ope_list_count(ctx.ep);

	txe = pkes[0]->ope;
	if (!txe || *efa_test_medium_bytes_acked(txe) != 0) {
		err = -FI_EINVAL;
		goto out;
	}
	out->total_len = txe->total_len;

	for (i = 0; i < out->pke_cnt; ++i) {
		out->payload_sizes[i] = pkes[i]->payload_size;

		efa_proto_ep_record_tx_op_completed(ctx.ep, pkes[i]);
		pkes[i]->handle_pke(pkes[i]);

		/*
		 * The last callback releases the txe, so read bytes_acked from
		 * it only while a packet still holds a reference.
		 */
		out->bytes_acked_after[i] =
			(i + 1 < out->pke_cnt) ?
				*efa_test_medium_bytes_acked(txe) :
				0;
		out->ope_list_after[i] = efa_test_proto_ope_list_count(ctx.ep);
	}

out:
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

int efa_test_zero_copy_send_end_to_end(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain, struct efa_test_proto_zero_copy_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	struct efa_proto_pke *pke;
	struct efa_proto_ope *txe;
	struct fi_cq_err_entry err_entry;
	int err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup_peer(ep, av, &ctx);
	if (err)
		return err;

	err = efa_test_proto_setup_buf(domain, &ctx, 64);
	if (err)
		return err;

	ctx.ep->peer_may_have_zcpy_rx = true;
	ctx.peer->extra_info[0] |= EFA_PROTO_EXTRA_FEATURE_REQUEST_USER_RECV_QP;
	ctx.peer->user_recv_qp.qpn = 99;
	ctx.peer->user_recv_qp.qkey = 0xABCD;

	err = fi_send(ep, ctx.buf, ctx.len, fi_mr_desc(ctx.mr), ctx.peer_addr,
		      NULL);
	if (err)
		goto out;

	out->ope_list_after_send = efa_test_proto_ope_list_count(ctx.ep);
	out->pke_cnt = ctx.ep->send_pkt_entry_vec_size;
	if (out->pke_cnt != 1) {
		err = -FI_EINVAL;
		goto out;
	}

	pke = ctx.ep->send_pkt_entry_vec[0];
	if (!pke || !pke->ope || !pke->handle_pke) {
		err = -FI_EINVAL;
		goto out;
	}

	out->send_to_user_recv_qp =
		!!(pke->flags & EFA_PROTO_PKE_SEND_TO_USER_RECV_QP);
	out->has_no_base_hdr = !!(pke->flags & EFA_PROTO_PKE_HAS_NO_BASE_HDR);
	out->pkt_size = pke->pkt_size;
	out->payload_size = pke->payload_size;
	out->handler_set = pke->handle_pke != NULL;

	txe = pke->ope;
	out->req_pkt_type = txe->req_pkt_type;
	out->expected_req_pkt_type = EFA_PROTO_EAGER_MSGRTM_PKT;

	efa_proto_pke_handle_send_completion(pke);

	out->ope_list_after_completion = efa_test_proto_ope_list_count(ctx.ep);
	memset(&err_entry, 0, sizeof(err_entry));
	out->cq_readerr_after_completion = fi_cq_readerr(cq, &err_entry, 0);

out:
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

int efa_test_proto_medium_peer_abort(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain,
	struct efa_test_proto_peer_abort_result *out)
{
	static struct efa_proto_mr stale_source_mr;
	struct efa_test_proto_ctx ctx = {0};
	struct efa_proto_pke *pkes[EFA_TEST_PROTO_MAX_PKES];
	struct fi_cq_err_entry err_entry;
	struct efa_proto_ope *txe;
	size_t i;
	int err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup_peer(ep, av, &ctx);
	if (err)
		return err;

	/* The peer must advertise PEER_ERROR support or the emit is skipped. */
	ctx.peer->extra_info[0] |= EFA_PROTO_EXTRA_FEATURE_PEER_ERROR;

	err = efa_test_proto_setup_buf(domain, &ctx, EFA_TEST_PROTO_MEDIUM_LEN);
	if (err)
		return err;

	err = efa_test_proto_medium_send(&ctx, ep, pkes, &out->pke_cnt);
	if (err)
		goto out;

	txe = pkes[0]->ope;
	if (!txe) {
		err = -FI_EINVAL;
		goto out;
	}
	out->req_pkt_type_is_rtm = efa_proto_pkt_type_is_rtm(txe->req_pkt_type);

	/*
	 * The application closes the source MR while the send is in flight: the
	 * MR's generation no longer matches the snapshot taken at dispatch.
	 */
	stale_source_mr.gen = 1;
	txe->iov_count = 1;
	txe->desc[0] = &stale_source_mr;
	txe->desc_gen[0] = 2;

	efa_proto_txe_handle_error(txe, FI_ECANCELED, FI_EFA_ERR_PKT_POST);
	out->abort_pending_after_error =
		!!(txe->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING);
	out->emitted_after_error =
		!!(txe->internal_flags &
		   EFA_PROTO_PEER_ERROR_EMITTED_OR_SKIPPED);
	memset(&err_entry, 0, sizeof(err_entry));
	out->readerr_after_error = fi_cq_readerr(cq, &err_entry, 0);

	/*
	 * Every in-flight data WR now completes successfully. Only the last one
	 * drains the txe, so only it may emit.
	 */
	for (i = 0; i < out->pke_cnt; ++i) {
		efa_proto_ep_record_tx_op_completed(ctx.ep, pkes[i]);
		pkes[i]->handle_pke(pkes[i]);

		out->emitted_after[i] =
			!!(txe->internal_flags &
			   EFA_PROTO_PEER_ERROR_EMITTED_OR_SKIPPED);
		memset(&err_entry, 0, sizeof(err_entry));
		out->readerr_after[i] = fi_cq_readerr(cq, &err_entry, 0);
	}

	out->ope_list_after_data = efa_test_proto_ope_list_count(ctx.ep);
	memset(&err_entry, 0, sizeof(err_entry));
	out->readerr_after_data = fi_cq_readerr(cq, &err_entry, 0);

	/*
	 * The PEER_ERROR_PKT's own send completion releases the txe and writes
	 * the single peer-abort error completion. Emitting it reused
	 * ep->send_pkt_entry_vec, so its packet is at slot 0.
	 */
	efa_proto_pke_handle_send_completion(ctx.ep->send_pkt_entry_vec[0]);

	out->ope_list_final = efa_test_proto_ope_list_count(ctx.ep);
	memset(&err_entry, 0, sizeof(err_entry));
	out->readerr_final = fi_cq_readerr(cq, &err_entry, 0);
	if (out->readerr_final == 1) {
		out->final_err = err_entry.err;
		out->final_prov_errno = err_entry.prov_errno;
	}

out:
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

static struct efa_hmem_info efa_test_proto_saved_system_hmem_info;
static uint32_t efa_test_proto_saved_vendor_part_id;

int efa_test_proto_large_len_beyond_medium(struct fid_ep *ep)
{
	struct efa_proto_ep *efa_proto_ep = efa_test_proto_ep(ep);

	return EFA_TEST_PROTO_LARGE_LEN > efa_proto_ep->mtu_size &&
	       EFA_TEST_PROTO_LARGE_LEN >
		       efa_proto_medium.max_size[FI_HMEM_SYSTEM];
}

int efa_test_proto_device_supports_rdma_read(void)
{
	return g_efa_selected_device_cnt > 0 && efa_device_support_rdma_read();
}

void efa_test_proto_save_globals(void)
{
	efa_test_proto_saved_system_hmem_info = g_efa_hmem_info[FI_HMEM_SYSTEM];
	if (g_efa_selected_device_cnt > 0)
		efa_test_proto_saved_vendor_part_id =
			g_efa_selected_device_list[0].ibv_attr.vendor_part_id;
}

void efa_test_proto_restore_globals(void)
{
	g_efa_hmem_info[FI_HMEM_SYSTEM] = efa_test_proto_saved_system_hmem_info;
	efa_proto_init_bounds_for_hmem_iface(FI_HMEM_SYSTEM, FI_HMEM_SYSTEM);
	if (g_efa_selected_device_cnt > 0)
		g_efa_selected_device_list[0].ibv_attr.vendor_part_id =
			efa_test_proto_saved_vendor_part_id;
}

static void efa_test_proto_enable_read(struct efa_test_proto_ctx *ctx,
				       size_t runt_size)
{
	struct efa_hmem_info *info = &g_efa_hmem_info[FI_HMEM_SYSTEM];

	ctx->peer->extra_info[0] |= EFA_PROTO_EXTRA_FEATURE_RDMA_READ;
	g_efa_selected_device_list[0].ibv_attr.vendor_part_id = 0xEFA1;
	ctx->peer->device_version = 0xEFA1;
	ctx->ep->use_device_rdma = true;

	info->runt_size = runt_size;
	efa_proto_runtread.min_size[FI_HMEM_SYSTEM] = EFA_TEST_PROTO_LARGE_LEN;
	efa_proto_longread.min_size[FI_HMEM_SYSTEM] = EFA_TEST_PROTO_LARGE_LEN;
}

static int efa_test_proto_setup(struct fid_ep *ep, struct fid_av *av,
				struct fid_domain *domain, int read_peer,
				size_t runt_size, size_t len,
				struct efa_test_proto_ctx *ctx)
{
	int err;

	err = efa_test_proto_setup_peer(ep, av, ctx);
	if (err)
		return err;

	if (read_peer)
		efa_test_proto_enable_read(ctx, runt_size);

	return efa_test_proto_setup_buf(domain, ctx, len);
}

static void efa_test_proto_build_msg(struct efa_test_proto_ctx *ctx,
				     int with_desc, struct fi_msg *msg,
				     struct iovec *iov, void **desc)
{
	memset(msg, 0, sizeof(*msg));
	iov->iov_base = ctx->buf;
	iov->iov_len = ctx->len;
	*desc = fi_mr_desc(ctx->mr);
	msg->msg_iov = iov;
	msg->desc = with_desc ? desc : NULL;
	msg->iov_count = 1;
	msg->addr = ctx->peer_addr;
}

static void efa_test_proto_copy_name(char *dst, size_t size,
				     struct efa_proto_iface *proto)
{
	if (!proto)
		return;
	strncpy(dst, proto->name, size);
	dst[size - 1] = '\0';
}

int efa_test_proto_select(struct fid_ep *ep, struct fid_av *av,
			  struct fid_domain *domain, int read_peer,
			  size_t runt_size, int with_desc, uint64_t flags,
			  struct efa_test_proto_select_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	struct efa_proto_iface *proto = NULL;
	struct efa_proto_domain *proto_domain;
	struct ofi_mr_cache *saved_cache;
	struct efa_proto_ope *txe;
	struct fi_msg msg;
	struct iovec iov;
	void *desc;
	int err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup(ep, av, domain, read_peer, runt_size,
				   EFA_TEST_PROTO_LARGE_LEN, &ctx);
	if (err)
		return err;

	efa_test_proto_build_msg(&ctx, with_desc, &msg, &iov, &desc);

	txe = ofi_buf_alloc(ctx.ep->base_ep.txe_pool);
	if (!txe) {
		efa_test_proto_teardown_buf(&ctx);
		return -FI_ENOMEM;
	}

	proto_domain = efa_proto_ep_proto_domain(ctx.ep);
	saved_cache = proto_domain->cache;
	if (!with_desc)
		proto_domain->cache = NULL;

	out->ret = efa_proto_select_send_protocol(
		ctx.ep, ctx.peer, &msg, ofi_op_msg, flags, txe, &proto);

	proto_domain->cache = saved_cache;

	efa_test_proto_copy_name(out->proto_name, sizeof(out->proto_name),
				 proto);

	ofi_buf_free(txe);
	efa_test_proto_teardown_buf(&ctx);
	return 0;
}


static int efa_test_proto_select_multi_iov_impl(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	int read_peer, enum efa_test_proto_op op, enum fi_hmem_iface dev_iface,
	int dev_iov, bool dev_p2p, uint64_t flags, size_t len,
	bool before_handshake, struct efa_test_proto_select_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	struct efa_proto_iface *proto = NULL;
	struct efa_proto_ope *txe;
	struct efa_proto_rma_target *rma;
	struct efa_proto_mr dev_mr;
	struct iovec iov[2];
	void *desc[2];
	struct fi_msg msg = {0};
	bool saved_p2p;
	int saved_opt, err, i;

	memset(out, 0, sizeof(*out));
	assert(len <= EFA_TEST_PROTO_LARGE_LEN);

	err = efa_test_proto_setup(ep, av, domain, read_peer, 0,
				   EFA_TEST_PROTO_LARGE_LEN, &ctx);
	if (err)
		return err;

	if (before_handshake) {
		ctx.peer->flags &= ~EFA_PROTO_PEER_HANDSHAKE_RECEIVED;
		ctx.peer->extra_info[0] = 0;
	}

	for (i = 0; i < 2; i++) {
		iov[i].iov_base = (char *) ctx.buf + i * (len / 2);
		iov[i].iov_len = i ? len - len / 2 : len / 2;
		desc[i] = fi_mr_desc(ctx.mr);
	}

	/*
	 * Stand in a device registration of the same buffer. Copy the whole
	 * efa_proto_mr, whose MR generation selection also reads, and change
	 * only the iface; p2p for it comes from g_efa_hmem_info.
	 */
	dev_mr = *(struct efa_proto_mr *) desc[0];
	dev_mr.efa_mr.iface = dev_iface;
	if (dev_iov >= 0)
		desc[dev_iov] = &dev_mr;

	msg.msg_iov = iov;
	msg.desc = desc;
	msg.iov_count = 2;
	msg.addr = ctx.peer_addr;

	txe = ofi_buf_alloc(ctx.ep->base_ep.txe_pool);
	if (!txe) {
		efa_test_proto_teardown_buf(&ctx);
		return -FI_ENOMEM;
	}

	saved_p2p = g_efa_hmem_info[dev_iface].p2p_supported_by_device;
	saved_opt = ctx.ep->hmem_p2p_opt;
	g_efa_hmem_info[dev_iface].p2p_supported_by_device = dev_p2p;
	/*
	 * Match the endpoint's default for this p2p support
	 * (efa_proto_ep_open()): FI_HMEM_P2P_REQUIRED with a p2p capable
	 * device, FI_HMEM_P2P_DISABLED without one. The host the test runs on
	 * may have either.
	 */
	ctx.ep->hmem_p2p_opt = dev_p2p ? FI_HMEM_P2P_REQUIRED :
					 FI_HMEM_P2P_DISABLED;

	if (op == EFA_TEST_PROTO_OP_SEND) {
		/*
		 * Hold the lock the send path holds: before the handshake,
		 * selection may post the packet that asks for it.
		 */
		EFA_GENLOCK_LOCK(&ctx.ep->srx_lock, efa_srx_lock_sym);
		out->ret = efa_proto_select_send_protocol(
			ctx.ep, ctx.peer, &msg, ofi_op_msg, flags, txe, &proto);
		EFA_GENLOCK_UNLOCK(&ctx.ep->srx_lock, efa_srx_lock_sym);
		out->handshake_requested =
			!!(ctx.peer->flags & EFA_PROTO_PEER_REQ_SENT);
	} else {
		efa_proto_txe_construct(txe, ctx.ep, ctx.peer, &msg,
					op == EFA_TEST_PROTO_OP_WRITE ?
						ofi_op_write : ofi_op_read_req,
					&efa_proto_rma_pending, flags, 0);
		rma = efa_proto_txe_rma(txe);
		rma->rma_iov_count = 1;
		rma->rma_iov[0].len = txe->total_len;
		out->ret = op == EFA_TEST_PROTO_OP_WRITE ?
				   efa_proto_rma_choose_write_protocol(ctx.ep, txe) :
				   efa_proto_rma_choose_read_protocol(ctx.ep, txe);
		/* A refused RMA keeps the rma_pending placeholder. */
		proto = out->ret ? NULL : txe->proto;
	}

	g_efa_hmem_info[dev_iface].p2p_supported_by_device = saved_p2p;
	ctx.ep->hmem_p2p_opt = saved_opt;

	efa_test_proto_copy_name(out->proto_name, sizeof(out->proto_name),
				 proto);

	if (op == EFA_TEST_PROTO_OP_SEND)
		ofi_buf_free(txe);
	else
		efa_proto_txe_release(txe);
	efa_test_proto_teardown_buf(&ctx);
	return 0;
}

int efa_test_proto_select_multi_iov(struct fid_ep *ep, struct fid_av *av,
				    struct fid_domain *domain, int read_peer,
				    enum efa_test_proto_op op,
				    enum fi_hmem_iface dev_iface, int dev_iov,
				    bool dev_p2p, uint64_t flags, size_t len,
				    struct efa_test_proto_select_result *out)
{
	return efa_test_proto_select_multi_iov_impl(ep, av, domain, read_peer,
						    op, dev_iface, dev_iov,
						    dev_p2p, flags, len, false,
						    out);
}

int efa_test_proto_select_multi_iov_before_handshake(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	enum fi_hmem_iface dev_iface, int dev_iov,
	struct efa_test_proto_select_result *out)
{
	return efa_test_proto_select_multi_iov_impl(ep, av, domain, 1,
						    EFA_TEST_PROTO_OP_SEND,
						    dev_iface, dev_iov, true, 0,
						    128, true, out);
}

static void efa_test_proto_set_system_bounds(struct efa_proto_iface *proto, size_t min, size_t max)
{
	proto->min_size[FI_HMEM_SYSTEM] = min;
	proto->max_size[FI_HMEM_SYSTEM] = max;
}

int efa_test_proto_bounds_select(struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain, enum efa_test_proto_bounds_case test_case, struct efa_test_proto_select_result *out)
{
	const size_t len = EFA_TEST_PROTO_BOUNDS_LEN;
	bool write = test_case >= EFA_TEST_PROTO_BOUNDS_WRITE_GAP;
	struct efa_test_proto_ctx ctx = {0};
	struct efa_proto_iface *proto = NULL;
	struct efa_proto_rma_target *rma;
	uint64_t flags = 0;
	struct efa_proto_ope *txe;
	struct fi_msg msg;
	struct iovec iov;
	void *desc;
	int err;

	memset(out, 0, sizeof(*out));

	/* Keep eager and eager_write below the size; the default bounds of the others take it */
	efa_test_proto_set_system_bounds(&efa_proto_eager, 0, len - 1);
	efa_test_proto_set_system_bounds(&efa_proto_eager_write, 0, len - 1);
	switch (test_case) {
	case EFA_TEST_PROTO_BOUNDS_OVERLAP:
		efa_test_proto_set_system_bounds(&efa_proto_eager, 0, len);
		break;
	case EFA_TEST_PROTO_BOUNDS_MEDIUM_MIN:
		efa_test_proto_set_system_bounds(&efa_proto_medium, len, SIZE_MAX);
		break;
	case EFA_TEST_PROTO_BOUNDS_GAP:
		efa_test_proto_set_system_bounds(&efa_proto_medium, len + 1, SIZE_MAX);
		efa_test_proto_set_system_bounds(&efa_proto_longcts, len + 1, SIZE_MAX);
		break;
	case EFA_TEST_PROTO_BOUNDS_INJECT:
	case EFA_TEST_PROTO_BOUNDS_WRITE_INJECT:
		flags = FI_INJECT;
		break;
	default:
		break;
	}

	err = efa_test_proto_setup(ep, av, domain, 0, 0, len, &ctx);
	if (err)
		return err;

	efa_test_proto_build_msg(&ctx, 1, &msg, &iov, &desc);
	txe = ofi_buf_alloc(ctx.ep->base_ep.txe_pool);
	if (!txe) {
		efa_test_proto_teardown_buf(&ctx);
		return -FI_ENOMEM;
	}

	if (write) {
		/* efa_proto_rma_choose_write_protocol() picks an emulated write
		 * protocol for a txe, so build one first */
		efa_test_txe_construct(txe, ctx.ep, ctx.peer, &msg,
				       ofi_op_write,
				       &efa_proto_rma_pending, flags,
				       0);
		rma = efa_proto_txe_rma(txe);
		rma->rma_iov_count = 1;
		rma->rma_iov[0].len = len;
		efa_proto_select_emulated_write_protocol(ctx.ep, ctx.peer, txe, false, &proto);
		out->ret = proto ? 0 : -FI_EOPNOTSUPP;
	} else {
		out->ret = efa_proto_select_send_protocol(ctx.ep, ctx.peer, &msg, ofi_op_msg, flags, txe, &proto);
	}
	efa_test_proto_copy_name(out->proto_name, sizeof(out->proto_name), proto);

	if (write)
		efa_proto_txe_release(txe);
	else
		ofi_buf_free(txe);
	efa_test_proto_teardown_buf(&ctx);
	return 0;
}

int efa_test_proto_select_before_handshake(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	int homogeneous_peers, const char *forced,
	struct efa_test_proto_select_result *out)
{
	struct efa_test_proto_force_state st;
	struct efa_test_proto_ctx ctx = {0};
	struct efa_proto_iface *proto = NULL;
	struct efa_proto_ope *txe;
	bool saved_homogeneous_peers;
	struct fi_msg msg;
	struct iovec iov;
	void *desc;
	int err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup(ep, av, domain, 1, EFA_TEST_PROTO_RUNT_SIZE,
				   EFA_TEST_PROTO_LARGE_LEN, &ctx);
	if (err)
		return err;

	ctx.peer->flags &= ~EFA_PROTO_PEER_HANDSHAKE_RECEIVED;
	ctx.peer->extra_info[0] = 0;

	efa_test_proto_build_msg(&ctx, 1, &msg, &iov, &desc);

	txe = ofi_buf_alloc(ctx.ep->base_ep.txe_pool);
	if (!txe) {
		efa_test_proto_teardown_buf(&ctx);
		return -FI_ENOMEM;
	}

	saved_homogeneous_peers = ctx.ep->homogeneous_peers;
	ctx.ep->homogeneous_peers = homogeneous_peers;
	if (forced)
		efa_test_proto_force_begin(forced, &st);

	/*
	 * Hold the lock the send path holds: before the handshake, selection may
	 * post the packet that asks for it.
	 */
	EFA_GENLOCK_LOCK(&ctx.ep->srx_lock, efa_srx_lock_sym);
	out->ret = efa_proto_select_send_protocol(
		ctx.ep, ctx.peer, &msg, ofi_op_msg, 0, txe, &proto);
	EFA_GENLOCK_UNLOCK(&ctx.ep->srx_lock, efa_srx_lock_sym);
	out->handshake_requested =
		!!(ctx.peer->flags & EFA_PROTO_PEER_REQ_SENT);

	if (forced)
		efa_test_proto_force_end(&st);
	ctx.ep->homogeneous_peers = saved_homogeneous_peers;

	efa_test_proto_copy_name(out->proto_name, sizeof(out->proto_name),
				 proto);

	ofi_buf_free(txe);
	efa_test_proto_teardown_buf(&ctx);
	return 0;
}

static int efa_test_proto_select_and_construct(struct efa_test_proto_ctx *ctx,
					       struct efa_proto_ope *txe,
					       struct efa_proto_iface *expected,
					       int *selected, int *filled,
					       ssize_t *construct_ret)
{
	struct efa_proto_iface *proto = NULL;
	uint64_t pke_send_flags;
	struct fi_msg msg;
	struct iovec iov;
	void *desc;
	int err;

	*selected = 0;
	*filled = 0;

	efa_test_proto_build_msg(ctx, 1, &msg, &iov, &desc);

	err = efa_proto_select_send_protocol(ctx->ep, ctx->peer, &msg,
						 ofi_op_msg, 0, txe, &proto);
	if (err)
		return err;

	*selected = (proto == expected);
	if (!*selected)
		return 0;

	efa_proto_txe_fill(txe, ctx->ep, ctx->peer, &msg, ofi_op_msg, 0, 0,
			       0, proto);
	*filled = 1;
	txe->msg_id = ctx->peer->next_msg_id++;

	*construct_ret = proto->construct_tx_pkes(ctx->ep, txe, &pke_send_flags);
	return 0;
}

static void efa_test_proto_release_send_pkes(struct efa_proto_ep *ep)
{
	size_t i;

	for (i = 0; i < ep->send_pkt_entry_vec_size; ++i)
		efa_proto_pke_release_tx(ep->send_pkt_entry_vec[i]);
}

static void efa_test_proto_release_txe(struct efa_proto_ope *txe, int filled)
{
	if (filled)
		efa_proto_txe_release(txe);
	else
		ofi_buf_free(txe);
}

int efa_test_longread_construct_builds_one_pke(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	struct efa_test_proto_longread_construct_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	struct efa_proto_longread_rtm_base_hdr *rtm_hdr;
	struct fi_rma_iov *read_iov;
	struct efa_proto_ope *txe;
	struct efa_proto_pke *pke;
	size_t hdr_size;
	int filled, err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup(ep, av, domain, 1, 0,
				   EFA_TEST_PROTO_LARGE_LEN, &ctx);
	if (err)
		return err;

	txe = ofi_buf_alloc(ctx.ep->base_ep.txe_pool);
	if (!txe) {
		efa_test_proto_teardown_buf(&ctx);
		return -FI_ENOMEM;
	}

	err = efa_test_proto_select_and_construct(&ctx, txe,
						  &efa_proto_longread,
						  &out->selected, &filled,
						  &out->ret);
	if (err || !out->selected || out->ret)
		goto out;

	out->pke_cnt = ctx.ep->send_pkt_entry_vec_size;
	out->req_pkt_type = txe->req_pkt_type;
	out->expected_req_pkt_type = EFA_PROTO_LONGREAD_MSGRTM_PKT;
	out->total_len = txe->total_len;
	out->tx_id = txe->local_ope_id;
	out->iov_count = txe->iov_count;
	out->buf_addr = (uint64_t) ctx.buf;
	out->buf_len = ctx.len;
	out->mr_key = fi_mr_key(ctx.mr);

	pke = ctx.ep->send_pkt_entry_vec[0];
	out->handler_set = pke->handle_pke ==
			   &efa_proto_longread_handle_rtm_send_completion;
	out->ope_set = pke->ope == txe;
	out->payload_size = pke->payload_size;

	rtm_hdr = efa_proto_pke_get_longread_rtm_base_hdr(pke);
	out->msg_length = rtm_hdr->msg_length;
	out->send_id = rtm_hdr->send_id;
	out->read_iov_count = rtm_hdr->read_iov_count;

	hdr_size = efa_proto_pke_get_req_hdr_size(pke);
	read_iov = (struct fi_rma_iov *) (pke->wiredata + hdr_size);
	out->read_iov_addr = read_iov[0].addr;
	out->read_iov_len = read_iov[0].len;
	out->read_iov_key = read_iov[0].key;
	out->pkt_size = pke->pkt_size;
	out->expected_pkt_size =
		hdr_size + txe->iov_count * sizeof(struct fi_rma_iov);

	efa_test_proto_release_send_pkes(ctx.ep);
out:
	efa_test_proto_release_txe(txe, filled);
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

static int64_t efa_test_proto_read_msg_in_flight(struct efa_proto_ep *ep)
{
	return ofi_atomic_get64(&efa_proto_ep_proto_domain(ep)->num_read_msg_in_flight);
}

int efa_test_longread_construct_is_repeatable(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	struct efa_test_proto_repeat_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	struct efa_proto_ope *txe;
	uint64_t pke_send_flags;
	int filled, err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup(ep, av, domain, 1, 0,
				   EFA_TEST_PROTO_LARGE_LEN, &ctx);
	if (err)
		return err;

	txe = ofi_buf_alloc(ctx.ep->base_ep.txe_pool);
	if (!txe) {
		efa_test_proto_teardown_buf(&ctx);
		return -FI_ENOMEM;
	}

	err = efa_test_proto_select_and_construct(&ctx, txe,
						  &efa_proto_longread,
						  &out->selected, &filled,
						  &out->first_ret);
	if (err || !out->selected || out->first_ret)
		goto out;

	out->total_len = txe->total_len;
	out->first_pke_cnt = ctx.ep->send_pkt_entry_vec_size;
	out->first_req_pkt_type = txe->req_pkt_type;
	efa_test_proto_release_send_pkes(ctx.ep);

	txe->proto->handle_tx_pkes_posted(ctx.ep, txe);
	out->read_msg_counted_after_first_hook =
		!!(txe->internal_flags & EFA_PROTO_TXE_READ_MSG_COUNTED);
	out->read_msg_in_flight_after_first_hook =
		efa_test_proto_read_msg_in_flight(ctx.ep);

	out->second_ret = txe->proto->construct_tx_pkes(ctx.ep, txe,
							&pke_send_flags);
	if (out->second_ret)
		goto release_slot;

	out->second_pke_cnt = ctx.ep->send_pkt_entry_vec_size;
	out->second_req_pkt_type = txe->req_pkt_type;
	out->second_msg_length = efa_proto_pke_get_longread_rtm_base_hdr(
					 ctx.ep->send_pkt_entry_vec[0])->msg_length;

	txe->proto->handle_tx_pkes_posted(ctx.ep, txe);
	out->read_msg_in_flight_after_second_hook =
		efa_test_proto_read_msg_in_flight(ctx.ep);

	efa_test_proto_release_send_pkes(ctx.ep);
release_slot:
	efa_proto_txe_release_read_msg_slot(txe);
out:
	efa_test_proto_release_txe(txe, filled);
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

int efa_test_runtread_construct_is_repeatable(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	struct efa_test_proto_repeat_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	struct efa_proto_iface *next_proto = NULL;
	struct efa_proto_ope *txe, *next_txe;
	uint64_t pke_send_flags;
	struct fi_msg msg;
	struct iovec iov;
	void *desc;
	size_t i;
	int filled, err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup(ep, av, domain, 1, EFA_TEST_PROTO_RUNT_SIZE,
				   EFA_TEST_PROTO_LARGE_LEN, &ctx);
	if (err)
		return err;

	txe = ofi_buf_alloc(ctx.ep->base_ep.txe_pool);
	if (!txe) {
		efa_test_proto_teardown_buf(&ctx);
		return -FI_ENOMEM;
	}

	err = efa_test_proto_select_and_construct(&ctx, txe,
						  &efa_proto_runtread,
						  &out->selected, &filled,
						  &out->first_ret);
	if (err || !out->selected || out->first_ret)
		goto out;

	out->total_len = txe->total_len;
	out->first_pke_cnt = ctx.ep->send_pkt_entry_vec_size;
	if (out->first_pke_cnt > EFA_TEST_PROTO_MAX_PKES) {
		efa_test_proto_release_send_pkes(ctx.ep);
		err = -FI_ETOOSMALL;
		goto out;
	}
	for (i = 0; i < out->first_pke_cnt; ++i)
		out->first_seg_offsets[i] =
			efa_proto_pke_get_runtread_rtm_base_hdr(
				ctx.ep->send_pkt_entry_vec[i])->seg_offset;
	efa_test_proto_release_send_pkes(ctx.ep);
	out->first_req_pkt_type = txe->req_pkt_type;
	out->first_bytes_runt = efa_test_runt_sender(txe)->bytes_runt;

	txe->proto->handle_tx_pkes_posted(ctx.ep, txe);
	out->bytes_sent_after_first_hook =
		efa_test_runt_sender(txe)->bytes_sent;
	out->read_msg_counted_after_first_hook =
		!!(txe->internal_flags & EFA_PROTO_TXE_READ_MSG_COUNTED);
	out->read_msg_in_flight_after_first_hook =
		efa_test_proto_read_msg_in_flight(ctx.ep);

	out->second_ret = txe->proto->construct_tx_pkes(ctx.ep, txe,
							&pke_send_flags);
	if (out->second_ret)
		goto release_slot;

	out->second_pke_cnt = ctx.ep->send_pkt_entry_vec_size;
	out->second_req_pkt_type = txe->req_pkt_type;
	out->second_bytes_runt = efa_test_runt_sender(txe)->bytes_runt;
	for (i = 0; i < out->second_pke_cnt && i < EFA_TEST_PROTO_MAX_PKES; ++i)
		out->second_seg_offsets[i] =
			efa_proto_pke_get_runtread_rtm_base_hdr(
				ctx.ep->send_pkt_entry_vec[i])->seg_offset;

	txe->proto->handle_tx_pkes_posted(ctx.ep, txe);
	out->bytes_sent_after_second_hook =
		efa_test_runt_sender(txe)->bytes_sent;
	out->read_msg_in_flight_after_second_hook =
		efa_test_proto_read_msg_in_flight(ctx.ep);

	next_txe = ofi_buf_alloc(ctx.ep->base_ep.txe_pool);
	if (next_txe) {
		efa_test_proto_build_msg(&ctx, 1, &msg, &iov, &desc);
		err = efa_proto_select_send_protocol(ctx.ep, ctx.peer, &msg,
							 ofi_op_msg, 0, next_txe,
							 &next_proto);
		efa_test_proto_copy_name(out->next_proto_name,
					 sizeof(out->next_proto_name),
					 next_proto);
		ofi_buf_free(next_txe);
	} else {
		err = -FI_ENOMEM;
	}

	efa_test_proto_release_send_pkes(ctx.ep);
release_slot:
	efa_proto_txe_release_read_msg_slot(txe);
out:
	efa_test_proto_release_txe(txe, filled);
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

int efa_test_longcts_construct_builds_one_pke(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	struct efa_test_proto_longcts_construct_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	struct efa_proto_longcts_rtm_base_hdr *rtm_hdr;
	struct efa_proto_ope *txe;
	struct efa_proto_pke *pke;
	int filled, err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup(ep, av, domain, 0, 0,
				   EFA_TEST_PROTO_LARGE_LEN, &ctx);
	if (err)
		return err;

	txe = ofi_buf_alloc(ctx.ep->base_ep.txe_pool);
	if (!txe) {
		efa_test_proto_teardown_buf(&ctx);
		return -FI_ENOMEM;
	}

	err = efa_test_proto_select_and_construct(&ctx, txe,
						  &efa_proto_longcts,
						  &out->selected, &filled,
						  &out->ret);
	if (err || !out->selected || out->ret)
		goto out;

	out->pke_cnt = ctx.ep->send_pkt_entry_vec_size;
	out->req_pkt_type = txe->req_pkt_type;
	out->expected_req_pkt_type = EFA_PROTO_LONGCTS_MSGRTM_PKT;
	out->total_len = txe->total_len;
	out->tx_id = txe->local_ope_id;
	out->expected_credit_request = efa_env.tx_min_credits;

	pke = ctx.ep->send_pkt_entry_vec[0];
	out->handler_set = pke->handle_pke ==
			   &efa_proto_longcts_handle_req_send_completion;
	out->ope_set = pke->ope == txe;
	out->payload_size = pke->payload_size;

	rtm_hdr = efa_proto_pke_get_longcts_rtm_base_hdr(pke);
	out->msg_length = rtm_hdr->msg_length;
	out->send_id = rtm_hdr->send_id;
	out->credit_request = rtm_hdr->credit_request;

	efa_test_proto_release_send_pkes(ctx.ep);
out:
	efa_test_proto_release_txe(txe, filled);
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

int efa_test_longcts_construct_is_repeatable(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	struct efa_test_proto_repeat_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	struct efa_proto_ope *txe;
	uint64_t pke_send_flags;
	int filled, err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup(ep, av, domain, 0, 0,
				   EFA_TEST_PROTO_LARGE_LEN, &ctx);
	if (err)
		return err;

	txe = ofi_buf_alloc(ctx.ep->base_ep.txe_pool);
	if (!txe) {
		efa_test_proto_teardown_buf(&ctx);
		return -FI_ENOMEM;
	}

	err = efa_test_proto_select_and_construct(&ctx, txe,
						  &efa_proto_longcts,
						  &out->selected, &filled,
						  &out->first_ret);
	if (err || !out->selected || out->first_ret)
		goto out;

	out->total_len = txe->total_len;
	out->first_pke_cnt = ctx.ep->send_pkt_entry_vec_size;
	out->first_req_pkt_type = txe->req_pkt_type;
	out->first_payload_size = ctx.ep->send_pkt_entry_vec[0]->payload_size;

	txe->proto->handle_tx_pkes_posted(ctx.ep, txe);
	out->bytes_sent_after_first_hook =
		efa_test_longcts_sender(txe)->bytes_sent;
	efa_test_proto_release_send_pkes(ctx.ep);

	out->second_ret = txe->proto->construct_tx_pkes(ctx.ep, txe,
							&pke_send_flags);
	if (out->second_ret)
		goto out;

	out->second_pke_cnt = ctx.ep->send_pkt_entry_vec_size;
	out->second_req_pkt_type = txe->req_pkt_type;
	out->second_payload_size = ctx.ep->send_pkt_entry_vec[0]->payload_size;
	out->second_msg_length = efa_proto_pke_get_longcts_rtm_base_hdr(
					 ctx.ep->send_pkt_entry_vec[0])->msg_length;

	txe->proto->handle_tx_pkes_posted(ctx.ep, txe);
	out->bytes_sent_after_second_hook =
		efa_test_longcts_sender(txe)->bytes_sent;

	efa_test_proto_release_send_pkes(ctx.ep);
out:
	efa_test_proto_release_txe(txe, filled);
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

int efa_test_longcts_peer_abort_completes_txe_once(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain,
	struct efa_test_proto_longcts_peer_abort_result *out)
{
	static struct efa_proto_mr stale_source_mr;
	struct efa_test_proto_ctx ctx = {0};
	struct fi_cq_err_entry err_entry;
	struct efa_proto_pke *req_pke;
	struct efa_proto_ope *txe;
	int err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup(ep, av, domain, 0, 0,
				   EFA_TEST_PROTO_LARGE_LEN, &ctx);
	if (err)
		return err;

	ctx.peer->extra_info[0] |= EFA_PROTO_EXTRA_FEATURE_PEER_ERROR;

	err = fi_send(ep, ctx.buf, ctx.len, fi_mr_desc(ctx.mr), ctx.peer_addr,
		      NULL);
	if (err)
		goto out;

	out->pke_cnt = ctx.ep->send_pkt_entry_vec_size;
	if (out->pke_cnt != 1) {
		err = -FI_EINVAL;
		goto out;
	}
	req_pke = ctx.ep->send_pkt_entry_vec[0];
	out->handler_set = req_pke->handle_pke != NULL;

	txe = req_pke->ope;
	if (!txe || !req_pke->handle_pke) {
		err = -FI_EINVAL;
		goto out;
	}
	out->req_pkt_type = txe->req_pkt_type;
	out->expected_req_pkt_type = EFA_PROTO_LONGCTS_MSGRTM_PKT;
	out->payload_size = req_pke->payload_size;
	out->total_len = txe->total_len;

	stale_source_mr.gen = 1;
	txe->iov_count = 1;
	txe->desc[0] = &stale_source_mr;
	txe->desc_gen[0] = 2;

	efa_proto_txe_handle_error(txe, FI_ECANCELED, FI_EFA_ERR_PKT_POST);
	out->abort_pending_after_error =
		!!(txe->internal_flags & EFA_PROTO_OPE_PEER_ABORT_PENDING);
	out->emitted_after_error =
		!!(txe->internal_flags &
		   EFA_PROTO_PEER_ERROR_EMITTED_OR_SKIPPED);
	memset(&err_entry, 0, sizeof(err_entry));
	out->readerr_after_error = fi_cq_readerr(cq, &err_entry, 0);

	efa_proto_ep_record_tx_op_completed(ctx.ep, req_pke);
	req_pke->handle_pke(req_pke);

	out->emitted_after_req =
		!!(txe->internal_flags &
		   EFA_PROTO_PEER_ERROR_EMITTED_OR_SKIPPED);
	out->ope_list_after_req = efa_test_proto_ope_list_count(ctx.ep);
	memset(&err_entry, 0, sizeof(err_entry));
	out->readerr_after_req = fi_cq_readerr(cq, &err_entry, 0);

	efa_proto_pke_handle_send_completion(ctx.ep->send_pkt_entry_vec[0]);

	memset(&err_entry, 0, sizeof(err_entry));
	out->readerr_final = fi_cq_readerr(cq, &err_entry, 0);
	if (out->readerr_final == 1) {
		out->final_err = err_entry.err;
		out->final_prov_errno = err_entry.prov_errno;
	}
	memset(&err_entry, 0, sizeof(err_entry));
	out->readerr_after_final = fi_cq_readerr(cq, &err_entry, 0);
	out->ope_list_final = efa_test_proto_ope_list_count(ctx.ep);

out:
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

int efa_test_longcts_read_nack_continues_in_api_path(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain, size_t runt_size,
	bool nack_after_runt_completions,
	struct efa_test_proto_read_nack_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	struct fi_cq_data_entry cq_entry;
	struct efa_proto_pke *runt_pkes[EFA_TEST_PROTO_MAX_PKES];
	struct efa_proto_longcts_rtm_base_hdr *longcts_hdr;
	struct efa_proto_read_nack_hdr *nack_hdr;
	struct efa_proto_rtm_base_hdr *rtm_hdr;
	struct efa_proto_pke *nack_pke, *req_pke;
	struct efa_proto_ope *txe;
	size_t i, rx_pkts_to_post;
	int err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup(ep, av, domain, 1, runt_size,
				   EFA_TEST_PROTO_LARGE_LEN, &ctx);
	if (err)
		return err;

	err = fi_send(ep, ctx.buf, ctx.len, fi_mr_desc(ctx.mr), ctx.peer_addr,
		      NULL);
	if (err)
		goto out;

	out->runt_pke_cnt = ctx.ep->send_pkt_entry_vec_size;
	if (out->runt_pke_cnt < 1 ||
	    out->runt_pke_cnt > EFA_TEST_PROTO_MAX_PKES) {
		err = -FI_ETOOSMALL;
		goto out;
	}
	for (i = 0; i < out->runt_pke_cnt; ++i)
		runt_pkes[i] = ctx.ep->send_pkt_entry_vec[i];

	txe = runt_pkes[0]->ope;
	if (!txe) {
		err = -FI_EINVAL;
		goto out;
	}
	out->runt_req_pkt_type = txe->req_pkt_type;
	out->expected_runt_req_pkt_type = runt_size ?
					    EFA_PROTO_RUNTREAD_MSGRTM_PKT :
					    EFA_PROTO_LONGREAD_MSGRTM_PKT;
	out->read_msg_counted_before =
		!!(txe->internal_flags & EFA_PROTO_TXE_READ_MSG_COUNTED);
	if (txe->proto == &efa_proto_runtread) {
		out->bytes_sent_before = efa_test_runt_sender(txe)->bytes_sent;
		out->bytes_runt = efa_test_runt_sender(txe)->bytes_runt;
	}
	out->total_len = txe->total_len;

	nack_pke = efa_proto_pke_alloc(ctx.ep, ctx.ep->efa_rx_pkt_pool,
				     EFA_PROTO_PKE_FROM_EFA_RX_POOL);
	if (!nack_pke) {
		err = -FI_ENOMEM;
		goto out;
	}
	nack_pke->peer = ctx.peer;
	nack_hdr = (struct efa_proto_read_nack_hdr *) nack_pke->wiredata;
	nack_hdr->type = EFA_PROTO_READ_NACK_PKT;
	nack_hdr->send_id = txe->local_ope_id;
	out->old_tx_id = txe->local_ope_id;

	if (nack_after_runt_completions) {
		for (i = 0; i < out->runt_pke_cnt; ++i) {
			efa_proto_ep_record_tx_op_completed(ctx.ep, runt_pkes[i]);
			runt_pkes[i]->handle_pke(runt_pkes[i]);
		}
	}

	rx_pkts_to_post = ctx.ep->efa_rx_pkts_to_post;
	efa_proto_pke_handle_read_nack_recv(nack_pke);
	ctx.ep->efa_rx_pkts_to_post = rx_pkts_to_post;
	out->switched_on_nack = txe->proto == &efa_proto_longcts;

	if (!nack_after_runt_completions) {
		for (i = 0; i < out->runt_pke_cnt; ++i) {
			efa_proto_ep_record_tx_op_completed(ctx.ep, runt_pkes[i]);
			runt_pkes[i]->handle_pke(runt_pkes[i]);
		}
	}

	out->old_tx_id_live =
		efa_proto_ep_live_txe_from_id(ctx.ep, out->old_tx_id) != NULL;
	out->new_tx_id_live =
		efa_proto_ep_live_txe_from_id(ctx.ep, txe->local_ope_id) == txe;
	out->read_nack_flag = !!(txe->internal_flags & EFA_PROTO_OPE_READ_NACK);
	out->proto_is_longcts = txe->proto == &efa_proto_longcts;
	out->req_pkt_type = txe->req_pkt_type;
	out->expected_req_pkt_type = EFA_PROTO_LONGCTS_MSGRTM_PKT;
	out->read_msg_counted_after =
		!!(txe->internal_flags & EFA_PROTO_TXE_READ_MSG_COUNTED);
	out->read_msg_in_flight_after =
		efa_test_proto_read_msg_in_flight(ctx.ep);

	out->req_pke_cnt = ctx.ep->send_pkt_entry_vec_size;
	if (out->req_pke_cnt != 1) {
		err = -FI_EINVAL;
		goto out;
	}
	req_pke = ctx.ep->send_pkt_entry_vec[0];
	out->req_handler_set = req_pke->handle_pke ==
			       &efa_proto_longcts_handle_req_send_completion;
	out->req_ope_set = req_pke->ope == txe;
	out->req_payload_size = req_pke->payload_size;
	out->bytes_sent_after = efa_test_longcts_sender(txe)->bytes_sent;
	out->bytes_acked_after = efa_test_longcts_sender(txe)->bytes_acked;

	rtm_hdr = efa_proto_pke_get_rtm_base_hdr(req_pke);
	out->hdr_type = rtm_hdr->type;
	out->hdr_read_nack_flag = !!(rtm_hdr->flags & EFA_PROTO_REQ_READ_NACK);
	out->hdr_msg_id = rtm_hdr->msg_id;
	out->msg_id = txe->msg_id;

	longcts_hdr = efa_proto_pke_get_longcts_rtm_base_hdr(req_pke);
	out->hdr_msg_length = longcts_hdr->msg_length;
	out->hdr_send_id = longcts_hdr->send_id;
	out->tx_id = txe->local_ope_id;

	efa_proto_ep_record_tx_op_completed(ctx.ep, req_pke);
	req_pke->handle_pke(req_pke);

	out->ope_list_after_completions = efa_test_proto_ope_list_count(ctx.ep);
	out->cq_read_after_completions =
		efa_test_cq_read_staged_data_entry(cq, &cq_entry);

	efa_proto_txe_release(txe);
out:
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

int efa_test_longread_write_read_nack_continues(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain, bool nack_after_rtw_completion,
	struct efa_test_proto_read_nack_write_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	struct fi_cq_data_entry cq_entry;
	struct efa_proto_longcts_rtw_hdr *rtw_hdr;
	struct efa_proto_read_nack_hdr *nack_hdr;
	struct efa_proto_pke *rtw_pke, *nack_pke, *req_pke;
	struct efa_proto_ope *txe;
	size_t rx_pkts_to_post;
	int err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup(ep, av, domain, 1, 0,
				   EFA_TEST_PROTO_LARGE_LEN, &ctx);
	if (err)
		return err;

	out->rma_addr = 0x10000;
	out->rma_key = 0x1234;
	err = fi_write(ep, ctx.buf, ctx.len, fi_mr_desc(ctx.mr), ctx.peer_addr,
		       out->rma_addr, out->rma_key, NULL);
	if (err)
		goto out;

	out->rtw_pke_cnt = ctx.ep->send_pkt_entry_vec_size;
	if (out->rtw_pke_cnt != 1) {
		err = -FI_EINVAL;
		goto out;
	}
	rtw_pke = ctx.ep->send_pkt_entry_vec[0];
	txe = rtw_pke->ope;
	if (!txe) {
		err = -FI_EINVAL;
		goto out;
	}
	out->rtw_req_pkt_type = txe->req_pkt_type;
	out->expected_rtw_req_pkt_type = EFA_PROTO_LONGREAD_RTW_PKT;
	out->proto_was_longread_write = txe->proto == &efa_proto_longread_write;
	out->total_len = txe->total_len;

	nack_pke = efa_proto_pke_alloc(ctx.ep, ctx.ep->efa_rx_pkt_pool,
				     EFA_PROTO_PKE_FROM_EFA_RX_POOL);
	if (!nack_pke) {
		err = -FI_ENOMEM;
		goto out;
	}
	nack_pke->peer = ctx.peer;
	nack_hdr = (struct efa_proto_read_nack_hdr *) nack_pke->wiredata;
	nack_hdr->type = EFA_PROTO_READ_NACK_PKT;
	nack_hdr->send_id = txe->local_ope_id;
	out->old_tx_id = txe->local_ope_id;

	if (nack_after_rtw_completion) {
		efa_proto_ep_record_tx_op_completed(ctx.ep, rtw_pke);
		rtw_pke->handle_pke(rtw_pke);
	}

	rx_pkts_to_post = ctx.ep->efa_rx_pkts_to_post;
	efa_proto_pke_handle_read_nack_recv(nack_pke);
	ctx.ep->efa_rx_pkts_to_post = rx_pkts_to_post;
	out->switched_on_nack = txe->proto == &efa_proto_longcts_write;

	if (!nack_after_rtw_completion) {
		efa_proto_ep_record_tx_op_completed(ctx.ep, rtw_pke);
		rtw_pke->handle_pke(rtw_pke);
	}

	out->old_tx_id_live =
		efa_proto_ep_live_txe_from_id(ctx.ep, out->old_tx_id) != NULL;
	out->new_tx_id_live =
		efa_proto_ep_live_txe_from_id(ctx.ep, txe->local_ope_id) == txe;
	out->read_nack_flag = !!(txe->internal_flags & EFA_PROTO_OPE_READ_NACK);
	out->proto_is_longcts_write = txe->proto == &efa_proto_longcts_write;
	out->req_pkt_type = txe->req_pkt_type;
	out->expected_req_pkt_type = EFA_PROTO_LONGCTS_RTW_PKT;
	out->tx_id = txe->local_ope_id;

	out->req_pke_cnt = ctx.ep->send_pkt_entry_vec_size;
	if (out->req_pke_cnt != 1) {
		err = -FI_EINVAL;
		goto out;
	}
	req_pke = ctx.ep->send_pkt_entry_vec[0];
	out->req_handler_set = req_pke->handle_pke ==
			       &efa_proto_longcts_write_handle_send_completion;
	out->req_ope_set = req_pke->ope == txe;

	rtw_hdr = (struct efa_proto_longcts_rtw_hdr *) req_pke->wiredata;
	out->hdr_type = rtw_hdr->hdr.type;
	out->hdr_msg_length = rtw_hdr->msg_length;
	out->hdr_send_id = rtw_hdr->send_id;
	out->hdr_rma_iov_count = rtw_hdr->hdr.rma_iov_count;
	out->hdr_rma_iov_addr = rtw_hdr->rma_iov[0].addr;
	out->hdr_rma_iov_len = rtw_hdr->rma_iov[0].len;
	out->hdr_rma_iov_key = rtw_hdr->rma_iov[0].key;

	efa_proto_ep_record_tx_op_completed(ctx.ep, req_pke);
	req_pke->handle_pke(req_pke);

	out->ope_list_after_completions = efa_test_proto_ope_list_count(ctx.ep);
	out->cq_read_after_completions =
		efa_test_cq_read_staged_data_entry(cq, &cq_entry);

	efa_proto_txe_release(txe);
out:
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

int efa_test_longcts_read_nack_req_completes_txe_last(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain,
	struct efa_test_proto_read_nack_req_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	struct fi_cq_data_entry cq_entry;
	struct efa_proto_rtm_base_hdr *rtm_hdr;
	struct efa_proto_ctsdata_hdr *data_hdr;
	struct efa_proto_pke *req_pke, *data_pke;
	struct efa_proto_ope *txe;
	uint64_t pke_send_flags;
	struct fi_msg msg = {0};
	struct iovec iov;
	int err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup(ep, av, domain, 0, 0, 16, &ctx);
	if (err)
		return err;

	iov.iov_base = ctx.buf;
	iov.iov_len = ctx.len;
	msg.addr = ctx.peer_addr;
	msg.iov_count = 1;
	msg.msg_iov = &iov;

	txe = ofi_buf_alloc(ctx.ep->base_ep.txe_pool);
	if (!txe) {
		efa_test_proto_teardown_buf(&ctx);
		return -FI_ENOMEM;
	}
	efa_test_txe_construct(txe, ctx.ep, ctx.peer, &msg, ofi_op_msg,
			       &efa_proto_longcts, 0, 0);
	txe->fi_flags |= FI_COMPLETION;
	txe->internal_flags |= EFA_PROTO_OPE_READ_NACK;
	txe->req_pkt_type = EFA_PROTO_LONGCTS_MSGRTM_PKT;
	txe->proto = &efa_proto_longcts;

	out->ret = efa_proto_longcts_construct_req_pke(ctx.ep, txe,
							   &pke_send_flags);
	if (out->ret) {
		efa_proto_txe_release(txe);
		goto out;
	}

	out->pke_cnt = ctx.ep->send_pkt_entry_vec_size;
	if (out->pke_cnt != 1) {
		efa_test_proto_release_send_pkes(ctx.ep);
		efa_proto_txe_release(txe);
		err = -FI_EINVAL;
		goto out;
	}
	req_pke = ctx.ep->send_pkt_entry_vec[0];
	out->handler_set = req_pke->handle_pke ==
			   &efa_proto_longcts_handle_req_send_completion;
	out->payload_size = req_pke->payload_size;

	rtm_hdr = efa_proto_pke_get_rtm_base_hdr(req_pke);
	out->hdr_type = rtm_hdr->type;
	out->expected_hdr_type = EFA_PROTO_LONGCTS_MSGRTM_PKT;
	out->hdr_read_nack_flag = !!(rtm_hdr->flags & EFA_PROTO_REQ_READ_NACK);

	data_pke = efa_proto_pke_alloc(ctx.ep, ctx.ep->efa_tx_pkt_pool,
				     EFA_PROTO_PKE_FROM_EFA_TX_POOL);
	if (!data_pke) {
		efa_proto_pke_release_tx(req_pke);
		efa_proto_txe_release(txe);
		err = -FI_ENOMEM;
		goto out;
	}
	efa_proto_pke_set_ope(data_pke, txe);
	data_pke->peer = ctx.peer;
	data_hdr = efa_proto_pke_get_ctsdata_hdr(data_pke);
	data_hdr->type = EFA_PROTO_CTSDATA_PKT;
	data_hdr->seg_length = txe->total_len;

	efa_test_longcts_sender(txe)->bytes_sent = txe->total_len;
	txe->efa_outstanding_tx_ops = 1;
	efa_proto_longcts_handle_ctsdata_send_completion(data_pke);

	out->ope_list_after_ctsdata = efa_test_proto_ope_list_count(ctx.ep);
	out->cq_read_after_ctsdata =
		efa_test_cq_read_staged_data_entry(cq, &cq_entry);

	txe->efa_outstanding_tx_ops = 0;
	req_pke->handle_pke(req_pke);

	out->ope_list_after_req = efa_test_proto_ope_list_count(ctx.ep);
	memset(&cq_entry, 0, sizeof(cq_entry));
	out->cq_read_after_req =
		efa_test_cq_read_staged_data_entry(cq, &cq_entry);
	out->cq_entry_is_send = !!(cq_entry.flags & FI_SEND);

	if (out->ope_list_after_req)
		efa_proto_txe_release(txe);
out:
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

/* Post a read or write of the buffer set up by efa_test_proto_setup() */
static ssize_t efa_test_rma_post(struct fid_ep *ep,
				 struct efa_test_proto_ctx *ctx, bool read)
{
	if (read)
		return fi_read(ep, ctx->buf, ctx->len, fi_mr_desc(ctx->mr),
			       ctx->peer_addr, 0x10000, 0x1234, NULL);
	return fi_write(ep, ctx->buf, ctx->len, fi_mr_desc(ctx->mr),
			ctx->peer_addr, 0x10000, 0x1234, NULL);
}

/* Mark the peer's handshake received and progress the endpoint's queues */
static void efa_test_rma_deliver_handshake(struct fid_cq *cq,
					   struct efa_test_proto_ctx *ctx)
{
	struct efa_proto_cq *proto_cq;

	ctx->peer->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;
	proto_cq = container_of(cq, struct efa_proto_cq, efa_cq.util_cq.cq_fid);
	EFA_GENLOCK_LOCK(&proto_cq->progress_ep_list_lock,
			 efa_progress_ep_list_lock_sym);
	EFA_GENLOCK_LOCK(&ctx->ep->srx_lock, efa_srx_lock_sym);
	efa_proto_ep_progress_peers_and_queues(ctx->ep);
	EFA_GENLOCK_UNLOCK(&ctx->ep->srx_lock, efa_srx_lock_sym);
	EFA_GENLOCK_UNLOCK(&proto_cq->progress_ep_list_lock,
			   efa_progress_ep_list_lock_sym);
}

int efa_test_rma_chooses_protocol_after_handshake(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain, bool read,
	struct efa_test_proto_rma_handshake_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	bool saved_homogeneous_peers;
	struct efa_proto_iface *expected_proto;
	struct efa_proto_ope *txe;
	int err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup(ep, av, domain, 0, 0, 64, &ctx);
	if (err)
		return err;

	ctx.peer->flags &= ~EFA_PROTO_PEER_HANDSHAKE_RECEIVED;
	ctx.peer->extra_info[0] = 0;
	saved_homogeneous_peers = ctx.ep->homogeneous_peers;
	ctx.ep->homogeneous_peers = false;

	out->ret = efa_test_rma_post(ep, &ctx, read);
	if (out->ret)
		goto out;

	out->queued_cnt_before = ctx.ep->ope_queued_before_handshake_cnt;
	out->queued_before = !dlist_empty(&ctx.ep->ope_queued_list);
	if (!out->queued_before)
		goto out;
	txe = container_of(ctx.ep->ope_queued_list.next, struct efa_proto_ope,
			   queued_entry);
	out->proto_pending_before =
		txe->proto == &efa_proto_rma_pending;

	efa_test_rma_deliver_handshake(cq, &ctx);

	out->queued_cnt_after = ctx.ep->ope_queued_before_handshake_cnt;
	out->queued_list_empty_after = dlist_empty(&ctx.ep->ope_queued_list);
	expected_proto = read ? &efa_proto_short_rtr :
				&efa_proto_eager_write;
	out->proto_chosen = txe->proto == expected_proto;
	out->req_pkt_type = txe->req_pkt_type;
	out->expected_req_pkt_type = expected_proto->req_pkt_type;
out:
	ctx.ep->homogeneous_peers = saved_homogeneous_peers;
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

int efa_test_rma_long_after_handshake_clears_progress(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain, bool read,
	struct efa_test_proto_rma_long_handshake_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	struct efa_proto_ctsdata_send_progress *sender;
	struct efa_proto_recv_progress *receiver;
	bool saved_homogeneous_peers;
	struct efa_proto_cq *proto_cq;
	struct efa_proto_ope *txe;
	int err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup(ep, av, domain, 0, 0,
				   EFA_TEST_PROTO_LARGE_LEN, &ctx);
	if (err)
		return err;

	ctx.peer->flags &= ~EFA_PROTO_PEER_HANDSHAKE_RECEIVED;
	ctx.peer->extra_info[0] = 0;
	saved_homogeneous_peers = ctx.ep->homogeneous_peers;
	ctx.ep->homogeneous_peers = false;

	/* the free list is LIFO, so the RMA gets this slot and its bytes */
	txe = ofi_buf_alloc(ctx.ep->base_ep.txe_pool);
	if (!txe) {
		err = -FI_ENOMEM;
		goto out;
	}
	memset(txe, 0xa5, sizeof(union efa_proto_txe_slot));
	ofi_buf_free(txe);

	if (read)
		out->ret = fi_read(ep, ctx.buf, ctx.len, fi_mr_desc(ctx.mr),
				   ctx.peer_addr, 0x10000, 0x1234, NULL);
	else
		out->ret = fi_write(ep, ctx.buf, ctx.len, fi_mr_desc(ctx.mr),
				    ctx.peer_addr, 0x10000, 0x1234, NULL);
	if (out->ret)
		goto out;

	out->queued_before = !dlist_empty(&ctx.ep->ope_queued_list);
	if (!out->queued_before)
		goto out;
	txe = container_of(ctx.ep->ope_queued_list.next, struct efa_proto_ope,
			   queued_entry);

	ctx.peer->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;
	proto_cq = container_of(cq, struct efa_proto_cq, efa_cq.util_cq.cq_fid);
	EFA_GENLOCK_LOCK(&proto_cq->progress_ep_list_lock,
			 efa_progress_ep_list_lock_sym);
	EFA_GENLOCK_LOCK(&ctx.ep->srx_lock, efa_srx_lock_sym);
	efa_proto_ep_progress_peers_and_queues(ctx.ep);
	EFA_GENLOCK_UNLOCK(&ctx.ep->srx_lock, efa_srx_lock_sym);
	EFA_GENLOCK_UNLOCK(&proto_cq->progress_ep_list_lock,
			   efa_progress_ep_list_lock_sym);

	out->queued_list_empty_after = dlist_empty(&ctx.ep->ope_queued_list);
	if (read) {
		out->proto_chosen =
			txe->proto == &efa_proto_longcts_rtr;
		if (!out->proto_chosen)
			goto out;
		receiver = &((struct efa_proto_txe_rtr *) txe)->receiver;
		out->progress_cleared = !receiver->bytes_received &&
					!receiver->bytes_received_via_mulreq &&
					!receiver->bytes_copied &&
					!receiver->bytes_queued_blocking_copy &&
					!receiver->cuda_copy_method;
	} else {
		out->proto_chosen =
			txe->proto == &efa_proto_longcts_write;
		if (!out->proto_chosen)
			goto out;
		sender = &((struct efa_proto_txe_longcts_write *) txe)->sender;
		out->progress_cleared =
			!sender->window && !sender->bytes_acked &&
			sender->bytes_sent ==
				ctx.ep->send_pkt_entry_vec[0]->payload_size;
	}
out:
	ctx.ep->homogeneous_peers = saved_homogeneous_peers;
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

int efa_test_rma_device_read_after_handshake(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain,
	struct efa_test_proto_rma_device_read_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	bool saved_homogeneous_peers;
	struct efa_proto_ope *txe;
	uint8_t gen;
	char *after_rma;
	size_t i;
	int err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup(ep, av, domain, 1, 0, 64, &ctx);
	if (err)
		return err;

	ctx.peer->flags &= ~EFA_PROTO_PEER_HANDSHAKE_RECEIVED;
	saved_homogeneous_peers = ctx.ep->homogeneous_peers;
	ctx.ep->homogeneous_peers = false;

	/* the free list is LIFO, so the read gets this slot and its bytes */
	txe = ofi_buf_alloc(ctx.ep->base_ep.txe_pool);
	if (!txe) {
		err = -FI_ENOMEM;
		goto out;
	}
	gen = txe->gen;
	memset(txe, 0xa5, sizeof(union efa_proto_txe_slot));
	txe->gen = gen;
	ofi_buf_free(txe);

	out->ret = efa_test_rma_post(ep, &ctx, true);
	if (out->ret)
		goto out;

	out->queued_before = !dlist_empty(&ctx.ep->ope_queued_list);
	if (!out->queued_before)
		goto out;
	txe = container_of(ctx.ep->ope_queued_list.next, struct efa_proto_ope,
			   queued_entry);
	after_rma = (char *) txe + EFA_PROTO_TXE_RMA_END;
	out->after_rma_cleared = 1;
	for (i = 0; i < sizeof(struct efa_proto_recv_progress); i++)
		if (after_rma[i])
			out->after_rma_cleared = 0;

	efa_test_rma_deliver_handshake(cq, &ctx);

	out->queued_list_empty_after = dlist_empty(&ctx.ep->ope_queued_list);
	out->device_read = txe->proto == &efa_proto_device_read;
	if (out->device_read)
		out->no_local_read_pkt =
			!efa_proto_device_read_txe(txe)->local_read_pkt_entry;
out:
	ctx.ep->homogeneous_peers = saved_homogeneous_peers;
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

int efa_test_rma_choice_error_frees_txe(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	bool read, struct efa_test_proto_rma_choice_error_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	struct efa_hmem_info saved_cuda_info;
	int saved_p2p_opt;
	struct efa_proto_mr cuda_mr = {0};
	struct efa_proto_ope *txe, *next;
	struct fi_rma_iov rma_iov;
	struct fi_msg_rma msg = {0};
	struct iovec iov;
	void *desc;
	int err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup(ep, av, domain, 0, 0, 64, &ctx);
	if (err)
		return err;

	cuda_mr.efa_mr.iface = FI_HMEM_CUDA;
	desc = &cuda_mr.efa_mr;
	iov.iov_base = ctx.buf;
	iov.iov_len = ctx.len;
	rma_iov.addr = 0x10000;
	rma_iov.len = ctx.len;
	rma_iov.key = 0x1234;
	msg.msg_iov = &iov;
	msg.desc = &desc;
	msg.iov_count = 1;
	msg.addr = ctx.peer_addr;
	msg.rma_iov = &rma_iov;
	msg.rma_iov_count = 1;

	saved_cuda_info = g_efa_hmem_info[FI_HMEM_CUDA];
	saved_p2p_opt = ctx.ep->hmem_p2p_opt;
	g_efa_hmem_info[FI_HMEM_CUDA].p2p_supported_by_device = false;
	ctx.ep->hmem_p2p_opt = FI_HMEM_P2P_REQUIRED;

	/* the free list is LIFO, so a freed txe is the next one allocated */
	next = ofi_buf_alloc(ctx.ep->base_ep.txe_pool);
	if (!next) {
		err = -FI_ENOMEM;
		goto out;
	}
	ofi_buf_free(next);

	out->ret = read ? fi_readmsg(ep, &msg, 0) : fi_writemsg(ep, &msg, 0);
	out->expected_ret = -FI_ENOSYS;
	out->ope_list_after = efa_test_proto_ope_list_count(ctx.ep);

	txe = ofi_buf_alloc(ctx.ep->base_ep.txe_pool);
	out->slot_returned = txe == next;
	if (txe)
		ofi_buf_free(txe);
out:
	g_efa_hmem_info[FI_HMEM_CUDA] = saved_cuda_info;
	ctx.ep->hmem_p2p_opt = saved_p2p_opt;
	efa_test_proto_teardown_buf(&ctx);
	return err;
}

int efa_test_longread_write_read_nack_releases_rxe(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	const uintptr_t *wr_id,
	struct efa_test_proto_rtw_read_nack_result *out)
{
	struct efa_test_proto_ctx ctx = {0};
	struct efa_proto_longread_rtw_hdr *rtw_hdr;
	struct efa_proto_read_nack_hdr *nack_hdr;
	struct util_srx_ctx *srx_ctx;
	struct efa_proto_pke *rtw_pke, *nack_pke;
	struct fi_rma_iov *read_iov;
	struct efa_mr *target_mr;
	enum fi_hmem_iface iface;
	size_t rx_pkts_to_post;
	int hmem_p2p_opt;
	int err;

	memset(out, 0, sizeof(*out));

	err = efa_test_proto_setup_peer(ep, av, &ctx);
	if (err)
		return err;

	ctx.len = EFA_TEST_PROTO_LARGE_LEN;
	ctx.buf = calloc(1, ctx.len);
	if (!ctx.buf)
		return -FI_ENOMEM;
	err = fi_mr_reg(domain, ctx.buf, ctx.len, FI_REMOTE_WRITE, 0, 0, 0,
			&ctx.mr, NULL);
	if (err)
		goto out;

	target_mr = fi_mr_desc(ctx.mr);
	iface = target_mr->iface;
	hmem_p2p_opt = ctx.ep->hmem_p2p_opt;
	target_mr->iface = FI_HMEM_CUDA;
	ctx.ep->hmem_p2p_opt = FI_HMEM_P2P_DISABLED;

	rtw_pke = efa_proto_pke_alloc(ctx.ep, ctx.ep->efa_rx_pkt_pool,
				      EFA_PROTO_PKE_FROM_EFA_RX_POOL);
	if (!rtw_pke) {
		err = -FI_ENOMEM;
		goto restore;
	}
	rtw_pke->peer = ctx.peer;
	rtw_hdr = (struct efa_proto_longread_rtw_hdr *) rtw_pke->wiredata;
	rtw_hdr->hdr.type = EFA_PROTO_LONGREAD_RTW_PKT;
	rtw_hdr->hdr.version = EFA_PROTO_VERSION;
	rtw_hdr->hdr.flags = 0;
	rtw_hdr->hdr.rma_iov_count = 1;
	rtw_hdr->msg_length = ctx.len;
	rtw_hdr->send_id = 7;
	rtw_hdr->read_iov_count = 1;
	rtw_hdr->rma_iov[0].addr = (uint64_t) ctx.buf;
	rtw_hdr->rma_iov[0].len = ctx.len;
	rtw_hdr->rma_iov[0].key = fi_mr_key(ctx.mr);
	read_iov = (struct fi_rma_iov *) (rtw_pke->wiredata +
					  efa_proto_pke_get_req_hdr_size(rtw_pke));
	read_iov[0].addr = 0x1000;
	read_iov[0].len = ctx.len;
	read_iov[0].key = 0x1234;

	srx_ctx = efa_proto_ep_get_peer_srx_ctx(ctx.ep);
	rx_pkts_to_post = ctx.ep->efa_rx_pkts_to_post;

	ofi_genlock_lock(srx_ctx->lock);
	efa_proto_longread_write_handle_rtw_recv(rtw_pke);
	ofi_genlock_unlock(srx_ctx->lock);

	ctx.ep->efa_rx_pkts_to_post = rx_pkts_to_post;
	out->ope_list_after_nack_post = efa_test_proto_ope_list_count(ctx.ep);

	if (!*wr_id) {
		err = -FI_EINVAL;
		goto restore;
	}
	nack_pke = efa_proto_cq_get_pke_from_wr_id_solicited(*wr_id);
	nack_hdr = (struct efa_proto_read_nack_hdr *) nack_pke->wiredata;
	out->nack_is_read_nack = nack_hdr->type == EFA_PROTO_READ_NACK_PKT;
	out->nack_send_id = nack_hdr->send_id;

	ofi_genlock_lock(srx_ctx->lock);
	efa_proto_pke_handle_send_completion(nack_pke);
	ofi_genlock_unlock(srx_ctx->lock);

	out->ope_list_after_nack_send = efa_test_proto_ope_list_count(ctx.ep);

restore:
	target_mr->iface = iface;
	ctx.ep->hmem_p2p_opt = hmem_p2p_opt;
out:
	efa_test_proto_teardown_buf(&ctx);
	return err;
}
