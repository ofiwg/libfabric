/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef FI_XPU_DEVICE_EFA_WR_H
#define FI_XPU_DEVICE_EFA_WR_H

#include <rdma/fi_wr.h>
#include <rdma/fi_trigger.h>
#include "fi_ext_efa.h"

FI_XPU_FUNC size_t
efa_xpu_wr_tx_size(void)
{
	return sizeof(struct efa_io_tx_wqe_128);
}

FI_XPU_FUNC size_t
efa_xpu_wr_rx_size(size_t num_sge)
{
	return num_sge * sizeof(struct efa_io_rx_desc);
}

FI_XPU_FUNC struct efa_xpu_peer *
efa_xpu_wr_peer(fi_addr_t addr)
{
	return (struct efa_xpu_peer *) (uintptr_t) addr;
}

FI_XPU_FUNC int
efa_xpu_wr_set_sgl(struct efa_io_tx_buf_desc *bufs, struct efa_io_tx_meta_desc *md,
		   const struct iovec *iov, void **desc, size_t count,
		   size_t *total)
{
	size_t i;

	if (count && !iov)
		return -FI_EINVAL;

	for (i = 0; i < count; i++) {
		if (!desc || !desc[i])
			return -FI_EINVAL;
	}

	*total = 0;
	for (i = 0; i < count; i++) {
		efa_xpu_set_tx_buf(&bufs[i],
				   ((struct efa_xpu_desc *) desc[i])->lkey,
				   (uint64_t) (uintptr_t) iov[i].iov_base,
				   (uint32_t) iov[i].iov_len);
		*total += iov[i].iov_len;
	}
	md->length = (uint16_t) count;
	return 0;
}

FI_XPU_FUNC int
efa_xpu_wr_prepare_send(struct efa_io_tx_wqe_128 *wqe,
			const struct fi_op_msg *op)
{
	const struct fi_msg *msg = &op->msg;
	struct efa_io_tx_meta_desc *md = &wqe->meta;
	size_t i, len;

	if (!msg->addr)
		return -FI_EINVAL;

	if (msg->iov_count > EFA_IO_TX_DESC_NUM_BUFS)
		return -FI_EINVAL;

	efa_xpu_init_meta(md, EFA_IO_SEND, efa_xpu_wr_peer(msg->addr));

	if (op->flags & FI_REMOTE_CQ_DATA)
		efa_xpu_set_imm(md, msg->data);

	if (msg->iov_count && !msg->msg_iov)
		return -FI_EINVAL;
	for (i = 0, len = 0; i < msg->iov_count; i++)
		len += msg->msg_iov[i].iov_len;

	if (len == 0) {
		md->ctrl1 |= EFA_IO_TX_META_DESC_INLINE_MSG_MASK;
		md->length = 0;
		return 0;
	}

	if (op->flags & FI_INJECT)
		return -FI_EOPNOTSUPP;

	return efa_xpu_wr_set_sgl(wqe->data.sgl, md, msg->msg_iov, msg->desc,
				  msg->iov_count, &len);
}

FI_XPU_FUNC int
efa_xpu_wr_prepare_rdma_common(struct efa_io_tx_wqe_128 *wqe,
			       const struct fi_op_rma *op, uint32_t op_type)
{
	const struct fi_msg_rma *msg = &op->msg;
	struct efa_io_remote_mem_addr *remote = &wqe->data.rdma_req.remote_mem;

	if (msg->iov_count > EFA_IO_TX_DESC_NUM_RDMA_BUFS || !msg->addr ||
	    !msg->rma_iov || msg->rma_iov_count != 1)
		return -FI_EINVAL;

	efa_xpu_init_meta(&wqe->meta, op_type, efa_xpu_wr_peer(msg->addr));

	efa_xpu_set_remote(remote, (uint32_t) msg->rma_iov[0].key,
			   msg->rma_iov[0].addr, 0);
	return 0;
}

FI_XPU_FUNC int
efa_xpu_wr_prepare_rdma_sgl(struct efa_io_tx_wqe_128 *wqe,
			    const struct fi_msg_rma *msg)
{
	struct efa_io_rdma_req_128 *req = &wqe->data.rdma_req;
	size_t total;
	int ret;

	if (!msg->iov_count)
		return -FI_EINVAL;

	ret = efa_xpu_wr_set_sgl(req->local_mem, &wqe->meta, msg->msg_iov,
				 msg->desc, msg->iov_count, &total);
	if (ret)
		return ret;

	req->remote_mem.length = (uint32_t) total;
	return 0;
}

FI_XPU_FUNC int
efa_xpu_wr_prepare_read(struct efa_io_tx_wqe_128 *wqe,
			const struct fi_op_rma *op)
{
	int ret;

	ret = efa_xpu_wr_prepare_rdma_common(wqe, op, EFA_IO_RDMA_READ);
	if (ret)
		return ret;

	return efa_xpu_wr_prepare_rdma_sgl(wqe, &op->msg);
}

FI_XPU_FUNC int
efa_xpu_wr_prepare_write(struct efa_io_tx_wqe_128 *wqe,
			 const struct fi_op_rma *op)
{
	const struct fi_msg_rma *msg = &op->msg;
	struct efa_io_tx_meta_desc *md = &wqe->meta;
	size_t i, len = 0;
	int ret;

	ret = efa_xpu_wr_prepare_rdma_common(wqe, op, EFA_IO_RDMA_WRITE);
	if (ret)
		return ret;

	if (op->flags & FI_REMOTE_CQ_DATA)
		efa_xpu_set_imm(md, msg->data);

	if (op->flags & FI_EFA_WR_HIGH_PPS)
		md->ctrl3 = (uint8_t) ((md->ctrl3 &
					~EFA_IO_TX_META_DESC_PROCESSING_HINTS_MASK) |
				       EFA_IO_PROCESSING_HINT_BURST_PPS_SENSITIVE);

	if (msg->iov_count && !msg->msg_iov)
		return -FI_EINVAL;
	for (i = 0; i < msg->iov_count; i++)
		len += msg->msg_iov[i].iov_len;

	if (len && (op->flags & FI_INJECT))
		return -FI_EOPNOTSUPP;

	return efa_xpu_wr_prepare_rdma_sgl(wqe, msg);
}

FI_XPU_FUNC int
efa_xpu_wr_prepare_recv(struct efa_io_rx_desc *rqe, const struct fi_op_msg *op)
{
	const struct fi_msg *msg = &op->msg;
	size_t i;

	if (!msg->iov_count || !msg->msg_iov || !msg->desc)
		return -FI_EINVAL;

	/* TODO: support receives of more than one iov. */
	if (msg->iov_count > 1)
		return -FI_EOPNOTSUPP;

	for (i = 0; i < msg->iov_count; i++) {
		if (!msg->desc[i])
			return -FI_EINVAL;

		efa_xpu_set_rx_desc(&rqe[i],
				    (uint64_t) (uintptr_t) msg->msg_iov[i].iov_base,
				    msg->msg_iov[i].iov_len,
				    ((struct efa_xpu_desc *) msg->desc[i])->lkey,
				    0, i == 0, i == msg->iov_count - 1);
	}
	return 0;
}

FI_XPU_FUNC uint64_t
efa_xpu_wr_attr_flags(const struct fi_wr_attr *attr)
{
	switch (attr->op_type) {
	case FI_OP_RECV:
	case FI_OP_SEND:
		return attr->op.msg->flags;
	case FI_OP_READ:
	case FI_OP_WRITE:
		return attr->op.rma->flags;
	default:
		return 0;
	}
}

FI_XPU_FUNC int
efa_xpu_wr_prepare_one(const struct fi_wr_attr *attr, void *wr, size_t *wr_len)
{
	uint64_t flags;
	size_t len;
	int ret;

	if (attr->op_type == FI_OP_RECV)
		len = efa_xpu_wr_rx_size(attr->op.msg->msg.iov_count);
	else
		len = efa_xpu_wr_tx_size();

	if (!wr || *wr_len < len)
		return -FI_ETOOSMALL;

	memset(wr, 0, len);

	flags = efa_xpu_wr_attr_flags(attr);
	if ((flags & ~FI_EFA_WR_SUPPORTED_FLAGS) ||
	    ((flags & FI_EFA_WR_HIGH_PPS) && attr->op_type != FI_OP_WRITE))
		return -FI_EBADFLAGS;

	if (flags & FI_EFA_EXTENDED_MSG)
		return -FI_EOPNOTSUPP;

	switch (attr->op_type) {
	case FI_OP_RECV:
		ret = efa_xpu_wr_prepare_recv((struct efa_io_rx_desc *) wr,
					      attr->op.msg);
		break;
	case FI_OP_SEND:
		ret = efa_xpu_wr_prepare_send((struct efa_io_tx_wqe_128 *) wr,
					      attr->op.msg);
		break;
	case FI_OP_READ:
		ret = efa_xpu_wr_prepare_read((struct efa_io_tx_wqe_128 *) wr,
					      attr->op.rma);
		break;
	case FI_OP_WRITE:
		ret = efa_xpu_wr_prepare_write((struct efa_io_tx_wqe_128 *) wr,
					       attr->op.rma);
		break;
	default:
		return -FI_ENOSYS;
	}

	if (ret)
		return ret;

	*wr_len = len;
	return 0;
}

FI_XPU_FUNC int
efa_xpu_wr_prepare(void *ep, const struct fi_wr_attr *attr, void *wr,
		   size_t *wr_len, int scope)
{
	struct efa_xpu_ep *e = efa_xpu_ep_resolve(ep);
	struct efa_xpu_group g;
	int ret;

	if (!efa_xpu_ep_compat(e))
		return -FI_EOPNOTSUPP;

	if (!attr || !wr_len)
		return -FI_EINVAL;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	if (g.leader)
		ret = efa_xpu_wr_prepare_one(attr, wr, wr_len);

	return efa_xpu_group_leave(&g, ret);
}

FI_XPU_FUNC int
efa_xpu_wr_queue_tx(void *ep, const void *wr, void *context, int scope,
		    int sharing_mode)
{
	struct efa_xpu_ep *e = efa_xpu_ep_resolve(ep);
	const struct efa_io_tx_wqe_128 *prepared =
		(const struct efa_io_tx_wqe_128 *) wr;
	struct efa_xpu_group g;
	int ret;

	if (!efa_xpu_ep_compat(e))
		return -FI_EOPNOTSUPP;

	if (!wr)
		return -FI_EINVAL;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	if (g.leader) {
		struct efa_io_tx_wqe_128 wqe = *prepared;

		ret = efa_xpu_post_wqe(e, &wqe, context, FI_MORE,
				       sharing_mode);
	}

	return efa_xpu_group_leave(&g, ret);
}

FI_XPU_FUNC int
efa_xpu_wr_queue_recv(void *ep, const void *wr, void *context, int scope,
		      int sharing_mode)
{
	struct efa_xpu_ep *e = efa_xpu_ep_resolve(ep);
	const struct efa_io_rx_desc *prepared = (const struct efa_io_rx_desc *) wr;
	struct efa_xpu_group g;
	int ret;

	if (!efa_xpu_ep_compat(e))
		return -FI_EOPNOTSUPP;

	if (!wr)
		return -FI_EINVAL;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	if (g.leader) {
		if (!(prepared[0].lkey_ctrl & EFA_IO_RX_DESC_LAST_MASK))
			ret = -FI_EOPNOTSUPP;
		else
			ret = efa_xpu_post_rqe(e,
				(void *)(uintptr_t)(((uint64_t)prepared[0].buf_addr_hi << 32) |
						    prepared[0].buf_addr_lo),
				prepared[0].length,
				prepared[0].lkey_ctrl & EFA_IO_RX_DESC_LKEY_MASK,
				context, FI_MORE, sharing_mode);
	}

	return efa_xpu_group_leave(&g, ret);
}

FI_XPU_FUNC int
efa_xpu_wr_op_is_tx(enum fi_op_type op_type)
{
	return op_type == FI_OP_SEND || op_type == FI_OP_READ ||
	       op_type == FI_OP_WRITE;
}

FI_XPU_FUNC struct efa_io_tx_buf_desc *
efa_xpu_wr_local_buf(struct efa_io_tx_wqe_128 *wqe, enum fi_op_type op_type)
{
	if (op_type == FI_OP_SEND)
		return &wqe->data.sgl[0];

	return &wqe->data.rdma_req.local_mem[0];
}

FI_XPU_FUNC int
efa_xpu_wr_modify_addr(void *ep, void *wr, enum fi_op_type op_type,
		       const void *xpu_addr, int scope)
{
	struct efa_xpu_ep *e = efa_xpu_ep_resolve(ep);
	struct efa_xpu_group g;
	int ret;

	if (!efa_xpu_ep_compat(e))
		return -FI_EOPNOTSUPP;

	if (!efa_xpu_wr_op_is_tx(op_type))
		return 0;

	if (!xpu_addr)
		return -FI_EINVAL;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	if (g.leader) {
		struct efa_io_tx_wqe_128 *wqe = (struct efa_io_tx_wqe_128 *) wr;
		const struct efa_xpu_peer *p =
			(const struct efa_xpu_peer *) xpu_addr;

		wqe->meta.ah = p->ahn;
		wqe->meta.dest_qp_num = p->remote_qpn;
		wqe->meta.qkey = p->remote_qkey;
	}

	return efa_xpu_group_leave(&g, ret);
}

FI_XPU_FUNC int
efa_xpu_wr_modify_iov(void *ep, void *wr, enum fi_op_type op_type,
		      const struct iovec *iov, const void *desc, size_t count,
		      int scope)
{
	struct efa_xpu_ep *e = efa_xpu_ep_resolve(ep);
	const struct efa_xpu_desc *d = (const struct efa_xpu_desc *) desc;
	struct efa_xpu_group g;
	int ret;

	if (!efa_xpu_ep_compat(e))
		return -FI_EOPNOTSUPP;

	if (op_type == FI_OP_RECV && count > 1)
		return -FI_EOPNOTSUPP;
	if (!count)
		return -FI_EINVAL;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	if (g.leader) {
		if (efa_xpu_wr_op_is_tx(op_type)) {
			struct efa_io_tx_wqe_128 *wqe = (struct efa_io_tx_wqe_128 *) wr;
			if (wqe->meta.ctrl1 &
			    EFA_IO_TX_META_DESC_INLINE_MSG_MASK) {
				ret = -FI_EOPNOTSUPP;
			} else {
				struct efa_io_tx_buf_desc *bufs =
					efa_xpu_wr_local_buf(wqe, op_type);
				size_t i, total = 0;

				for (i = 0; i < count; i++) {
					efa_xpu_set_tx_buf(
						&bufs[i], d[i].lkey,
						(uint64_t) (uintptr_t) iov[i].iov_base,
						(uint32_t) iov[i].iov_len);
					total += iov[i].iov_len;
				}
				wqe->meta.length = (uint16_t) count;

				if (op_type != FI_OP_SEND)
					wqe->data.rdma_req.remote_mem.length =
						(uint32_t) total;
			}
		} else {
			efa_xpu_set_rx_desc((struct efa_io_rx_desc *) wr,
					    (uint64_t) (uintptr_t)
						    iov[0].iov_base,
					    iov[0].iov_len, d[0].lkey, 0, 1, 1);
		}
	}

	return efa_xpu_group_leave(&g, ret);
}

FI_XPU_FUNC int
efa_xpu_wr_modify_rma_iov(void *ep, void *wr, enum fi_op_type op_type,
			  const struct fi_rma_iov *rma_iov, size_t count,
			  int scope)
{
	struct efa_xpu_ep *e = efa_xpu_ep_resolve(ep);
	struct efa_xpu_group g;
	int ret;

	if (!efa_xpu_ep_compat(e))
		return -FI_EOPNOTSUPP;

	/* Only an rma request has a remote buffer. */
	if (op_type != FI_OP_READ && op_type != FI_OP_WRITE)
		return -FI_EINVAL;

	if (count != EFA_IO_TX_DESC_NUM_RDMA_BUFS)
		return -FI_EINVAL;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	if (g.leader) {
		struct efa_io_tx_wqe_128 *wqe = (struct efa_io_tx_wqe_128 *) wr;
		struct efa_io_remote_mem_addr *rm =
			&wqe->data.rdma_req.remote_mem;

		if (rma_iov[0].len != rm->length)
			ret = -FI_EINVAL;
		else
			efa_xpu_set_remote(rm, (uint32_t) rma_iov[0].key,
					   rma_iov[0].addr, rm->length);
	}

	return efa_xpu_group_leave(&g, ret);
}

FI_XPU_FUNC int
efa_xpu_wr_modify_data(void *ep, void *wr, enum fi_op_type op_type,
		       uint64_t data, int scope)
{
	struct efa_xpu_ep *e = efa_xpu_ep_resolve(ep);
	struct efa_xpu_group g;
	int ret;

	if (!efa_xpu_ep_compat(e))
		return -FI_EOPNOTSUPP;

	/* Only a transmit request carries remote CQ data. */
	if (!efa_xpu_wr_op_is_tx(op_type))
		return -FI_EINVAL;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	if (g.leader) {
		struct efa_io_tx_wqe_128 *wqe = (struct efa_io_tx_wqe_128 *) wr;

		if (!(wqe->meta.ctrl1 & EFA_IO_TX_META_DESC_HAS_IMM_MASK))
			ret = -FI_EINVAL;
		else
			efa_xpu_set_imm(&wqe->meta, data);
	}

	return efa_xpu_group_leave(&g, ret);
}

FI_XPU_FUNC int
efa_xpu_wr_modify_flags(void *ep, void *wr, enum fi_op_type op_type,
			uint64_t flags, int scope)
{
	struct efa_xpu_ep *e = efa_xpu_ep_resolve(ep);
	struct efa_xpu_group g;
	int ret;

	if (!efa_xpu_ep_compat(e))
		return -FI_EOPNOTSUPP;

	if (flags & ~FI_EFA_WR_SUPPORTED_FLAGS)
		return -FI_EBADFLAGS;

	if (flags & FI_EFA_EXTENDED_MSG)
		return -FI_EOPNOTSUPP;

	/* A receive descriptor carries none of these. */
	if (!efa_xpu_wr_op_is_tx(op_type))
		return 0;

	if ((flags & FI_EFA_WR_HIGH_PPS) && op_type != FI_OP_WRITE)
		return -FI_EINVAL;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	if (g.leader) {
		struct efa_io_tx_wqe_128 *wqe = (struct efa_io_tx_wqe_128 *) wr;
		int has_imm = !!(wqe->meta.ctrl1 &
				 EFA_IO_TX_META_DESC_HAS_IMM_MASK);

		int inlined = !!(wqe->meta.ctrl1 &
				 EFA_IO_TX_META_DESC_INLINE_MSG_MASK);

		if (!!(flags & FI_REMOTE_CQ_DATA) != has_imm) {
			ret = -FI_EINVAL;
		} else if ((flags & FI_INJECT) && !inlined) {
			/* Inline data cannot be added to a formatted request. */
			ret = -FI_EINVAL;
		} else {
			/* The message rate hint is set or cleared, as on the host. */
			wqe->meta.ctrl3 &=
				(uint8_t) ~EFA_IO_TX_META_DESC_PROCESSING_HINTS_MASK;
			if (flags & FI_EFA_WR_HIGH_PPS)
				wqe->meta.ctrl3 |=
					EFA_IO_PROCESSING_HINT_BURST_PPS_SENSITIVE;
		}
	}

	return efa_xpu_group_leave(&g, ret);
}

#endif /* FI_XPU_DEVICE_EFA_WR_H */
