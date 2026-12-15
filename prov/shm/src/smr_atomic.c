/*
 * Copyright (c) Intel Corporation. All rights reserved
 *
 * This software is available to you under a choice of one of two
 * licenses.  You may choose to be licensed under the terms of the GNU
 * General Public License (GPL) Version 2, available from the file
 * COPYING in the main directory of this source tree, or the
 * BSD license below:
 *
 *     Redistribution and use in source and binary forms, with or
 *     without modification, are permitted provided that the following
 *     conditions are met:
 *
 *      - Redistributions of source code must retain the above
 *        copyright notice, this list of conditions and the following
 *        disclaimer.
 *
 *      - Redistributions in binary form must reproduce the above
 *        copyright notice, this list of conditions and the following
 *        disclaimer in the documentation and/or other materials
 *        provided with the distribution.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
 * BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
 * ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
 * CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "smr.h"
#include "ofi_atomic.h"

static void smr_format_rma_ioc(struct smr_cmd *cmd,
			       const struct fi_rma_ioc *rma_ioc,
			       size_t ioc_count)
{
	cmd->rma.rma_count = ioc_count;
	memcpy(cmd->rma.rma_ioc, rma_ioc, sizeof(*rma_ioc) * ioc_count);
}

static void smr_generic_atomic_format(struct smr_cmd *cmd, uint8_t datatype,
				      uint8_t atomic_op)
{
	cmd->hdr.datatype = datatype;
	cmd->hdr.atomic_op = atomic_op;
}

static inline int smr_atomic_check_supported(enum fi_datatype datatype,
					      enum fi_op op, uint64_t flags)
{
	if (datatype == FI_INT128 || datatype == FI_UINT128) {
		FI_WARN(&smr_prov, FI_LOG_EP_CTRL, "128-bit datatypes not supported\n");
		return -FI_EOPNOTSUPP;
	}

	return ofi_atomic_valid(&smr_prov, datatype, op, flags);
}

static inline int smr_atomic_get_target_len(const struct fi_rma_ioc *rma_ioc,
			  size_t rma_count, size_t datatype_size, uint32_t op, size_t *target_len)
{
	size_t max_count;
	size_t max_size;
	size_t total_count;
	size_t i;

	max_size = op == ofi_op_atomic_compare ? SIZE_MAX / 2 : SIZE_MAX;
	max_count = max_size / datatype_size;
	if (OFI_LIKELY(rma_count == 1)) {
		total_count = rma_ioc[0].count;
		if (OFI_UNLIKELY(total_count > max_count))
			return -FI_EMSGSIZE;
	} else {
		total_count = 0;
		for (i = 0; i < rma_count; i++) {
			if (OFI_UNLIKELY(rma_ioc[i].count > max_count - total_count))
				return -FI_EMSGSIZE;
			total_count += rma_ioc[i].count;
		}
	}

	*target_len = total_count * datatype_size;
	return FI_SUCCESS;
}

static int smr_do_atomic_inline(
			struct smr_ep *ep, int64_t tx_id, int64_t rx_id,
			uint32_t op, uint64_t op_flags, uint8_t datatype,
			uint8_t atomic_op, struct ofi_mr **desc,
			const struct iovec *iov, size_t iov_count,
			struct ofi_mr **res_desc, const struct iovec *resultv,
			size_t result_count, struct ofi_mr **comp_desc,
			const struct iovec *compv, size_t comp_count,
			size_t size, void *context, uint8_t smr_flags,
			struct smr_cmd *cmd)
{
	struct smr_pend_entry *pend = NULL;
	ssize_t copied;

	if (smr_flags & SMR_RETURN_CMD) {
		pend = ofi_buf_alloc(ep->pend_pool);
		if (!pend)
			return -FI_ENOMEM;
	}

	smr_generic_format(cmd, tx_id, rx_id, op, 0, 0, smr_flags);
	smr_generic_atomic_format(cmd, datatype, atomic_op);
	cmd->hdr.proto = smr_proto_inline;
	cmd->hdr.size = size;

	if (atomic_op != FI_ATOMIC_READ) {
		copied = ofi_copy_from_mr_iov(cmd->data.msg, size, desc, iov,
					      iov_count, 0);
		if (copied != (ssize_t) size) {
			if (pend)
				ofi_buf_free(pend);
			return copied < 0 ? (int) copied : -FI_ETRUNC;
		}
	}
	if (op == ofi_op_atomic_compare) {
		copied = ofi_copy_from_mr_iov(cmd->data.msg + size, size,
					      comp_desc, compv, comp_count, 0);
		if (copied != (ssize_t) size) {
			if (pend)
				ofi_buf_free(pend);
			return copied < 0 ? (int) copied : -FI_ETRUNC;
		}
	}

	if (pend) {
		cmd->hdr.tx_ctx = (uintptr_t) pend;
		smr_format_tx_pend(pend, cmd, context, res_desc, resultv,
				   result_count, op_flags);
	} else {
		cmd->hdr.tx_ctx = 0;
	}
	return FI_SUCCESS;
}

static void smr_format_inject_atomic(
			struct smr_cmd *cmd, struct ofi_mr **desc,
			const struct iovec *iov, size_t count,
			const struct iovec *resultv, size_t result_count,
			struct ofi_mr **comp_desc, const struct iovec *compv,
			size_t comp_count, size_t target_len,
			struct smr_inject_buf *tx_buf)
{
	size_t comp_size;

	cmd->hdr.proto = smr_proto_inject;
	switch (cmd->hdr.op) {
	case ofi_op_atomic:
		cmd->hdr.size = ofi_copy_from_mr_iov(
					tx_buf->data, SMR_INJECT_SIZE, desc,
					iov, count, 0);
		break;
	case ofi_op_atomic_fetch:
		if (cmd->hdr.atomic_op == FI_ATOMIC_READ)
			cmd->hdr.size = target_len;
		else
			cmd->hdr.size = ofi_copy_from_mr_iov(
						tx_buf->data, SMR_INJECT_SIZE,
						desc, iov, count, 0);
		break;
	case ofi_op_atomic_compare:
		cmd->hdr.size = ofi_copy_from_mr_iov(tx_buf->buf,
						     SMR_COMP_INJECT_SIZE,
						     desc, iov, count, 0);
		comp_size = ofi_copy_from_mr_iov(
					tx_buf->comp, SMR_COMP_INJECT_SIZE,
					comp_desc, compv, comp_count, 0);
		if (comp_size != cmd->hdr.size)
			FI_WARN(&smr_prov, FI_LOG_EP_CTRL,
				"atomic and compare buffer size mismatch\n");
		break;
	default:
		assert(0);
		break;
	}
}

static int smr_do_atomic_inject(
			struct smr_ep *ep, struct smr_region *peer_smr,
			int64_t tx_id, int64_t rx_id, uint32_t op,
			uint64_t op_flags, uint8_t datatype, uint8_t atomic_op,
			struct ofi_mr **desc, const struct iovec *iov,
			size_t iov_count, struct ofi_mr **res_desc,
			const struct iovec *resultv, size_t result_count,
			struct ofi_mr **comp_desc, const struct iovec *compv,
			size_t comp_count, size_t total_len, void *context,
			uint8_t smr_flags, struct smr_cmd *cmd)
{
	struct smr_pend_entry *pend;
	struct smr_inject_buf *tx_buf;

	if (smr_flags & SMR_RETURN_CMD) {
		tx_buf = smr_get_inject_buf(ep->region);
		cmd->hdr.proto_data = smr_get_offset(ep->region, tx_buf);
	} else {
		tx_buf = smr_get_inject_buf(peer_smr);
		cmd->hdr.proto_data = smr_get_offset(peer_smr, tx_buf);
	}
	if (!tx_buf) {
		FI_DBG(&smr_prov, FI_LOG_EP_DATA,
		       "No inject buffers available, cannot send inject "
		       "message\n");
		return -FI_EAGAIN;
	}

	smr_generic_format(cmd, tx_id, rx_id, op, 0, 0, smr_flags);
	smr_generic_atomic_format(cmd, datatype, atomic_op);
	smr_format_inject_atomic(cmd, desc, iov, iov_count, resultv,
				 result_count, comp_desc, compv, comp_count,
				 total_len, tx_buf);

	if (smr_flags & SMR_RETURN_CMD) {
		pend = ofi_buf_alloc(ep->pend_pool);
		assert(pend);
		cmd->hdr.tx_ctx = (uintptr_t) pend;
		smr_format_tx_pend(pend, cmd, context, res_desc, resultv,
				   result_count, op_flags);
	} else {
		cmd->hdr.tx_ctx = 0;
	}

	return FI_SUCCESS;
}

static ssize_t smr_copy_atomic_tx_sar(struct smr_ep *ep,
				      struct smr_pend_entry *pend)
{
	struct smr_atomic_pend *apend =
		container_of(pend, struct smr_atomic_pend, pend);
	struct smr_cmd *cmd = pend->cmd;
	struct smr_sar_buf *sar_buf;
	size_t chunk_cap, len;
	ssize_t copied;

	assert(pend->sar_copy_fn == &smr_copy_atomic_tx_sar);

	sar_buf = smr_freestack_get_entry_from_index(smr_sar_pool(ep->region),
						     cmd->data.sar[0]);
	if (pend->bytes_done < apend->tx_bytes_done) {
		len = apend->tx_bytes_done - pend->bytes_done;
		copied = ofi_copy_to_mr_iov(pend->mr, pend->iov,
					    pend->iov_count, pend->bytes_done,
					    sar_buf->buf, len);
		if (copied != (ssize_t) len)
			return copied < 0 ? copied : -FI_ETRUNC;
		pend->bytes_done = apend->tx_bytes_done;
	}

	if (apend->tx_bytes_done == cmd->hdr.size)
		return FI_SUCCESS;

	chunk_cap = (cmd->hdr.op == ofi_op_atomic_compare) ?
		    SMR_SAR_SIZE / 2 : SMR_SAR_SIZE;
	len = MIN(cmd->hdr.size - apend->tx_bytes_done, chunk_cap);

	if (cmd->hdr.atomic_op != FI_ATOMIC_READ) {
		copied = ofi_copy_from_mr_iov(sar_buf->buf, len, apend->src_mr,
					      apend->src_iov,
					      apend->src_iov_count,
					      apend->tx_bytes_done);
		if (copied != (ssize_t) len)
			return copied < 0 ? copied : -FI_ETRUNC;
	}
	if (cmd->hdr.op == ofi_op_atomic_compare) {
		copied = ofi_copy_from_mr_iov(sar_buf->buf + SMR_SAR_SIZE / 2,
					      len, apend->comp_mr,
					      apend->comp_iov,
					      apend->comp_iov_count,
					      apend->tx_bytes_done);
		if (copied != (ssize_t) len)
			return copied < 0 ? copied : -FI_ETRUNC;
	}

	apend->tx_bytes_done += len;
	if (cmd->hdr.op == ofi_op_atomic)
		pend->bytes_done = apend->tx_bytes_done;

	return FI_SUCCESS;
}

static int smr_do_atomic_sar(
			struct smr_ep *ep, int64_t tx_id, int64_t rx_id,
			uint32_t op, uint64_t op_flags, uint8_t datatype,
			uint8_t atomic_op, struct ofi_mr **desc,
			const struct iovec *iov, size_t iov_count,
			struct ofi_mr **res_desc, const struct iovec *resultv,
			size_t result_count, struct ofi_mr **comp_desc,
			const struct iovec *compv, size_t comp_count,
			size_t size, void *context, uint8_t smr_flags,
			struct smr_cmd *cmd)
{
	struct smr_atomic_pend *apend;
	struct smr_pend_entry *pend;
	ssize_t ret;

	if (smr_peer_data(ep->region)[tx_id].sar_status ||
	    smr_freestack_isempty(smr_sar_pool(ep->region)))
		return -FI_EAGAIN;

	apend = ofi_buf_alloc(ep->atomic_pend_pool);
	if (!apend)
		return -FI_ENOMEM;
	pend = &apend->pend;

	smr_generic_format(cmd, tx_id, rx_id, op, 0, 0, smr_flags);
	smr_generic_atomic_format(cmd, datatype, atomic_op);
	cmd->hdr.proto = smr_proto_sar;
	cmd->hdr.size = size;
	cmd->hdr.tx_ctx = (uintptr_t) pend;
	cmd->data.buf_batch_size = 1;
	cmd->data.sar[0] = smr_freestack_pop_by_index(smr_sar_pool(ep->region));

	smr_format_tx_pend(pend, cmd, context, res_desc, resultv,
			   result_count, op_flags);
	apend->tx_bytes_done = 0;
	pend->sar_copy_fn = &smr_copy_atomic_tx_sar;

	memcpy(apend->src_iov, iov, sizeof(*iov) * iov_count);
	apend->src_iov_count = iov_count;
	if (desc)
		memcpy(apend->src_mr, desc, sizeof(*desc) * iov_count);
	else
		memset(apend->src_mr, 0, sizeof(*desc) * iov_count);

	memcpy(apend->comp_iov, compv, sizeof(*compv) * comp_count);
	apend->comp_iov_count = comp_count;
	if (comp_desc)
		memcpy(apend->comp_mr, comp_desc,
		       sizeof(*comp_desc) * comp_count);
	else
		memset(apend->comp_mr, 0, sizeof(*comp_desc) * comp_count);

	ret = smr_copy_atomic_tx_sar(ep, pend);
	if (ret) {
		smr_return_sar_buf_by_index(ep->region, cmd->data.sar[0]);
		ofi_buf_free(pend);
		return (int) ret;
	}

	smr_peer_data(ep->region)[tx_id].sar_status = SMR_SAR_READY;
	return FI_SUCCESS;
}

static int smr_select_atomic_proto(uint32_t op, uint64_t total_len,
				   uint64_t op_flags, uint8_t *smr_flags)
{
	*smr_flags = 0;
	assert(!(op_flags & FI_REMOTE_CQ_DATA));
	if (op == ofi_op_atomic_compare || op == ofi_op_atomic_fetch ||
	    (op_flags & FI_DELIVERY_COMPLETE) || total_len > SMR_INJECT_SIZE)
		*smr_flags |= SMR_RETURN_CMD;

	if (total_len <= SMR_MSG_DATA_LEN)
		return smr_proto_inline;
	if (total_len <= SMR_INJECT_SIZE)
		return smr_proto_inject;
	return smr_proto_sar;
}

static ssize_t smr_generic_atomic(
			struct smr_ep *ep, const struct fi_ioc *ioc,
			void **desc, size_t count,
			const struct fi_ioc *compare_ioc, void **compare_desc,
			size_t compare_count, struct fi_ioc *result_ioc,
			void **result_desc, size_t result_count,
			fi_addr_t addr, const struct fi_rma_ioc *rma_ioc,
			size_t rma_count, enum fi_datatype datatype,
			enum fi_op atomic_op, void *context, uint32_t op,
			uint64_t op_flags)
{
	struct smr_cmd *ce, *cmd;
	struct smr_region *peer_smr;
	struct iovec iov[SMR_IOV_LIMIT];
	struct iovec compare_iov[SMR_IOV_LIMIT];
	struct iovec result_iov[SMR_IOV_LIMIT];
	int64_t tx_id, rx_id, pos;
	int proto;
	ssize_t ret;
	size_t size, total_len;
	size_t datatype_size;
	uint64_t atomic_flags;
	uint8_t smr_flags;

	assert(count <= SMR_IOV_LIMIT);
	assert(result_count <= SMR_IOV_LIMIT);
	assert(compare_count <= SMR_IOV_LIMIT);
	assert(rma_count <= SMR_IOV_LIMIT);

	if (op == ofi_op_atomic_fetch)
		atomic_flags = FI_FETCH_ATOMIC;
	else if (op == ofi_op_atomic_compare)
		atomic_flags = FI_COMPARE_ATOMIC;
	else
		atomic_flags = 0;

	ret = smr_atomic_check_supported(datatype, atomic_op, atomic_flags);
	if (ret) {
		FI_WARN(&smr_prov, FI_LOG_EP_CTRL,
			"atomic operation not supported for datatype %d and "
			"op %d\n", datatype, atomic_op);
		return ret;
	}

	datatype_size = ofi_datatype_size(datatype);
	ret = smr_atomic_get_target_len(rma_ioc, rma_count, datatype_size, op,
					&size);
	if (ret)
		return ret;

	/*
	 * SAR reads the user buffers after posting, so FI_INJECT cannot
	 * be honored beyond the inject buffer size.
	 */
	if ((op_flags & FI_INJECT) &&
	    (op == ofi_op_atomic_compare ? size * 2 : size) > SMR_INJECT_SIZE)
		return -FI_EMSGSIZE;

	tx_id = smr_verify_peer(ep, addr);
	if (tx_id < 0)
		return -FI_EAGAIN;

	rx_id = smr_peer_data(ep->region)[tx_id].id;
	peer_smr = smr_peer_region(ep, tx_id);

	ofi_genlock_lock(&ep->util_ep.lock);
	if (smr_peer_data(ep->region)[tx_id].sar_status) {
		ret = -FI_EAGAIN;
		goto unlock;
	}

	ret = smr_cmd_queue_next(smr_cmd_queue(peer_smr), &ce, &pos);
	if (ret == -FI_ENOENT) {
		ret = -FI_EAGAIN;
		goto unlock;
	}

	total_len = size;
	switch (op) {
	case ofi_op_atomic_compare:
		assert(compare_ioc);
		ofi_ioc_to_iov(compare_ioc, compare_iov, compare_count,
			       datatype_size);
		total_len *= 2;
		/* fall through */
	case ofi_op_atomic_fetch:
		assert(result_ioc);
		ofi_ioc_to_iov(result_ioc, result_iov, result_count,
			       datatype_size);
		/* fall through */
	case ofi_op_atomic:
		if (atomic_op != FI_ATOMIC_READ) {
			assert(ioc);
			ofi_ioc_to_iov(ioc, iov, count, datatype_size);
		} else {
			count = 0;
		}
		break;
	default:
		assert(0);
		break;
	}

	proto = smr_select_atomic_proto(op, total_len, op_flags, &smr_flags);
	if (smr_flags & SMR_RETURN_CMD) {
		if (smr_freestack_isempty(smr_cmd_stack(ep->region))) {
			smr_cmd_queue_discard(ce, pos);
			ret = -FI_EAGAIN;
			goto unlock;
		}

		cmd = smr_freestack_pop(smr_cmd_stack(ep->region));
		assert(cmd);
		ce->hdr.smr_flags = smr_flags;
		ce->hdr.entry = smr_local_to_peer(ep, peer_smr, tx_id, rx_id,
						  (uintptr_t) cmd);
	} else {
		cmd = ce;
	}

	if (proto == smr_proto_inline) {
		ret = smr_do_atomic_inline(ep, tx_id, rx_id, op, op_flags,
					   datatype, atomic_op,
					   (struct ofi_mr **) desc, iov, count,
					   (struct ofi_mr **) result_desc,
					   result_iov, result_count,
					   (struct ofi_mr **) compare_desc,
					   compare_iov, compare_count, size,
					   context, smr_flags, cmd);
	} else if (proto == smr_proto_inject) {
		ret = smr_do_atomic_inject(ep, peer_smr, tx_id, rx_id, op,
					   op_flags, datatype, atomic_op,
					   (struct ofi_mr **) desc, iov, count,
					   (struct ofi_mr **) result_desc,
					   result_iov, result_count,
					   (struct ofi_mr **) compare_desc,
					   compare_iov, compare_count,
					   total_len, context, smr_flags, cmd);
	} else {
		ret = smr_do_atomic_sar(ep, tx_id, rx_id, op, op_flags,
					datatype, atomic_op,
					(struct ofi_mr **) desc, iov, count,
					(struct ofi_mr **) result_desc,
					result_iov, result_count,
					(struct ofi_mr **) compare_desc,
					compare_iov, compare_count, size,
					context, smr_flags, cmd);
	}
	if (ret) {
		if (smr_flags & SMR_RETURN_CMD)
			smr_freestack_push(smr_cmd_stack(ep->region), cmd);
		smr_cmd_queue_discard(ce, pos);
		goto unlock;
	}

	smr_format_rma_ioc(cmd, rma_ioc, rma_count);
	smr_cmd_queue_commit(ce, pos);

	if (smr_flags & SMR_RETURN_CMD)
		goto unlock;

	ret = smr_complete_tx(ep, context, op, op_flags);
	if (ret)
		FI_WARN(&smr_prov, FI_LOG_EP_CTRL,
			"unable to process tx completion\n");

unlock:
	ofi_genlock_unlock(&ep->util_ep.lock);
	return ret;
}

static ssize_t smr_atomic_writemsg(struct fid_ep *ep_fid,
				   const struct fi_msg_atomic *msg,
				   uint64_t flags)
{
	struct smr_ep *ep;

	ep = container_of(ep_fid, struct smr_ep, util_ep.ep_fid.fid);

	return smr_generic_atomic(ep, msg->msg_iov, msg->desc, msg->iov_count,
				  NULL, NULL, 0, NULL, NULL, 0, msg->addr,
				  msg->rma_iov, msg->rma_iov_count,
				  msg->datatype, msg->op, msg->context,
				  ofi_op_atomic,
				  flags | ep->util_ep.tx_msg_flags);
}

static ssize_t smr_atomic_writev(
			struct fid_ep *ep_fid, const struct fi_ioc *iov,
			void **desc, size_t count, fi_addr_t dest_addr,
			uint64_t addr, uint64_t key, enum fi_datatype datatype,
			enum fi_op op, void *context)
{
	struct smr_ep *ep;
	struct fi_rma_ioc rma_iov;

	ep = container_of(ep_fid, struct smr_ep, util_ep.ep_fid.fid);

	rma_iov.addr = addr;
	rma_iov.count = ofi_total_ioc_cnt(iov, count);
	rma_iov.key = key;

	return smr_generic_atomic(ep, iov, desc, count, NULL, NULL, 0, NULL,
				  NULL, 0, dest_addr, &rma_iov, 1, datatype,
				  op, context, ofi_op_atomic,
				  smr_ep_tx_flags(ep));
}

static ssize_t smr_atomic_write(
			struct fid_ep *ep_fid, const void *buf, size_t count,
			void *desc, fi_addr_t dest_addr, uint64_t addr,
			uint64_t key, enum fi_datatype datatype, enum fi_op op,
			void *context)
{
	struct smr_ep *ep;
	struct fi_ioc iov;
	struct fi_rma_ioc rma_iov;

	ep = container_of(ep_fid, struct smr_ep, util_ep.ep_fid.fid);

	iov.addr = (void *) buf;
	iov.count = count;

	rma_iov.addr = addr;
	rma_iov.count = count;
	rma_iov.key = key;

	return smr_generic_atomic(ep, &iov, &desc, 1, NULL, NULL, 0, NULL, NULL,
				  0, dest_addr, &rma_iov, 1, datatype, op,
				  context, ofi_op_atomic, smr_ep_tx_flags(ep));
}

static ssize_t smr_atomic_inject(
			struct fid_ep *ep_fid, const void *buf, size_t count,
			fi_addr_t dest_addr, uint64_t addr, uint64_t key,
			enum fi_datatype datatype, enum fi_op op)
{
	struct smr_cmd *ce;
	struct smr_ep *ep;
	struct smr_region *peer_smr;
	struct iovec iov;
	struct fi_rma_ioc rma_ioc;
	int64_t id, peer_id, pos;
	ssize_t ret;
	size_t max_count;
	size_t total_len;
	size_t datatype_size;

	ep = container_of(ep_fid, struct smr_ep, util_ep.ep_fid.fid);

	ret = smr_atomic_check_supported(datatype, op, 0);
	if (ret) {
		FI_WARN(&smr_prov, FI_LOG_EP_CTRL,
			"atomic operation not supported for datatype %d and "
			"op %d\n", datatype, op);
		return ret;
	}

	datatype_size = ofi_datatype_size(datatype);
	max_count = SMR_INJECT_SIZE / datatype_size;
	if (OFI_UNLIKELY(count > max_count))
		return -FI_EMSGSIZE;
	total_len = count * datatype_size;

	id = smr_verify_peer(ep, dest_addr);
	if (id < 0)
		return -FI_EAGAIN;

	peer_id = smr_peer_data(ep->region)[id].id;
	peer_smr = smr_peer_region(ep, id);

	ofi_genlock_lock(&ep->util_ep.lock);
	if (smr_peer_data(ep->region)[id].sar_status) {
		ret = -FI_EAGAIN;
		goto unlock;
	}

	ret = smr_cmd_queue_next(smr_cmd_queue(peer_smr), &ce, &pos);
	if (ret == -FI_ENOENT) {
		ret = -FI_EAGAIN;
		goto unlock;
	}

	iov.iov_base = (void *) buf;
	iov.iov_len = total_len;

	rma_ioc.addr = addr;
	rma_ioc.count = count;
	rma_ioc.key = key;

	if (total_len <= SMR_MSG_DATA_LEN) {
		ret = smr_do_atomic_inline(ep, id, peer_id, ofi_op_atomic, 0,
					   datatype, op, NULL, &iov, 1, NULL,
					   NULL, 0, NULL, NULL, 0, total_len,
					   NULL, 0, ce);
		if (ret) {
			smr_cmd_queue_discard(ce, pos);
			goto unlock;
		}
	} else {
		ret = smr_do_atomic_inject(ep, peer_smr, id, peer_id,
					   ofi_op_atomic, 0, datatype, op, NULL,
					   &iov, 1, NULL, NULL, 0, NULL, NULL,
					   0, total_len, NULL, 0, ce);
		if (ret) {
			smr_cmd_queue_discard(ce, pos);
			goto unlock;
		}
	}

	smr_format_rma_ioc(ce, &rma_ioc, 1);
	smr_cmd_queue_commit(ce, pos);
	ofi_ep_peer_tx_cntr_inc(&ep->util_ep, ofi_op_atomic);
unlock:
	ofi_genlock_unlock(&ep->util_ep.lock);
	return ret;
}

static ssize_t smr_atomic_readwritemsg(
			struct fid_ep *ep_fid, const struct fi_msg_atomic *msg,
			struct fi_ioc *resultv, void **result_desc,
			size_t result_count, uint64_t flags)
{
	struct smr_ep *ep;

	ep = container_of(ep_fid, struct smr_ep, util_ep.ep_fid.fid);

	return smr_generic_atomic(ep, msg->msg_iov, msg->desc, msg->iov_count,
				  NULL, NULL, 0, resultv, result_desc,
				  result_count, msg->addr,
				  msg->rma_iov, msg->rma_iov_count,
				  msg->datatype, msg->op, msg->context,
				  ofi_op_atomic_fetch,
				  flags | ep->util_ep.tx_msg_flags);
}

static ssize_t smr_atomic_readwritev(
			struct fid_ep *ep_fid, const struct fi_ioc *iov,
			void **desc, size_t count, struct fi_ioc *resultv,
			void **result_desc, size_t result_count,
			fi_addr_t dest_addr, uint64_t addr, uint64_t key,
			enum fi_datatype datatype, enum fi_op op, void *context)
{
	struct smr_ep *ep;
	struct fi_rma_ioc rma_iov;

	ep = container_of(ep_fid, struct smr_ep, util_ep.ep_fid.fid);

	rma_iov.addr = addr;
	rma_iov.count = op == FI_ATOMIC_READ ?
				ofi_total_ioc_cnt(resultv, result_count) : ofi_total_ioc_cnt(iov, count);
	rma_iov.key = key;

	return smr_generic_atomic(ep, iov, desc, count, NULL, NULL, 0, resultv,
				  result_desc, result_count, dest_addr,
				  &rma_iov, 1, datatype, op, context,
				  ofi_op_atomic_fetch, smr_ep_tx_flags(ep));
}

static ssize_t smr_atomic_readwrite(
			struct fid_ep *ep_fid, const void *buf, size_t count,
			void *desc, void *result, void *result_desc,
			fi_addr_t dest_addr, uint64_t addr, uint64_t key,
			enum fi_datatype datatype, enum fi_op op, void *context)
{
	struct smr_ep *ep;
	struct fi_ioc iov, resultv;
	struct fi_rma_ioc rma_iov;

	ep = container_of(ep_fid, struct smr_ep, util_ep.ep_fid.fid);

	iov.addr = (void *) buf;
	iov.count = count;

	resultv.addr = result;
	resultv.count = count;

	rma_iov.addr = addr;
	rma_iov.count = count;
	rma_iov.key = key;

	return smr_generic_atomic(ep, &iov, &desc, 1, NULL, NULL, 0, &resultv,
				  &result_desc, 1, dest_addr, &rma_iov, 1,
				  datatype, op, context, ofi_op_atomic_fetch,
				  smr_ep_tx_flags(ep));
}

static ssize_t smr_atomic_compwritemsg(
			struct fid_ep *ep_fid, const struct fi_msg_atomic *msg,
			const struct fi_ioc *comparev, void **compare_desc,
			size_t compare_count, struct fi_ioc *resultv,
			void **result_desc, size_t result_count, uint64_t flags)
{
	struct smr_ep *ep;

	ep = container_of(ep_fid, struct smr_ep, util_ep.ep_fid.fid);

	return smr_generic_atomic(ep, msg->msg_iov, msg->desc, msg->iov_count,
				  comparev, compare_desc, compare_count,
				  resultv, result_desc,
				  result_count, msg->addr,
				  msg->rma_iov, msg->rma_iov_count,
				  msg->datatype, msg->op, msg->context,
				  ofi_op_atomic_compare,
				  flags | ep->util_ep.tx_msg_flags);
}

static ssize_t smr_atomic_compwritev(
			struct fid_ep *ep_fid, const struct fi_ioc *iov,
			void **desc, size_t count,
			const struct fi_ioc *comparev, void **compare_desc,
			size_t compare_count, struct fi_ioc *resultv,
			void **result_desc, size_t result_count,
			fi_addr_t dest_addr, uint64_t addr, uint64_t key,
			enum fi_datatype datatype, enum fi_op op, void *context)
{
	struct smr_ep *ep;
	struct fi_rma_ioc rma_iov;

	ep = container_of(ep_fid, struct smr_ep, util_ep.ep_fid.fid);

	rma_iov.addr = addr;
	rma_iov.count = ofi_total_ioc_cnt(iov, count);
	rma_iov.key = key;

	return smr_generic_atomic(ep, iov, desc, count, comparev, compare_desc,
				  compare_count, resultv, result_desc,
				  result_count, dest_addr, &rma_iov, 1,
				  datatype, op, context, ofi_op_atomic_compare,
				  smr_ep_tx_flags(ep));
}

static ssize_t smr_atomic_compwrite(
			struct fid_ep *ep_fid, const void *buf, size_t count,
			void *desc, const void *compare, void *compare_desc,
			void *result, void *result_desc, fi_addr_t dest_addr,
			uint64_t addr, uint64_t key, enum fi_datatype datatype,
			enum fi_op op, void *context)
{
	struct smr_ep *ep;
	struct fi_ioc iov, resultv, comparev;
	struct fi_rma_ioc rma_iov;

	ep = container_of(ep_fid, struct smr_ep, util_ep.ep_fid.fid);

	iov.addr = (void *) buf;
	iov.count = count;

	resultv.addr = result;
	resultv.count = count;

	comparev.addr = (void *) compare;
	comparev.count = count;

	rma_iov.addr = addr;
	rma_iov.count = count;
	rma_iov.key = key;

	return smr_generic_atomic(ep, &iov, &desc, 1, &comparev, &compare_desc,
				  1, &resultv, &result_desc, 1, dest_addr,
				  &rma_iov, 1, datatype, op, context,
				  ofi_op_atomic_compare, smr_ep_tx_flags(ep));
}

int smr_query_atomic(struct fid_domain *domain, enum fi_datatype datatype,
		     enum fi_op op, struct fi_atomic_attr *attr, uint64_t flags)
{
	int ret;
	size_t total_size;

	if (flags & FI_TAGGED) {
		FI_WARN(&smr_prov, FI_LOG_EP_CTRL,
			"tagged atomic op not supported\n");
		return -FI_EOPNOTSUPP;
	}

	ret = smr_atomic_check_supported(datatype, op, flags);
	if (ret || !attr)
		return ret;

	attr->size = ofi_datatype_size(datatype);

	total_size = (flags & FI_COMPARE_ATOMIC) ? SIZE_MAX / 2 : SIZE_MAX;
	attr->count = total_size / attr->size;

	return ret;
}

static int smr_atomic_valid(struct fid_ep *ep, enum fi_datatype datatype,
			    enum fi_op op, size_t *count)
{
	struct fi_atomic_attr attr;
	int ret;

	ret = smr_query_atomic(NULL, datatype, op, &attr, 0);

	if (!ret)
		*count = attr.count;

	return ret;
}

static int smr_atomic_fetch_valid(struct fid_ep *ep, enum fi_datatype datatype,
				  enum fi_op op, size_t *count)
{
	struct fi_atomic_attr attr;
	int ret;

	ret = smr_query_atomic(NULL, datatype, op, &attr, FI_FETCH_ATOMIC);

	if (!ret)
		*count = attr.count;

	return ret;
}

static int smr_atomic_comp_valid(struct fid_ep *ep, enum fi_datatype datatype,
				 enum fi_op op, size_t *count)
{
	struct fi_atomic_attr attr;
	int ret;

	ret = smr_query_atomic(NULL, datatype, op, &attr, FI_COMPARE_ATOMIC);

	if (!ret)
		*count = attr.count;

	return ret;
}

struct fi_ops_atomic smr_atomic_ops = {
	.size = sizeof(struct fi_ops_atomic),
	.write = smr_atomic_write,
	.writev = smr_atomic_writev,
	.writemsg = smr_atomic_writemsg,
	.inject = smr_atomic_inject,
	.readwrite = smr_atomic_readwrite,
	.readwritev = smr_atomic_readwritev,
	.readwritemsg = smr_atomic_readwritemsg,
	.compwrite = smr_atomic_compwrite,
	.compwritev = smr_atomic_compwritev,
	.compwritemsg = smr_atomic_compwritemsg,
	.writevalid = smr_atomic_valid,
	.readwritevalid = smr_atomic_fetch_valid,
	.compwritevalid = smr_atomic_comp_valid,
};