/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "efa_unit_tests.h"
#include "efa_cq.h"
#include "efa_proto_pke_utils.h"
#include "efa_proto_pke_nonreq.h"
#include "efa_proto_pke_req.h"
#include "protocols/efa_proto_proto_longcts.h"

void efa_unit_test_construct_msg(struct fi_msg *msg, struct iovec *iov,
				 size_t iov_count, fi_addr_t addr,
				 void *context, uint64_t data,
				 void **desc)
{
	msg->msg_iov = iov;
	msg->iov_count = iov_count;
	msg->addr = addr;
	msg->context = context;
	msg->data = data;
	msg->desc = desc;
}

void efa_unit_test_construct_tmsg(struct fi_msg_tagged *tmsg, struct iovec *iov,
				  size_t iov_count, fi_addr_t addr,
				  void *context, uint64_t data,
				  void **desc, uint64_t tag,
				  uint64_t ignore)
{
	tmsg->msg_iov = iov;
	tmsg->iov_count = iov_count;
	tmsg->addr = addr;
	tmsg->context = context;
	tmsg->data = data;
	tmsg->desc = desc;
	tmsg->tag = tag;
	tmsg->ignore = ignore;
}

void efa_unit_test_construct_msg_rma(struct fi_msg_rma *msg, struct iovec *iov,
				     void **desc, size_t iov_count,
				     fi_addr_t addr, struct fi_rma_iov *rma_iov,
				     size_t rma_iov_count, void *context,
				     uint64_t data)
{
	msg->msg_iov = iov;
	msg->desc = desc;
	msg->iov_count = iov_count;
	msg->addr = addr;
	msg->rma_iov = rma_iov;
	msg->rma_iov_count = rma_iov_count;
	msg->context = context;
	msg->data = data;
}

struct fi_info *efa_unit_test_alloc_hints(enum fi_ep_type ep_type, char *fabric_name)
{
	struct fi_info *hints;

	hints = fi_allocinfo();
	if (!hints)
		return NULL;

	if (fabric_name)
		hints->fabric_attr->name = strdup(fabric_name);
	hints->ep_attr->type = ep_type;

	/* Use a minimal caps that efa / efa-direct should always support */
	hints->domain_attr->mr_mode = MR_MODE_BITS;

	/* efa-direct and DGRAM default to FI_CONTEXT2 here but no longer require it */
	if (!fabric_name || !strcasecmp(fabric_name, EFA_DIRECT_FABRIC_NAME))
		hints->mode |= FI_CONTEXT2;

	if (ep_type == FI_EP_DGRAM) {
		hints->mode |= FI_MSG_PREFIX | FI_CONTEXT2;
	}

	return hints;
}

struct fi_info *efa_unit_test_alloc_hints_hmem(enum fi_ep_type ep_type, char *fabric_name)
{
	struct fi_info *hints;

	hints = efa_unit_test_alloc_hints(ep_type, fabric_name);

	hints->caps |= FI_HMEM;
	hints->domain_attr->mr_mode |= FI_MR_HMEM;

	return hints;
}

void efa_unit_test_resource_construct_with_hints(struct efa_resource *resource,
						 enum fi_ep_type ep_type,
						 uint32_t fi_version, struct fi_info *hints,
						 bool enable_ep, bool open_cq)
{
	int ret = 0;
	struct fi_av_attr av_attr = {0};
	struct fi_cq_attr cq_attr = {
		.format = FI_CQ_FORMAT_DATA
	};
	struct fi_eq_attr eq_attr = {0};

	ret = fi_getinfo(fi_version, NULL, NULL, 0ULL, hints, &resource->info);
	if (ret)
		goto err;

	ret = fi_fabric(resource->info->fabric_attr, &resource->fabric, NULL);
	if (ret)
		goto err;

	ret = fi_domain(resource->fabric, resource->info, &resource->domain, NULL);
	if (ret)
		goto err;

	ret = fi_endpoint(resource->domain, resource->info, &resource->ep, NULL);
	if (ret)
		goto err;

	/* Allocate wr_id vector based on actual tx pool size */
	if (!g_ibv_submitted_wr_id_vec) {
		struct efa_base_ep *base_ep = container_of(resource->ep, struct efa_base_ep, util_ep.ep_fid);
		g_ibv_submitted_wr_id_capacity = efa_base_ep_get_tx_pool_size(base_ep);
		g_ibv_submitted_wr_id_vec = calloc(g_ibv_submitted_wr_id_capacity, sizeof(void *));
		assert(g_ibv_submitted_wr_id_vec);
	}

	ret = fi_eq_open(resource->fabric, &eq_attr, &resource->eq, NULL);
	if (ret)
		goto err;

	fi_ep_bind(resource->ep, &resource->eq->fid, 0);

	ret = fi_av_open(resource->domain, &av_attr, &resource->av, NULL);
	if (ret)
		goto err;

	fi_ep_bind(resource->ep, &resource->av->fid, 0);

	if (open_cq) {
		ret = fi_cq_open(resource->domain, &cq_attr, &resource->cq, NULL);
		if (ret)
			goto err;

		fi_ep_bind(resource->ep, &resource->cq->fid, FI_SEND | FI_RECV);
	}

	if (enable_ep) {
		ret = fi_enable(resource->ep);
		if (ret)
			goto err;
	}

	return;

err:
	efa_unit_test_resource_destruct(resource);

	/* Fail test early if the resource struct fails to initialize */
	assert_int_equal(ret, 0);
}

void efa_unit_test_resource_construct(struct efa_resource *resource, enum fi_ep_type ep_type, char *fabric_name)
{

	resource->hints = efa_unit_test_alloc_hints(ep_type, fabric_name);
	if (!resource->hints)
		goto err;
	if (!strcmp(EFA_DIRECT_FABRIC_NAME, fabric_name))
		efa_unit_test_resource_construct_with_hints(resource, ep_type, FI_VERSION(2, 0),
							    resource->hints, true, true);
	else
		efa_unit_test_resource_construct_with_hints(resource, ep_type, FI_VERSION(1, 14),
							    resource->hints, true, true);
	return;

err:
	efa_unit_test_resource_destruct(resource);

	/* Fail test early if the resource struct fails to initialize */
	assert_int_equal(1, 0);
}

void efa_unit_test_resource_construct_ep_not_enabled(struct efa_resource *resource,
				      enum fi_ep_type ep_type, char *fabric_name)
{
	resource->hints = efa_unit_test_alloc_hints(ep_type, fabric_name);
	if (!resource->hints)
		goto err;

	if (!strcmp(EFA_DIRECT_FABRIC_NAME, fabric_name))
		efa_unit_test_resource_construct_with_hints(resource, ep_type, FI_VERSION(2, 0),
							    resource->hints, false, true);
	else
		efa_unit_test_resource_construct_with_hints(resource, ep_type, FI_VERSION(1, 14),
							    resource->hints, false, true);
	return;

err:
	efa_unit_test_resource_destruct(resource);

	/* Fail test early if the resource struct fails to initialize */
	fail();
}

void efa_unit_test_resource_construct_no_cq_and_ep_not_enabled(struct efa_resource *resource,
				      enum fi_ep_type ep_type, char *fabric_name)
{
	resource->hints = efa_unit_test_alloc_hints(ep_type, fabric_name);
	if (!resource->hints)
		goto err;

	if (!strcmp(EFA_DIRECT_FABRIC_NAME, fabric_name))
		efa_unit_test_resource_construct_with_hints(resource, ep_type, FI_VERSION(2, 0),
							    resource->hints, false, false);
	else
		efa_unit_test_resource_construct_with_hints(resource, ep_type, FI_VERSION(1, 14),
							    resource->hints, false, false);
	return;

err:
	efa_unit_test_resource_destruct(resource);

	/* Fail test early if the resource struct fails to initialize */
	fail();
}

/**
 * @brief Construct RDM ep type resources with shm disabled
 */
void efa_unit_test_resource_construct_rdm_shm_disabled(struct efa_resource *resource)
{
	int ret;
	bool shm_permitted = false;

	resource->hints = efa_unit_test_alloc_hints(FI_EP_RDM, EFA_FABRIC_NAME);
	if (!resource->hints)
		goto err;

	efa_unit_test_resource_construct_with_hints(resource, FI_EP_RDM, FI_VERSION(1, 14),
						    resource->hints, false, true);

	ret = fi_setopt(&resource->ep->fid, FI_OPT_ENDPOINT,
			FI_OPT_SHARED_MEMORY_PERMITTED, &shm_permitted,
			sizeof(shm_permitted));
	if (ret)
		goto err;

	ret = fi_enable(resource->ep);
	if (ret)
		goto err;

	return;
err:
	efa_unit_test_resource_destruct(resource);

	/* Fail test early if the resource struct fails to initialize */
	fail();
}

/**
 * @brief Clean up test resources.
 * Note: Resources should be destroyed in order.
 * @param[in] resource	struct efa_resource to clean up.
 */
void efa_unit_test_resource_destruct(struct efa_resource *resource)
{
	if (resource->ep) {
		assert_int_equal(fi_close(&resource->ep->fid), 0);
		resource->ep = NULL;
	}

	if (g_ibv_submitted_wr_id_vec) {
		free(g_ibv_submitted_wr_id_vec);
		g_ibv_submitted_wr_id_vec = NULL;
		g_ibv_submitted_wr_id_capacity = 0;
	}

	if (resource->eq) {
		assert_int_equal(fi_close(&resource->eq->fid), 0);
		resource->eq = NULL;
	}

	if (resource->cq) {
		assert_int_equal(fi_close(&resource->cq->fid), 0);
		resource->cq = NULL;
	}

	if (resource->av) {
		assert_int_equal(fi_close(&resource->av->fid), 0);
		resource->av = NULL;
	}

	if (resource->domain) {
		assert_int_equal(fi_close(&resource->domain->fid), 0);
		resource->domain = NULL;
	}

	if (resource->fabric) {
		assert_int_equal(fi_close(&resource->fabric->fid), 0);
		resource->fabric = NULL;
	}

	if (resource->info) {
		fi_freeinfo(resource->info);
		resource->info = NULL;
	}

	if (resource->hints) {
		fi_freeinfo(resource->hints);
		resource->hints = NULL;
	}
}

void efa_unit_test_buff_construct(struct efa_unit_test_buff *buff, struct efa_resource *resource, size_t buff_size)
{
	int err;

	buff->buff = calloc(buff_size, sizeof(uint8_t));
	assert_non_null(buff->buff);

	buff->size = buff_size;
	err = fi_mr_reg(resource->domain, buff->buff, buff_size, FI_SEND | FI_RECV,
			0 /*offset*/, 0 /*requested_key*/, 0 /*flags*/, &buff->mr, NULL);
	assert_int_equal(err, 0);
}

void efa_unit_test_buff_destruct(struct efa_unit_test_buff *buff)
{
	int err;

	assert_non_null(buff->mr);
	err = fi_close(&buff->mr->fid);
	assert_int_equal(err, 0);

	free(buff->buff);
}

/**
 * @brief Construct EFA_PROTO_EAGER_MSGRTM_PKT
 *
 * @param[in] pkt_entry Packet entry. Must be non-NULL.
 * @param[in] attr Packet attributes.
 */
void efa_unit_test_eager_msgrtm_pkt_construct(struct efa_proto_pke *pkt_entry, struct efa_unit_test_eager_rtm_pkt_attr *attr)
{
	struct efa_proto_eager_msgrtm_hdr base_hdr = {0};
	struct efa_proto_req_opt_connid_hdr opt_connid_hdr = {0};
	uint32_t *connid = NULL;

	base_hdr.hdr.version = EFA_PROTO_PROTOCOL_VERSION;
	base_hdr.hdr.type = EFA_PROTO_EAGER_MSGRTM_PKT;
	base_hdr.hdr.flags |= EFA_PROTO_PKT_CONNID_HDR | EFA_PROTO_REQ_MSG;
	base_hdr.hdr.msg_id = attr->msg_id;
	memcpy(pkt_entry->wiredata, &base_hdr, sizeof(struct efa_proto_eager_msgrtm_hdr));
	assert_int_equal(efa_proto_pke_get_base_hdr(pkt_entry)->type, EFA_PROTO_EAGER_MSGRTM_PKT);
	assert_int_equal(efa_proto_pke_get_req_base_hdr_size(pkt_entry), sizeof(struct efa_proto_eager_msgrtm_hdr));
	opt_connid_hdr.connid = attr->connid;
	memcpy(pkt_entry->wiredata + sizeof(struct efa_proto_eager_msgrtm_hdr), &opt_connid_hdr, sizeof(struct efa_proto_req_opt_connid_hdr));
	connid = efa_proto_pke_connid_ptr(pkt_entry);
	assert_int_equal(*connid, attr->connid);
	pkt_entry->pkt_size = sizeof(base_hdr) + sizeof(opt_connid_hdr);
}

void efa_unit_test_eager_tagrtm_pkt_construct(struct efa_proto_pke *pkt_entry, struct efa_unit_test_eager_rtm_pkt_attr *attr)
{
	struct efa_proto_eager_tagrtm_hdr base_hdr = {0};
	struct efa_proto_req_opt_connid_hdr opt_connid_hdr = {0};
	uint32_t *connid = NULL;

	base_hdr.hdr.version = EFA_PROTO_PROTOCOL_VERSION;
	base_hdr.hdr.type = EFA_PROTO_EAGER_TAGRTM_PKT;
	/* a tagged rtm carries msg_id too, so it sets both request flags */
	base_hdr.hdr.flags |= EFA_PROTO_PKT_CONNID_HDR | EFA_PROTO_REQ_MSG |
			      EFA_PROTO_REQ_TAGGED;
	base_hdr.hdr.msg_id = attr->msg_id;
	base_hdr.tag = attr->tag;
	memcpy(pkt_entry->wiredata, &base_hdr, sizeof(struct efa_proto_eager_tagrtm_hdr));
	assert_int_equal(efa_proto_pke_get_base_hdr(pkt_entry)->type, EFA_PROTO_EAGER_TAGRTM_PKT);
	assert_int_equal(efa_proto_pke_get_req_base_hdr_size(pkt_entry), sizeof(struct efa_proto_eager_tagrtm_hdr));
	opt_connid_hdr.connid = attr->connid;
	memcpy(pkt_entry->wiredata + sizeof(struct efa_proto_eager_tagrtm_hdr), &opt_connid_hdr, sizeof(struct efa_proto_req_opt_connid_hdr));
	connid = efa_proto_pke_connid_ptr(pkt_entry);
	assert_int_equal(*connid, attr->connid);
	pkt_entry->pkt_size = sizeof(base_hdr) + sizeof(opt_connid_hdr);
}

#define APPEND_OPT_HANDSHAKE_FIELD(field, opt_flag)			\
        if (attr->field) {						\
                struct efa_proto_handshake_opt_##field##_hdr *_hdr =	\
			(struct efa_proto_handshake_opt_##field##_hdr *)	\
			(pkt_entry->wiredata + pkt_entry->pkt_size);	\
                _hdr->field = attr->field;				\
                handshake_hdr->flags |= opt_flag;			\
                pkt_entry->pkt_size += sizeof *_hdr;			\
        }

/**
 * @brief Construct EFA_PROTO_HANDSHAKE_PKT
 *
 * This will append any optional handshake packet fields (see EFA proto protocol
 * spec) if they are non-zero in attr. This function is used to create a mock
 * handshake packet to test the receive path handling of the packet.
 *
 * @param[in,out]	pkt_entry	Packet entry. Must be non-NULL.
 * @param[in]		attr		Packet attributes.
 */
void efa_unit_test_construct_handshake_pkt_for_receive(struct efa_proto_pke *pkt_entry, struct efa_unit_test_handshake_pkt_attr *attr)
{

	int nex = (EFA_PROTO_NUM_EXTRA_FEATURE_OR_REQUEST - 1) / 64 + 1;
	struct efa_proto_handshake_hdr *handshake_hdr = (struct efa_proto_handshake_hdr *)pkt_entry->wiredata;

	handshake_hdr->type = EFA_PROTO_HANDSHAKE_PKT;
	handshake_hdr->version = EFA_PROTO_PROTOCOL_VERSION;
	handshake_hdr->nextra_p3 = nex + 3;
	handshake_hdr->flags = 0;
	memset(handshake_hdr->extra_info, 0, nex * sizeof(uint64_t));

	pkt_entry->pkt_size = sizeof(struct efa_proto_handshake_hdr) + nex * sizeof(uint64_t);

	APPEND_OPT_HANDSHAKE_FIELD(connid,		EFA_PROTO_PKT_CONNID_HDR);
        APPEND_OPT_HANDSHAKE_FIELD(host_id,		EFA_PROTO_HANDSHAKE_HOST_ID_HDR);
        APPEND_OPT_HANDSHAKE_FIELD(device_version,	EFA_PROTO_HANDSHAKE_DEVICE_VERSION_HDR);

	/* Include HMEM cap header only if requested */
	if (attr->include_hmem_p2p) {
		struct efa_proto_handshake_opt_hmem_cap_hdr *_hdr =
			(struct efa_proto_handshake_opt_hmem_cap_hdr *)
			(pkt_entry->wiredata + pkt_entry->pkt_size);
		_hdr->p2p_supported = attr->p2p_supported ? 1 : 0;
		handshake_hdr->flags |= EFA_PROTO_HANDSHAKE_HMEM_P2P_HDR;
		pkt_entry->pkt_size += sizeof(*_hdr);
	}
}

/* The protocol a test txe of this op is constructed with */
static struct efa_proto_protocol *efa_unit_test_txe_proto_of_op(uint32_t op)
{
	switch (op) {
	case ofi_op_msg:
	case ofi_op_tagged:
		return &efa_proto_protocol_longcts;
	case ofi_op_write:
	case ofi_op_read_req:
		return &efa_proto_protocol_rma_pending;
	default:
		return &efa_proto_protocol_atomic;
	}
}

/* The protocol a test rxe of this op is allocated with */
static struct efa_proto_protocol *efa_unit_test_rxe_proto_of_op(uint32_t op)
{
	switch (op) {
	case ofi_op_msg:
	case ofi_op_tagged:
		return &efa_proto_protocol_longcts;
	case ofi_op_write:
		return &efa_proto_protocol_longcts_write;
	case ofi_op_read_rsp:
		return &efa_proto_protocol_longcts_rtr;
	default:
		return &efa_proto_protocol_atomic;
	}
}

/**
 * @brief Construct a txe of any protocol in a pool entry cleared past its base
 *
 * A protocol's txe fields are set by the code that fills that protocol's txe,
 * so a test that builds a txe without that code starts from a cleared entry.
 */
void efa_unit_test_txe_construct(struct efa_proto_ope *txe,
				 struct efa_proto_ep *ep,
				 struct efa_proto_peer *peer,
				 const struct fi_msg *msg, uint32_t op,
				 struct efa_proto_protocol *proto,
				 uint64_t fi_flags, uint32_t internal_flags)
{
	memset((char *) txe + sizeof(struct efa_proto_ope), 0,
	       sizeof(union efa_proto_txe_slot) - sizeof(struct efa_proto_ope));
	efa_proto_txe_construct(txe, ep, peer, msg, op, proto, fi_flags,
				internal_flags);
}

struct efa_proto_ope *efa_unit_test_alloc_txe(struct efa_resource *resource, uint32_t op)
{
	return efa_unit_test_alloc_txe_of_proto(
		resource, op, efa_unit_test_txe_proto_of_op(op));
}

/**
 * @brief Allocate a txe of a protocol, in a pool entry cleared past its base
 */
struct efa_proto_ope *
efa_unit_test_alloc_txe_of_proto(struct efa_resource *resource, uint32_t op,
				 struct efa_proto_protocol *proto)
{
	fi_addr_t peer_addr = 0;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	struct efa_proto_peer *peer;
	struct fi_msg msg = {0};
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_ope *txe;

	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	/* Create and register a fake peer */
	assert_int_equal(fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 0;
	raw_addr.qkey = 0x1234;

	assert_int_equal(fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL), 1);

	peer = efa_proto_ep_get_peer_explicit(efa_proto_ep, peer_addr);

	txe = ofi_buf_alloc(efa_proto_ep->base_ep.txe_pool);
	if (!txe)
		return NULL;

	efa_unit_test_txe_construct(txe, efa_proto_ep, peer, &msg, op, proto, 0,
				    0);
	return txe;
}

struct efa_proto_ope *efa_unit_test_alloc_rxe(struct efa_resource *resource, uint32_t op)
{
	fi_addr_t peer_addr = 0;
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_ope *rxe;

	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	/* Create and register a fake peer */
	assert_int_equal(fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len), 0);
	raw_addr.qpn = 0;
	raw_addr.qkey = 0x1234;

	assert_int_equal(fi_av_insert(resource->av, &raw_addr, 1, &peer_addr, 0, NULL), 1);

	struct efa_proto_peer *peer = efa_proto_ep_get_peer_explicit(efa_proto_ep, 0);

	/* TODO - peer struct might need more info */
	rxe = efa_proto_ep_alloc_rxe(efa_proto_ep, peer, op,
				     efa_unit_test_rxe_proto_of_op(op));
	/* efa_proto_pke_alloc_rta_rxe() clears the response buffer */
	if (rxe && rxe->proto == &efa_proto_protocol_atomic)
		efa_proto_atomic_rxe(rxe)->atomrsp_data = NULL;
	return rxe;
}


void efa_unit_test_proto_0byte_prep(struct efa_resource *resource, fi_addr_t *addr)
{
	struct efa_ep_addr raw_addr;
	size_t raw_addr_len = sizeof(raw_addr);
	struct efa_proto_ep *efa_proto_ep;
	struct efa_proto_peer *peer;
	int ret;

	efa_unit_test_resource_construct_rdm_shm_disabled(resource);

	ret = fi_getname(&resource->ep->fid, &raw_addr, &raw_addr_len);
	assert_int_equal(ret, 0);

	raw_addr.qpn = 1;
	raw_addr.qkey = 0x1234;
	ret = fi_av_insert(resource->av, &raw_addr, 1, addr, 0, NULL);
	assert_int_equal(ret, 1);

	/* Mark peer as handshake received and enable RDMA write/read */
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);
	peer = efa_proto_ep_get_peer_explicit(efa_proto_ep, *addr);
	peer->flags |= EFA_PROTO_PEER_HANDSHAKE_RECEIVED;
	peer->extra_info[0] |= EFA_PROTO_EXTRA_FEATURE_RDMA_WRITE | EFA_PROTO_EXTRA_FEATURE_RDMA_READ | EFA_PROTO_EXTRA_FEATURE_UNSOLICITED_WRITE_RECV;
}

/**
 * @brief Set the send completion handler for a hand-built TX packet, the
 * 	      same one the packet's protocol or init function would set
 */
void efa_unit_test_set_pke_handler(struct efa_proto_pke *pkt_entry) {
	struct efa_proto_base_hdr *base_hdr;

	base_hdr = efa_proto_pke_get_base_hdr(pkt_entry);

	switch (base_hdr->type) {
		case EFA_PROTO_EAGER_MSGRTM_PKT:
		case EFA_PROTO_EAGER_TAGRTM_PKT:
		case EFA_PROTO_DC_EAGER_MSGRTM_PKT:
		case EFA_PROTO_DC_EAGER_TAGRTM_PKT:
			pkt_entry->handle_pke = &efa_proto_proto_eager_handle_rtm_send_completion;
			break;
		case EFA_PROTO_LONGREAD_MSGRTM_PKT:
		case EFA_PROTO_LONGREAD_TAGRTM_PKT:
			pkt_entry->handle_pke = &efa_proto_proto_longread_handle_rtm_send_completion;
			break;
		case EFA_PROTO_EAGER_RTW_PKT:
		case EFA_PROTO_DC_EAGER_RTW_PKT:
			pkt_entry->handle_pke = &efa_proto_proto_eager_write_handle_rtw_send_completion;
			break;
		case EFA_PROTO_SHORT_RTR_PKT:
			pkt_entry->handle_pke = &efa_proto_proto_short_rtr_handle_send_completion;
			break;
		case EFA_PROTO_LONGCTS_RTR_PKT:
			pkt_entry->handle_pke = &efa_proto_proto_longcts_rtr_handle_send_completion;
			break;
		case EFA_PROTO_LONGREAD_RTW_PKT:
			pkt_entry->handle_pke = &efa_proto_proto_longread_write_handle_rtw_send_completion;
			break;
		case EFA_PROTO_LONGCTS_RTW_PKT:
		case EFA_PROTO_DC_LONGCTS_RTW_PKT:
			pkt_entry->handle_pke = &efa_proto_proto_longcts_write_handle_send_completion;
			break;
		case EFA_PROTO_CTSDATA_PKT:
			pkt_entry->handle_pke = &efa_proto_proto_longcts_handle_ctsdata_send_completion;
			break;
		case EFA_PROTO_RMA_CONTEXT_PKT:
			pkt_entry->handle_pke = &efa_proto_pke_handle_rma_completion;
			break;
		case EFA_PROTO_HANDSHAKE_PKT:
			pkt_entry->handle_pke = &efa_proto_pke_handle_handshake_send_completion;
			break;
		case EFA_PROTO_CTS_PKT:
			pkt_entry->handle_pke = &efa_proto_pke_handle_cts_send_completion;
			break;
		case EFA_PROTO_READRSP_PKT:
			pkt_entry->handle_pke = &efa_proto_pke_handle_readrsp_send_completion;
			break;
		case EFA_PROTO_EOR_PKT:
			pkt_entry->handle_pke = &efa_proto_pke_handle_eor_send_completion;
			break;
		case EFA_PROTO_ATOMRSP_PKT:
			pkt_entry->handle_pke = &efa_proto_pke_handle_atomrsp_send_completion;
			break;
		case EFA_PROTO_RECEIPT_PKT:
			pkt_entry->handle_pke = &efa_proto_pke_handle_receipt_send_completion;
			break;
		case EFA_PROTO_READ_NACK_PKT:
			pkt_entry->handle_pke = &efa_proto_pke_handle_read_nack_send_completion;
			break;
		case EFA_PROTO_PEER_ERROR_PKT:
			pkt_entry->handle_pke = &efa_proto_pke_handle_peer_error_send_completion;
			break;
		default:
			pkt_entry->handle_pke = NULL;
	}
}
