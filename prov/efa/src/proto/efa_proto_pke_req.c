/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include <assert.h>
#include <ofi_atomic.h>
#include "efa.h"
#include "efa_proto_protocol.h"
#include "efa_proto_pke_req.h"
#include "efa_proto_pke_rta.h"
#include "efa_proto_pke_rtr.h"
#include "efa_proto_pke_rtw.h"
#include "efa_proto_pke_utils.h"
#include "efa_proto_pkt_type.h"
#include "efa_proto_proto.h"

/**
 * @brief initialize the packet header of a REQ packet entry
 *
 * This function init the common part of REQ packet entries,
 * specifically, it initialize the "efa_proto_base_hdr"
 * and the 3 optional header of REQ packets:
 * raw address header, cq data header and connid header
 */
void efa_proto_pke_init_req_hdr_common(struct efa_proto_pke *pkt_entry,
				     int pkt_type,
				     struct efa_proto_ope *txe)
{
	char *opt_hdr;
	struct efa_proto_ep *ep;
	struct efa_proto_base_hdr *base_hdr;

	/* init the base header */
	base_hdr = efa_proto_pke_get_base_hdr(pkt_entry);
	base_hdr->type = pkt_type;
	base_hdr->version = EFA_PROTO_PROTOCOL_VERSION;
	/*
	 * A REQ carries either the raw address header (first contact with the
	 * peer, so it can insert this endpoint into its address vector) or the
	 * connid header (the peer verifies our identity with it), never both.
	 */
	base_hdr->flags = efa_proto_proto_req_header_flags(txe->peer, txe->fi_flags);

	ep = txe->ep;

	/* init the opt header */
	opt_hdr = (char *)base_hdr + efa_proto_pke_get_req_base_hdr_size(pkt_entry);
	if (base_hdr->flags & EFA_PROTO_REQ_OPT_RAW_ADDR_HDR) {
		struct efa_proto_req_opt_raw_addr_hdr *raw_addr_hdr;

		raw_addr_hdr = (struct efa_proto_req_opt_raw_addr_hdr *)opt_hdr;
		raw_addr_hdr->addr_len = EFA_PROTO_REQ_OPT_RAW_ADDR_HDR_SIZE - sizeof(struct efa_proto_req_opt_raw_addr_hdr);
		assert(raw_addr_hdr->addr_len >= sizeof(ep->base_ep.src_addr));
		memcpy(raw_addr_hdr->raw_addr, &ep->base_ep.src_addr, sizeof(ep->base_ep.src_addr));
		opt_hdr += EFA_PROTO_REQ_OPT_RAW_ADDR_HDR_SIZE;
	}

	if (base_hdr->flags & EFA_PROTO_REQ_OPT_CQ_DATA_HDR) {
		struct efa_proto_req_opt_cq_data_hdr *cq_data_hdr;

		cq_data_hdr = (struct efa_proto_req_opt_cq_data_hdr *)opt_hdr;
		cq_data_hdr->cq_data = txe->cq_entry.data;
		opt_hdr += sizeof(*cq_data_hdr);
	}

	if (base_hdr->flags & EFA_PROTO_PKT_CONNID_HDR) {
		struct efa_proto_req_opt_connid_hdr *connid_hdr;

		connid_hdr = (struct efa_proto_req_opt_connid_hdr *)opt_hdr;
		connid_hdr->connid = efa_proto_ep_raw_addr(ep)->qkey;
		opt_hdr += sizeof(*connid_hdr);
	}

	pkt_entry->peer = txe->peer;
	assert(opt_hdr - pkt_entry->wiredata == efa_proto_pke_get_req_hdr_size(pkt_entry));
}

/**
 * @brief return the optional raw addr header pointer in a req packet
 *
 * @param[in]	pkt_entry	an REQ packet entry
 * @return	If the input has the optional raw addres header, return the pointer to it.
 *		Otherwise, return NULL
 */
void *efa_proto_pke_get_req_raw_addr(struct efa_proto_pke *pkt_entry)
{
	char *opt_hdr;
	struct efa_proto_base_hdr *base_hdr;
	struct efa_proto_req_opt_raw_addr_hdr *raw_addr_hdr;

	base_hdr = efa_proto_pke_get_base_hdr(pkt_entry);
	opt_hdr = pkt_entry->wiredata + efa_proto_pke_get_req_base_hdr_size(pkt_entry);
	if (base_hdr->flags & EFA_PROTO_REQ_OPT_RAW_ADDR_HDR) {
		/* For req packet, the optional connid header and the optional
		 * raw address header are mutually exclusive.
		 */
		assert(!(base_hdr->flags & EFA_PROTO_PKT_CONNID_HDR));
		raw_addr_hdr = (struct efa_proto_req_opt_raw_addr_hdr *)opt_hdr;
		return raw_addr_hdr->raw_addr;
	}

	return NULL;
}

/**
 * @brief return the pointer to connid in a req packet
 *
 * @param[in]	pkt_entry	an REQ packet entry
 * @return	If the input has the optional connid header, return the pointer to connid
 * 		Otherwise, return NULL
 */
uint32_t *efa_proto_pke_get_req_connid_ptr(struct efa_proto_pke *pkt_entry)
{
	char *opt_hdr;
	struct efa_proto_base_hdr *base_hdr;
	struct efa_proto_req_opt_connid_hdr *connid_hdr;

	base_hdr = efa_proto_pke_get_base_hdr(pkt_entry);
	opt_hdr = pkt_entry->wiredata + efa_proto_pke_get_req_base_hdr_size(pkt_entry);

	if (base_hdr->flags & EFA_PROTO_REQ_OPT_RAW_ADDR_HDR) {
		struct efa_proto_req_opt_raw_addr_hdr *raw_addr_hdr;
		struct efa_ep_addr *raw_addr;

		raw_addr_hdr = (struct efa_proto_req_opt_raw_addr_hdr *)opt_hdr;
		raw_addr = (struct efa_ep_addr *)raw_addr_hdr->raw_addr;
		return &raw_addr->qkey;
	}

	if (base_hdr->flags & EFA_PROTO_REQ_OPT_CQ_DATA_HDR)
		opt_hdr += sizeof(struct efa_proto_req_opt_cq_data_hdr);

	if (base_hdr->flags & EFA_PROTO_PKT_CONNID_HDR) {
		connid_hdr = (struct efa_proto_req_opt_connid_hdr *)opt_hdr;
		return &connid_hdr->connid;
	}

	return NULL;
}

/**
 * @brief get the value of the CQ data in packet header
 *
 * CQ data is present when application used fi_senddata,
 * fi_injectdata or fi_writedata. The CQ data was included
 * in the packet header of REQ packet.
 *
 * @param[in]	pkt_entry	REQ packet entry
 * @return
 * an integer
 */
uint64_t efa_proto_pke_get_req_cq_data(struct efa_proto_pke *pkt_entry)
{
	char *opt_hdr;
	struct efa_proto_base_hdr *base_hdr;
	struct efa_proto_req_opt_cq_data_hdr *cq_data_hdr;
	struct efa_proto_req_opt_raw_addr_hdr *raw_addr_hdr;

	base_hdr = efa_proto_pke_get_base_hdr(pkt_entry);
	opt_hdr = pkt_entry->wiredata + efa_proto_pke_get_req_base_hdr_size(pkt_entry);
	if (base_hdr->flags & EFA_PROTO_REQ_OPT_RAW_ADDR_HDR) {
		raw_addr_hdr = (struct efa_proto_req_opt_raw_addr_hdr *)opt_hdr;
		opt_hdr += sizeof(struct efa_proto_req_opt_raw_addr_hdr) + raw_addr_hdr->addr_len;
	}

	assert(base_hdr->flags & EFA_PROTO_REQ_OPT_CQ_DATA_HDR);
	cq_data_hdr = (struct efa_proto_req_opt_cq_data_hdr *)opt_hdr;
	return cq_data_hdr->cq_data;
}

/**
 * @brief Get the value of "rma_iov_count" in a REQ packet's header.
 *
 * @param[in] 	pkt_entry 	the REQ pkt entry
 * @return
 * The rma_iov_count in the pkt header, if it is part of the header.
 * Otherwise return 0.
 */
static inline
uint32_t efa_proto_pke_get_req_rma_iov_count(struct efa_proto_pke *pkt_entry)
{
	int pkt_type = efa_proto_pke_get_base_hdr(pkt_entry)->type;

	if (pkt_type == EFA_PROTO_EAGER_RTW_PKT ||
	    pkt_type == EFA_PROTO_DC_EAGER_RTW_PKT ||
	    pkt_type == EFA_PROTO_LONGCTS_RTW_PKT ||
	    pkt_type == EFA_PROTO_DC_LONGCTS_RTW_PKT ||
	    pkt_type == EFA_PROTO_LONGREAD_RTW_PKT)
		return efa_proto_pke_get_rtw_base_hdr(pkt_entry)->rma_iov_count;

	if (pkt_type == EFA_PROTO_SHORT_RTR_PKT ||
		 pkt_type == EFA_PROTO_LONGCTS_RTR_PKT)
		return efa_proto_pke_get_rtr_hdr(pkt_entry)->rma_iov_count;

	if (pkt_type == EFA_PROTO_WRITE_RTA_PKT ||
		 pkt_type == EFA_PROTO_DC_WRITE_RTA_PKT ||
		 pkt_type == EFA_PROTO_FETCH_RTA_PKT ||
		 pkt_type == EFA_PROTO_COMPARE_RTA_PKT)
		return efa_proto_pke_get_rta_hdr(pkt_entry)->rma_iov_count;

	return 0;
}

/**
 * @brief get the base header size of a REQ packet
 *
 * @return
 * a integer that is > 0.
 */
size_t efa_proto_pke_get_req_base_hdr_size(struct efa_proto_pke *pkt_entry)
{
	struct efa_proto_base_hdr *base_hdr;
	uint32_t rma_iov_count;

	base_hdr = efa_proto_pke_get_base_hdr(pkt_entry);
	assert(base_hdr->type >= EFA_PROTO_REQ_PKT_BEGIN);

	rma_iov_count = efa_proto_pke_get_req_rma_iov_count(pkt_entry);
	return EFA_PROTO_PKT_TYPE_REQ_INFO_VEC[base_hdr->type].base_hdr_size +
	       rma_iov_count * sizeof(struct fi_rma_iov);
}

/**
 * @brief calculate the exact header size for a given REQ pkt_entry
 *
 * The difference between this function and efa_proto_pkt_type_req_hdr_size() is
 * the handling of the size of req opt raw address header.
 *
 * efa_proto_pke_get_req_hdr_size() always use EFA_PROTO_REQ_OPT_RAW_ADDR_HDR_SIZE, while
 * this function pull raw address from pkt_entry's size.
 *
 * The difference is because older version of libfabric EFA provider has
 * a different optional raw address header size.
 *
 * @param[in]	pkt_entry		packet entry
 * @return 	header size of the REQ packet entry
 */
size_t efa_proto_pke_get_req_hdr_size(struct efa_proto_pke *pkt_entry)
{
	char *opt_hdr;
	struct efa_proto_base_hdr *base_hdr;
	struct efa_proto_req_opt_raw_addr_hdr *raw_addr_hdr;

	base_hdr = efa_proto_pke_get_base_hdr(pkt_entry);
	opt_hdr = pkt_entry->wiredata + efa_proto_pke_get_req_base_hdr_size(pkt_entry);

	/*
	 * It is not possible to have both optional raw addr header and optional
	 * connid header in a packet header.
	 */
	if (base_hdr->flags & EFA_PROTO_REQ_OPT_RAW_ADDR_HDR) {
		assert(!(base_hdr->flags & EFA_PROTO_PKT_CONNID_HDR));
		raw_addr_hdr = (struct efa_proto_req_opt_raw_addr_hdr *)opt_hdr;
		opt_hdr += sizeof(struct efa_proto_req_opt_raw_addr_hdr) + raw_addr_hdr->addr_len;
	}

	if (base_hdr->flags & EFA_PROTO_REQ_OPT_CQ_DATA_HDR)
		opt_hdr += sizeof(struct efa_proto_req_opt_cq_data_hdr);

	if (base_hdr->flags & EFA_PROTO_PKT_CONNID_HDR) {
		assert(!(base_hdr->flags & EFA_PROTO_REQ_OPT_RAW_ADDR_HDR));
		opt_hdr += sizeof(struct efa_proto_req_opt_connid_hdr);
	}

	return opt_hdr - pkt_entry->wiredata;
}
