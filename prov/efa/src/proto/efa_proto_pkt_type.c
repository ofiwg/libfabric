/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include <stdint.h>
#include "efa_mr.h"
#include "efa_proto_ope.h"
#include "efa_proto_peer.h"
#include "efa_proto_protocol.h"
#include "efa_proto_pkt_type.h"
#include "efa_proto_pke_nonreq.h"

struct efa_proto_pkt_type_req_info EFA_PROTO_PKT_TYPE_REQ_INFO_VEC[] = {
	/* rtm header */
	[EFA_PROTO_EAGER_MSGRTM_PKT] = {sizeof(struct efa_proto_eager_msgrtm_hdr)},
	[EFA_PROTO_EAGER_TAGRTM_PKT] = {sizeof(struct efa_proto_eager_tagrtm_hdr)},
	[EFA_PROTO_MEDIUM_MSGRTM_PKT] = {sizeof(struct efa_proto_medium_msgrtm_hdr)},
	[EFA_PROTO_MEDIUM_TAGRTM_PKT] = {sizeof(struct efa_proto_medium_tagrtm_hdr)},
	[EFA_PROTO_LONGCTS_MSGRTM_PKT] = {sizeof(struct efa_proto_longcts_msgrtm_hdr)},
	[EFA_PROTO_LONGCTS_TAGRTM_PKT] = {sizeof(struct efa_proto_longcts_tagrtm_hdr)},
	[EFA_PROTO_LONGREAD_MSGRTM_PKT] = {sizeof(struct efa_proto_longread_msgrtm_hdr)},
	[EFA_PROTO_LONGREAD_TAGRTM_PKT] = {sizeof(struct efa_proto_longread_tagrtm_hdr)},
	[EFA_PROTO_DC_EAGER_MSGRTM_PKT] = {sizeof(struct efa_proto_dc_eager_msgrtm_hdr)},
	[EFA_PROTO_DC_EAGER_TAGRTM_PKT] = {sizeof(struct efa_proto_dc_eager_tagrtm_hdr)},
	[EFA_PROTO_DC_MEDIUM_MSGRTM_PKT] = {sizeof(struct efa_proto_dc_medium_msgrtm_hdr)},
	[EFA_PROTO_DC_MEDIUM_TAGRTM_PKT] = {sizeof(struct efa_proto_dc_medium_tagrtm_hdr)},
	[EFA_PROTO_DC_LONGCTS_MSGRTM_PKT] = {sizeof(struct efa_proto_longcts_msgrtm_hdr)},
	[EFA_PROTO_DC_LONGCTS_TAGRTM_PKT] = {sizeof(struct efa_proto_longcts_tagrtm_hdr)},
	[EFA_PROTO_RUNTCTS_MSGRTM_PKT] = {sizeof(struct efa_proto_runtcts_msgrtm_hdr)},
	[EFA_PROTO_RUNTCTS_TAGRTM_PKT] = {sizeof(struct efa_proto_runtcts_tagrtm_hdr)},
	[EFA_PROTO_RUNTREAD_MSGRTM_PKT] = {sizeof(struct efa_proto_runtread_msgrtm_hdr)},
	[EFA_PROTO_RUNTREAD_TAGRTM_PKT] = {sizeof(struct efa_proto_runtread_tagrtm_hdr)},
	/* rtw header */
	[EFA_PROTO_EAGER_RTW_PKT] = {sizeof(struct efa_proto_eager_rtw_hdr)},
	[EFA_PROTO_DC_EAGER_RTW_PKT] = {sizeof(struct efa_proto_dc_eager_rtw_hdr)},
	[EFA_PROTO_LONGCTS_RTW_PKT] = {sizeof(struct efa_proto_longcts_rtw_hdr)},
	[EFA_PROTO_DC_LONGCTS_RTW_PKT] = {sizeof(struct efa_proto_longcts_rtw_hdr)},
	[EFA_PROTO_LONGREAD_RTW_PKT] = {sizeof(struct efa_proto_longread_rtw_hdr)},
	[EFA_PROTO_RUNTCTS_RTW_PKT] = {sizeof(struct efa_proto_runtcts_rtw_hdr)},
	[EFA_PROTO_RUNTREAD_RTW_PKT] = {sizeof(struct efa_proto_runtread_rtw_hdr)},
	/* rtr header */
	[EFA_PROTO_SHORT_RTR_PKT] = {sizeof(struct efa_proto_rtr_hdr)},
	[EFA_PROTO_LONGCTS_RTR_PKT] = {sizeof(struct efa_proto_rtr_hdr)},
	[EFA_PROTO_READ_RTR_PKT] = {sizeof(struct efa_proto_base_hdr)},
	/* rta header */
	[EFA_PROTO_WRITE_RTA_PKT] = {sizeof(struct efa_proto_rta_hdr)},
	[EFA_PROTO_DC_WRITE_RTA_PKT] = {sizeof(struct efa_proto_rta_hdr)},
	[EFA_PROTO_FETCH_RTA_PKT] = {sizeof(struct efa_proto_rta_hdr)},
	[EFA_PROTO_COMPARE_RTA_PKT] = {sizeof(struct efa_proto_rta_hdr)},
};

/**
 * @brief calculates the exact header size given a REQ packet type, flags, and IOV count.
 *
 * @param[in]	pkt_type	packet type
 * @param[in]	flags	flags from packet
 * @param[in]	rma_iov_count	number of RMA IOV structures present
 * @return	The exact size of the packet header
 */
size_t efa_proto_pkt_type_get_req_hdr_size(int pkt_type, uint16_t flags, size_t rma_iov_count)
{
	int hdr_size = EFA_PROTO_PKT_TYPE_REQ_INFO_VEC[pkt_type].base_hdr_size;

	if (flags & EFA_PROTO_REQ_OPT_RAW_ADDR_HDR) {
		/* It is impossible to have both optional connid hdr and opt_raw_addr_hdr
		 * in the header, and length of opt raw addr hdr is larger than
		 * connid hdr (which is confirmed by the following assertion).
		 */
		assert(EFA_PROTO_REQ_OPT_RAW_ADDR_HDR_SIZE >= sizeof(struct efa_proto_req_opt_connid_hdr));
		hdr_size += EFA_PROTO_REQ_OPT_RAW_ADDR_HDR_SIZE;
	} else if (flags & EFA_PROTO_PKT_CONNID_HDR) {
		hdr_size += sizeof(struct efa_proto_req_opt_connid_hdr);
	}

	if (flags & EFA_PROTO_REQ_OPT_CQ_DATA_HDR) {
		hdr_size += sizeof(struct efa_proto_req_opt_cq_data_hdr);
	}

	if (efa_proto_pkt_type_contains_rma_iov(pkt_type)) {
		hdr_size += rma_iov_count * sizeof(struct fi_rma_iov);
	}

	return hdr_size;
}

/**
 * @brief calculates the max header size given a REQ packet type
 *
 * @param[in]	pkt_type	packet type
 * @return	The max possible size of the packet header
 */
static inline
size_t efa_proto_pkt_type_get_req_max_hdr_size(int pkt_type)
{
	/* To calculate max REQ reader size, we should include all possible REQ opt header flags.
	 * However, because the optional connid header and optional raw address header cannot
	 * exist at the same time, and the raw address header is longer than connid header,
	 * we did not include the flag for CONNID header
	 */
	uint16_t header_flags = EFA_PROTO_REQ_OPT_RAW_ADDR_HDR | EFA_PROTO_REQ_OPT_CQ_DATA_HDR;

	return efa_proto_pkt_type_get_req_hdr_size(pkt_type, header_flags, EFA_PROTO_IOV_LIMIT);
}

/**
 * @brief maximum header size of all possible packet types
 */
size_t efa_proto_pkt_type_get_max_hdr_size(void)
{
	size_t max_hdr_size = 0;
	size_t pkt_type = EFA_PROTO_REQ_PKT_BEGIN;

	while (pkt_type < EFA_PROTO_EXTRA_REQ_PKT_END) {
		max_hdr_size = MAX(max_hdr_size,
				efa_proto_pkt_type_get_req_max_hdr_size(pkt_type));
		if (pkt_type == EFA_PROTO_BASELINE_REQ_PKT_END)
			pkt_type = EFA_PROTO_EXTRA_REQ_PKT_BEGIN;
		else
			pkt_type += 1;
	}

	/* Non-emulated (real) rdma inject write requires a header */
	max_hdr_size = MAX(max_hdr_size, sizeof(struct efa_proto_rma_context_pkt));

	return max_hdr_size;
}