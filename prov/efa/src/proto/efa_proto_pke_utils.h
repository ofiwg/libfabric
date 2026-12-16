/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef _EFA_PROTO_PKE_UTILS_H
#define _EFA_PROTO_PKE_UTILS_H

#include "efa_proto_ep.h"
#include "efa_proto_pke.h"
#include "efa_proto_wire.h"
#include "efa_proto_pkt_type.h"
#include "efa_proto_pke_rtm.h"
#include "efa_mr.h"

static inline
bool efa_proto_pke_has_base_hdr(struct efa_proto_pke *pke)
{
	return !(pke->flags & EFA_PROTO_PKE_HAS_NO_BASE_HDR);
}

/**
 * @brief get the base header of an pke
 *
 * @param[in]	pke	packet entry
 * @returns	base header
 */
static inline
struct efa_proto_base_hdr *efa_proto_pke_get_base_hdr(struct efa_proto_pke *pke)
{
	return (struct efa_proto_base_hdr *)pke->wiredata;
}

#define efa_proto_pkt_type_of(obj) _Generic((obj), \
		struct efa_proto_pke *: efa_proto_pkt_type_of_pke, \
		default: efa_proto_pkt_type_of_base_hdr)(obj)

static inline
int efa_proto_pkt_type_of_base_hdr(struct efa_proto_base_hdr *base_hdr)
{
	return base_hdr->type;
}

static inline
int efa_proto_pkt_type_of_pke(struct efa_proto_pke *pke)
{
	if (efa_proto_pke_has_base_hdr(pke)) {
		return efa_proto_pkt_type_of_base_hdr(efa_proto_pke_get_base_hdr(pke));
	}
	return EFA_PROTO_HEADERLESS_PKT;
}

/**
 * @brief Get the packet type from a queued operation entry
 *
 * This function determines the packet type for control packets (like RECEIPT, EOR)
 * that are queued in an operation entry. For RNR-queued operations, it examines
 * the first packet in the queued_pkts list. For CTRL-queued operations, it
 * returns the stored queued_ctrl_type.
 *
 * @param[in] ope Operation entry with queued packets
 * @return Packet type constant (e.g., EFA_PROTO_RECEIPT_PKT, EFA_PROTO_EOR_PKT),
 *         or 0 if no valid packet type is found
 */
static inline
int efa_proto_pke_get_ctrl_pkt_type_from_queued_ope(struct efa_proto_ope *ope)
{
	struct efa_proto_pke *pke;

	if (ope->internal_flags & EFA_PROTO_OPE_QUEUED_RNR) {
		assert(!dlist_empty(&ope->queued_pkts));
		/**
		 * It should be safe to check the first
		 * pke in the queued_pkts, as for the
		 * ctrl pkt we care about,
		 * they are the only tx pkt posted
		 * from the ope
		 */
		pke = container_of(ope->queued_pkts.next, struct efa_proto_pke,
				   entry);
		return efa_proto_pkt_type_of_pke(pke);
	} else if (ope->internal_flags & EFA_PROTO_OPE_QUEUED_CTRL) {
		return ope->queued_ctrl_type;
	} else { /* No valid ctrl pkt type */
		return 0;
	}
}

/**
 * @brief return the segment offset of user data in packet entry
 *
 * segment_offset is the user data's offset in repect of user's
 * buffer.
 *
 * @param[in]	pkt_entry	packet entry
 * @return	the value of seg_offset in the packet
 */
static inline
size_t efa_proto_pke_get_segment_offset(struct efa_proto_pke *pke)
{
	int pkt_type, hdr_offset;
	static const int offset_of_seg_offset_in_header[] = {
		[EFA_PROTO_CTSDATA_PKT] = offsetof(struct efa_proto_ctsdata_hdr, seg_offset),
		[EFA_PROTO_MEDIUM_MSGRTM_PKT] = offsetof(struct efa_proto_medium_rtm_base_hdr, seg_offset),
		[EFA_PROTO_MEDIUM_TAGRTM_PKT] = offsetof(struct efa_proto_medium_rtm_base_hdr, seg_offset),
		[EFA_PROTO_DC_MEDIUM_MSGRTM_PKT] = offsetof(struct efa_proto_dc_medium_rtm_base_hdr, seg_offset),
		[EFA_PROTO_DC_MEDIUM_TAGRTM_PKT] = offsetof(struct efa_proto_dc_medium_rtm_base_hdr, seg_offset),
		[EFA_PROTO_RUNTREAD_MSGRTM_PKT] = offsetof(struct efa_proto_runtread_rtm_base_hdr, seg_offset),
		[EFA_PROTO_RUNTREAD_TAGRTM_PKT] = offsetof(struct efa_proto_runtread_rtm_base_hdr, seg_offset),
	};

	pkt_type = efa_proto_pke_get_base_hdr(pke)->type;
	assert(efa_proto_pkt_type_contains_data(pkt_type));

	if (efa_proto_pkt_type_contains_seg_offset(pkt_type)) {
		/* all such packet types has been listed in the array */
		hdr_offset = offset_of_seg_offset_in_header[pkt_type];

		assert(hdr_offset);
		return *(uint64_t *)(pke->wiredata + hdr_offset);
	}

	return 0;
}

/**
 * @brief copy from iovs that are all in the memory described by one registration.
 *
 * @param[in]		mr		memory descriptor of the iovs, or NULL for host memory.
 * @param[in]		pke		packet entry the data is copied for.
 * @param[in]		ope		operation entry the iovs belong to.
 * @param[out]		dest		destination in host memory.
 * @param[in]		size		length of the data to copy.
 * @param[in]		iov		source iovs.
 * @param[in]		iov_count	number of source iovs.
 * @param[in]		iov_offset	offset of the data in the source iovs.
 * @return		length of data copied, or a negative error code.
 */
static inline ssize_t
efa_proto_pke_copy_from_mr_iov(struct efa_proto_mr *mr, struct efa_proto_pke *pke,
			     struct efa_proto_ope *ope, void *dest, size_t size,
			     const struct iovec *iov, size_t iov_count,
			     size_t iov_offset)
{
	/*
	 * gdrcopy reads device memory through uncached PCIe reads: cheaper
	 * than a cudaMemcpy call for small messages, much slower in bulk.
	 * Decide on the size of the whole message.
	 */
	if (mr && (mr->flags & OFI_HMEM_DATA_DEV_REG_HANDLE) &&
	    (!pke->ep->cuda_api_permitted ||
	     ope->total_len <= efa_env.efa_max_gdrcopy_from_hmem_size)) {
		assert(mr->hmem_data);
		return ofi_dev_reg_copy_from_hmem_iov(dest, size, mr->efa_mr.iface,
						      (uint64_t)mr->hmem_data,
						      iov, iov_count, iov_offset);
	}

	return ofi_copy_from_hmem_iov(dest, size,
				      mr ? mr->efa_mr.iface : FI_HMEM_SYSTEM,
				      mr ? mr->device : 0,
				      iov, iov_count, iov_offset);
}

/**
 * @brief whether memory described by two registrations is copied the same way:
 * both in host memory, or with the same interface, device and gdrcopy handle.
 */
static inline bool efa_proto_mr_copy_compatible(struct efa_proto_mr *a,
					      struct efa_proto_mr *b)
{
	enum fi_hmem_iface a_iface = a ? a->efa_mr.iface : FI_HMEM_SYSTEM;
	enum fi_hmem_iface b_iface = b ? b->efa_mr.iface : FI_HMEM_SYSTEM;

	if (a_iface != b_iface)
		return false;
	if (a_iface == FI_HMEM_SYSTEM || a == b)
		return true;

	return a->device == b->device &&
	       (a->flags & OFI_HMEM_DATA_DEV_REG_HANDLE) ==
		       (b->flags & OFI_HMEM_DATA_DEV_REG_HANDLE) &&
	       a->hmem_data == b->hmem_data;
}

/**
 * @brief whether all iovs of an operation can be copied with the
 * registration of the first one.
 */
static inline bool efa_proto_ope_iovs_copy_together(struct efa_proto_ope *ope)
{
	size_t i;

	for (i = 1; i < ope->iov_count; i++) {
		if (!efa_proto_mr_copy_compatible(ope->desc[0], ope->desc[i]))
			return false;
	}
	return true;
}

/**
 * @brief copy data from the user's buffer to the packet's wiredata.
 *
 * When the iovs are not all copied the same way, for example a header in
 * host memory followed by a payload in device memory, or device buffers of
 * different registrations, each iov is copied with its own registration.
 *
 * @param[in]		iov_mr  memory descriptors of the user's data buffer.
 * @param[in,out]	pke	    packet entry. Header must have been set when the function is called.
 * @param[in]		ope		operation entry that has user buffer information.
 * @param[in]		payload_offset	the data offset in reference to pkt_entry->wiredata.
 * @param[in]		segment_offset	the data offset in reference to user's buffer
 * @param[in]		data_size	length of the data to be set up.
 * @return		data_size on success, or a negative error code.
 */
static inline ssize_t
efa_proto_pke_copy_from_hmem_iov(struct efa_proto_mr *iov_mr, struct efa_proto_pke *pke,
			       struct efa_proto_ope *ope, size_t payload_offset,
			       size_t segment_offset, size_t data_size)
{
	size_t i, len, copied = 0;
	ssize_t ret;

	if (efa_proto_ope_iovs_copy_together(ope)) {
		ret = efa_proto_pke_copy_from_mr_iov(iov_mr, pke, ope,
						   pke->wiredata + payload_offset,
						   data_size, ope->iov,
						   ope->iov_count, segment_offset);
		if (ret >= 0 && (size_t) ret != data_size)
			ret = -FI_EIO;
		return ret;
	}

	for (i = 0; i < ope->iov_count && copied < data_size; i++) {
		if (segment_offset >= ope->iov[i].iov_len) {
			segment_offset -= ope->iov[i].iov_len;
			continue;
		}
		len = MIN(ope->iov[i].iov_len - segment_offset, data_size - copied);
		ret = efa_proto_pke_copy_from_mr_iov(ope->desc[i], pke, ope,
						   pke->wiredata + payload_offset + copied,
						   len, &ope->iov[i], 1, segment_offset);
		if (ret < 0)
			return ret;
		if ((size_t) ret != len)
			return -FI_EIO;
		copied += len;
		segment_offset = 0;
	}

	return (copied == data_size) ? (ssize_t) copied : -FI_EIO;
}

/**
 * @brief This function either posts RDMA read, or sends a NACK packet when p2p
 * is not available or memory registration limit was reached on the receiver.
 *
 * @param[in]	ep		endpoint
 * @param[in]	pkt_entry	packet entry
 * @param[in]	rxe		RX entry
 * @param[in]	rma		the sender's memory the rxe reads
 * @param[in,out]	read	the read progress of the rxe
 * @param[in]	offset		bytes of the data the rxe does not read
 *
 * @return 0 on success, or a negative error code.
 */
static inline int
efa_proto_pke_post_remote_read_or_nack(struct efa_proto_ep *ep,
				     struct efa_proto_pke *pkt_entry,
				     struct efa_proto_ope *rxe,
				     struct efa_proto_rma_target *rma,
				     struct efa_proto_read_progress *read,
				     uint64_t offset)
{
	int err = 0;
	int pkt_type;
	int p2p_avail;

	pkt_type = efa_proto_pke_get_base_hdr(pkt_entry)->type;
	err = efa_proto_ep_use_p2p_for_iovs(ep, rxe->desc, rxe->iov_count);
	if (err < 0)
		return err;

	p2p_avail = err;
	if (p2p_avail) {
		err = efa_proto_ope_post_remote_read_or_queue(rxe, rma, read,
							      offset);
	} else {
		EFA_INFO(FI_LOG_EP_CTRL,
			 "Receiver sending long read "
			 "NACK packet because P2P is not available, "
			 "unable to post RDMA read.\n");
		goto send_nack;
	}

	/* If posting RDMA read fails becaue we've exhausted MRs, fall back to
	 * read NACK */
	if (err == -FI_ENOMR) {
		EFA_INFO(FI_LOG_EP_CTRL, "Receiver sending long read "
					 "NACK packet because memory "
					 "registration limit was "
					 "reached on the receiver.\n");
		goto send_nack;
	}

	return err;

send_nack:
	assert(rxe->efa_outstanding_tx_ops == 0);
	rxe->internal_flags |= EFA_PROTO_OPE_READ_NACK;
	/* Only set the flag for runting read. The NACK
	 * packet is sent after all runting read
	 * RTM packets have been received */
	if (efa_proto_pkt_type_is_runtread(pkt_type)) {
		return 0;
	}

	if (efa_proto_pkt_type_is_rtm(pkt_type)) {
		efa_proto_rxe_map_insert(&pkt_entry->peer->rxe_map, efa_proto_pke_get_rtm_msg_id(pkt_entry), rxe);
	}

	return efa_proto_ope_post_send_or_queue(rxe, EFA_PROTO_READ_NACK_PKT);
}

size_t efa_proto_pke_get_payload_offset(struct efa_proto_pke *pkt_entry);

ssize_t efa_proto_pke_init_payload_from_ope(struct efa_proto_pke *pke,
					  struct efa_proto_ope *ope,
					  size_t payload_offset,
					  size_t segment_offset,
					  size_t data_size);

ssize_t efa_proto_pke_copy_payload_to_ope(struct efa_proto_pke *pke,
					struct efa_proto_ope *ope);

uint32_t *efa_proto_pke_connid_ptr(struct efa_proto_pke *pkt_entry);

int efa_proto_pke_get_available_copy_methods(struct efa_proto_ep *ep,
					   struct efa_proto_mr *efa_proto_mr,
					   bool *restrict local_read_available,
					   bool *restrict cuda_memcpy_available,
					   bool *restrict gdrcopy_available);

struct efa_proto_pke *efa_proto_pke_get_ooo_pke(struct efa_proto_pke *pkt_entry);

/**
 * @brief Set the ope pointer on a pke and capture the ope's current gen.
 */
static inline void efa_proto_pke_set_ope(struct efa_proto_pke *pke, struct efa_proto_ope *ope)
{
	assert(ope);
	pke->ope = ope;
#if ENABLE_DEBUG
	pke->ope_gen = ope->gen;
#endif
}

/**
 * @brief Assert that the pke's ope reference is still valid (not freed/reused).
 */
static inline void efa_proto_pke_assert_ope_valid(struct efa_proto_pke *pke)
{
	assert(pke->ope);
#if ENABLE_DEBUG
	assert(pke->ope->gen == pke->ope_gen);
#endif
}

#endif
