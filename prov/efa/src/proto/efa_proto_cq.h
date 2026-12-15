/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef EFA_PROTO_CQ_H
#define EFA_PROTO_CQ_H

#include "efa_cq.h"
#include "efa_cacheline.h"
#include "efa_data_path_ops.h"
#include "efa_thread_annotations.h"
#include <ofi_util.h>

struct efa_proto_cq {
	/* cache line 1 start */
	/* cache line 2-8 starts inside following struct */
	/* shared fast path fields */
	struct efa_cq efa_cq;
	/* progress fast path fields */
	/* cache line 9 start */
	_Alignas(EFA_CACHELINE_SIZE) struct ofi_genlock ibv_cq_poll_list_lock;
	/* cache line 10 start */
	_Alignas(EFA_CACHELINE_SIZE) struct ofi_genlock progress_ep_list_lock;
	/* cache line 11 start */
	struct fid_cq *shm_cq;
	struct dlist_entry ibv_cq_poll_list
		OFI_TSA_GUARDED_BY(efa_ibv_cq_poll_list_lock_sym);
	/* list of EPs that have queued work needing progress */
	struct dlist_entry progress_ep_list
		OFI_TSA_GUARDED_BY(efa_progress_ep_list_lock_sym);
	bool need_to_scan_ep_list;
	/* slow path fields */
	size_t entry_size;
};

int efa_proto_cq_open(struct fid_domain *domain, struct fi_cq_attr *attr,
		    struct fid_cq **cq_fid, void *context);

int efa_proto_cq_wait_add_ibv_cq(struct efa_proto_cq *cq, struct efa_ibv_cq *ibv_cq);
void efa_proto_cq_wait_del_ibv_cq(struct efa_proto_cq *cq, struct efa_ibv_cq *ibv_cq);
bool efa_proto_cq_has_queued_work(struct efa_proto_cq *cq);

void efa_proto_cq_poll_ibv_cq_closing_ep(struct efa_ibv_cq *ibv_cq, struct efa_proto_ep *closing_ep);
int efa_proto_cq_poll_ibv_cq(ssize_t cqe_to_process, struct efa_ibv_cq *ibv_cq);

static inline struct efa_proto_pke *efa_proto_cq_get_pke_from_wr_id_solicited(uint64_t wr_id)
{
	struct efa_proto_pke *pkt_entry;
	uint8_t gen = wr_id & EFA_PROTO_GEN_MASK;

	wr_id &= ~((uint64_t)EFA_PROTO_GEN_MASK);
	pkt_entry = (struct efa_proto_pke *) wr_id;
	/*
	 * The generation is bumped every time a packet entry completes, so a
	 * mismatch means this completion is stale or duplicated: the entry
	 * already completed and may have been released, reposted or reused.
	 * Processing it would release the entry a second time and break the RX
	 * pool accounting, and the next refill would dereference a NULL entry.
	 * There is no safe way to continue.
	 */
	if (OFI_UNLIKELY(pkt_entry->gen != gen)) {
		EFA_WARN(FI_LOG_CQ, "Received packet from wrong generation! pkt_entry %p expected gen %d received gen %d\n", pkt_entry, pkt_entry->gen, gen);
		fprintf(stderr,
			"Libfabric EFA provider received a completion for packet "
			"entry %p with generation %d, expected %d. The completion "
			"is stale or duplicated.\n"
			"Your application will now abort().\n",
			pkt_entry, gen, pkt_entry->gen);
		abort();
	}

	return pkt_entry;
}

static inline struct efa_proto_pke *efa_proto_cq_get_pke_from_wr_id(struct efa_ibv_cq *ibv_cq, uint64_t wr_id)
{
	if (efa_cq_wc_is_unsolicited(ibv_cq)) {
		return (struct efa_proto_pke *) wr_id;
	}

	return efa_proto_cq_get_pke_from_wr_id_solicited(wr_id);
}
static inline void efa_proto_cq_write_error(struct efa_base_ep* base_ep,struct util_cq* cq, struct fi_cq_err_entry* err_entry, const char* caller){
	/*If ofi_cq_write_err failed, at least make sure the app still recv the err; hance, write the err to eq for fallback.*/
	if (ofi_cq_write_error(cq, err_entry)) {
		EFA_WARN(FI_LOG_CQ, "Failed to write CQ error entry for %s err: %d, message: %s (%d). Falling back to EQ\n",
			caller ? caller : "unknown",
			err_entry->err,
			efa_strerror(err_entry->prov_errno),
			err_entry->prov_errno);
		efa_base_ep_write_eq_error(base_ep, err_entry->err, err_entry->prov_errno);
	}
}

#endif
