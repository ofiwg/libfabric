/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef _EFA_PROTO_EP_H
#define _EFA_PROTO_EP_H

#include <ctype.h>
#include "efa.h"
#include "efa_tp.h"
#include "efa_proto_peer.h"
#include "efa_proto_av.h"
#include "efa_base_ep.h"
#include "efa_cacheline.h"
#include "efa_proto_rxe_map.h"
#include "efa_proto_mr.h"
#include "efa_proto_domain.h"
#include "ofi_indexer.h"
#include "efa_av_array.h"
#include "efa_thread_annotations.h"


/** @brief Information of a queued copy.
 *
 * This struct is used when receiving buffer is on device.
 * Under such circumstance, batching a series copies to
 * do them at the same time can avoid memory barriers between
 * copies, and improve performance.
 */
struct efa_proto_ep_queued_copy {
	struct efa_proto_pke *pkt_entry;
	char *data;
	size_t data_size;
	size_t data_offset;
};

/*
 * Upper bound of FI_EFA_MAX_QUEUED_COPY, and the capacity of queued_copy_vec.
 */
#define EFA_PROTO_MAX_QUEUED_COPY (8)

/*
 * Entries the readcopy packet pool starts at and grows by.
 */
#define EFA_PROTO_READCOPY_POOL_CHUNK_SIZE (256)

/*
 * The default memory alignment
 */
#define EFA_PROTO_EP_DEFAULT_MEMORY_ALIGNMENT (8)

/*
 * The CUDA memory alignment
 */
#define EFA_PROTO_EP_CUDA_MEMORY_ALIGNMENT (64)

/*
 * The alignment to support in-order aligned ops.
 */
#define EFA_PROTO_EP_IN_ORDER_ALIGNMENT (128)

/**
 * Max number of opes queued before handshake is made
 * with their peers. This cnt is per EP.
 */
#define EFA_PROTO_MAX_QUEUED_OPE_BEFORE_HANDSHAKE (16)

#define EFA_PROTO_EP_MIN_PEER_POOL_SIZE (1024)

#define EFA_PROTO_ATOMIC_ORDER_MASK                 \
	(FI_ORDER_ATOMIC_RAR | FI_ORDER_ATOMIC_RAW | \
	 FI_ORDER_ATOMIC_WAR | FI_ORDER_ATOMIC_WAW)

/**
 * @brief Which request packets go through the peer's receive window.
 *
 * Derived from tx_attr/rx_attr->msg_order, which is fixed at endpoint open.
 * RTM is ordered under FI_ORDER_SAS and RTA under any FI_ORDER_ATOMIC_* bit.
 */
enum efa_proto_order_mode {
	/* RTM and RTA are both ordered */
	EFA_PROTO_ORDER_ALL = 0,
	/* only RTM is ordered, RTA leaves a processed marker in the window */
	EFA_PROTO_ORDER_RTM_ONLY,
	/* only RTA is ordered, RTM leaves a processed marker in the window */
	EFA_PROTO_ORDER_RTA_ONLY,
	/* neither is ordered, the receive window is not used */
	EFA_PROTO_ORDER_NONE,
};

struct efa_proto_ep {
	/* cache line 1 start */
	/* cache line 2-10 starts inside following struct */
	/* shared fast path fields */
	struct efa_base_ep base_ep;

	/* outstanding ops are tracked in base_ep.ope_list */
	/* number of outstanding tx ops on efa device */
	size_t efa_outstanding_tx_ops;
	size_t efa_rnr_queued_pkt_cnt;
	/* rx/tx queue size of core provider */
	size_t efa_max_outstanding_tx_ops;
	/* buffer pool for send */
	struct ofi_bufpool *efa_tx_pkt_pool;
	/* Work arrays for posting send packets, to avoid stack allocation */
	struct efa_proto_pke **send_pkt_entry_vec;
	size_t send_pkt_entry_vec_size;

	/* cache line 11 start */
	_Alignas(EFA_CACHELINE_SIZE) struct ofi_genlock srx_lock;

	/* cache line 12 start */
	struct fid_ep *peer_srx_ep; /* support sharing receive context with peer providers */
	size_t max_data_payload_size;
	int	hmem_p2p_opt; /* what to do for hmem transfers */
	bool cuda_api_permitted; /**< whether end point is permitted to call CUDA API */
	bool sendrecv_in_order_aligned_128_bytes; /**< whether to support in order send/recv of each aligned 128 bytes memory region */
	/* tx fast path fields */
	bool homogeneous_peers; /* peers always support the same capabilities in extra_info as this ep */
	/**
	 * Whether an old peer with the same EP configuration could have
	 * use_zcpy_rx=1. Used to enforce handshake before sending, so we
	 * can discover the peer's user_recv_qp for backwards compatibility.
	 */
	bool peer_may_have_zcpy_rx;
	/* use_device_rdma:
	   Can be set via fi_setopt in API >= 1.18.
	   User can override default and setopt using environment variable FI_EFA_USE_DEVICE_RDMA (any API version)
	   When environment sets to true abort() if no hardware support.
	   When setopt sets to true, return error if no hardware support.
	   When setopt attempts to conflict with environment variable, return error.
	   Defaults to true when hardware allows.
	*/
	bool use_device_rdma;
	/* fi_addr-indexed map from this endpoint to its explicit AV peers.
	 * Peers are allocated from efa_proto_peer_pool and the map holds
	 * pointers to them. */
	struct efa_av_array *fi_addr_to_peer_map;
	size_t mtu_size;
	/* shm provider fid */
	struct fid_ep *shm_ep;
	size_t *send_pkt_entry_vec_data_sizes;
	/* progress fast path fields */
	/* cache line 13 start */
	/*
	 * Number of RX packets to be posted by progress engine for EFA device.
	 * It exists because posting RX packets by bulk is more efficient.
	 */
	size_t efa_rx_pkts_to_post;
	/*
	 * number of posted RX packets for EFA device
	 */
	size_t efa_rx_pkts_posted;

	/*
	 * Number of RX packets that are held (not released) by progress engine
	 * due to queued hmem copy or local read.
	 */
	size_t efa_rx_pkts_held;
	/* buffer pool for recv */
	struct ofi_bufpool *efa_rx_pkt_pool;
	struct efa_proto_pke **pke_vec;
	struct dlist_entry entry;
	/* Applicaiton's message prefix size. */
	size_t msg_prefix_size;

	/* cache line 14 start */
	/* queued op entries */
	struct dlist_entry ope_queued_list;
	/* tx/rx_entries used by long CTS msg/write/read protocol which have data to be sent */
	struct dlist_entry ope_longcts_send_list;
	/* list of #efa_proto_peer that are in backoff due to RNR */
	struct dlist_entry peer_backoff_list;
	/* list of #efa_proto_peer that will retry posting handshake pkt */
	struct dlist_entry handshake_queued_peer_list;

	/* cache line 15 start */
	/* linked into efa_proto_cq->progress_ep_list when this EP has queued work */
	struct dlist_entry progress_ep_entry
		OFI_TSA_GUARDED_BY(efa_progress_ep_list_lock_sym);
	/* whether this EP is on the CQ's progress_ep_list */
	bool needs_progress;
	int rx_readcopy_pkt_pool_used;
	int rx_readcopy_pkt_pool_max_used;
	int queued_copy_num;
	int blocking_copy_rxe_num; /* number of RX entries that are using gdrcopy/cudaMemcpy */
	/* checked per received RTM/RTA to pick the reorder path */
	enum efa_proto_order_mode order_mode;
	/* track operations with posted packets to ack a remote */
	struct dlist_entry ope_posted_ack_list;
	/* staging area for unexpected and out-of-order packets */
	struct ofi_bufpool *rx_unexp_pkt_pool;
	/* cache line 16 start */
	struct ofi_bufpool *rx_ooo_pkt_pool;
	/* staging area for read copy */
	struct ofi_bufpool *rx_readcopy_pkt_pool;
	/* data structure to maintain overflow pke linked list entry */
	struct ofi_bufpool *overflow_pke_pool;
	/* data structure to maintain pkt rx map */
	struct ofi_bufpool *map_entry_pool;
	/*
	 * buffer pool for atomic response data, used by
	 * emulated fetch and compare atomic.
	 */
	struct ofi_bufpool *rx_atomrsp_pool;
	/* cache line 17-20 starts inside following array */
	struct efa_proto_ep_queued_copy queued_copy_vec[EFA_PROTO_MAX_QUEUED_COPY];
	/* slow path fields */
	/* threshold to release multi_recv buffer */
	size_t min_multi_recv_size;
	size_t inject_tagged_size;	/**< #FI_OPT_INJECT_TAGGED_SIZE */
	/* Application requested resource management support */
	int handle_resource_management;
	/* list of pre-posted recv buffers */
	struct dlist_entry rx_posted_buf_list;
	/* shm_info: fi_info used to create shm_ep */
	struct fi_info *shm_info;
	/* self_ah necessary for local reads when application does not insert
	 * its own address into the AV */
	struct efa_ah *self_ah;

	/* per-version extra feature/request flag */
	uint64_t extra_info[EFA_PROTO_MAX_NUM_EXINFO];

	/* shm srx fid (shm-owned) */
	struct fid_ep *shm_srx;
	/* shm peer_srx (efa-owned) */
	struct fid_peer_srx *shm_peer_srx;

	size_t max_tagged_size;		/**< #FI_OPT_MAX_TAGGED_SIZE */
	size_t max_atomic_size;		/**< #FI_OPT_MAX_ATOMIC_SIZE */
	size_t inject_atomic_size;	/**< #FI_OPT_INJECT_ATOMIC_SIZE */

	/* rx/tx queue size of core provider */
	size_t efa_max_outstanding_rx_ops;

	/* Resource management flag */
	uint64_t rm_full;

	/* Serializes configuration-path ep-level operations. */
	_Alignas(EFA_CACHELINE_SIZE) struct ofi_genlock ctrl_lock;

	/* the count of opes queued before handshake is made with their peers */
	size_t ope_queued_before_handshake_cnt;

	/* fi_addr-indexed map from this endpoint to its implicit AV peers.
	 * Peers are allocated from efa_proto_peer_pool and the map holds
	 * pointers to them. */
	struct efa_av_array *fi_addr_to_peer_map_implicit;
	struct ofi_bufpool *efa_proto_peer_pool;

	/* buffer pool for peer reorder circular buffer */
	struct ofi_bufpool *peer_robuf_pool;

	bool shm_permitted; /* Whether the endpoint is allowed to use shared memory for intra-node communication */

	bool write_in_order_aligned_128_bytes; /**< whether to support in order write of each aligned 128 bytes memory region */

#if ENABLE_DEBUG
	/* buffer pool for packet debug info */
	struct ofi_bufpool *pke_debug_info_pool;
	/* tx/rx_entries waiting to receive data in
         * long CTS msg/read/write protocols */
	struct dlist_entry ope_recv_list;
	/* counter tracking ope_recv_list */
	size_t pending_recv_counter;

	/* rx packets being processed or waiting to be processed */
	struct dlist_entry rx_pkt_list;

	/* tx packets waiting for send completion */
	struct dlist_entry tx_pkt_list;

	size_t efa_total_posted_tx_ops;
	size_t send_comps;
	size_t recv_comps;
#endif
};

int efa_proto_ep_flush_queued_blocking_copy_to_hmem(struct efa_proto_ep *ep);

void efa_proto_ep_progress_peers_and_queues(struct efa_proto_ep *ep)
	OFI_TSA_REQUIRES(efa_progress_ep_list_lock_sym, efa_srx_lock_sym);

void efa_proto_ep_enqueue_progress_list(struct efa_proto_ep *ep);

void efa_proto_ep_dequeue_progress_list(struct efa_proto_ep *ep)
	OFI_TSA_REQUIRES(efa_srx_lock_sym);

void efa_proto_ep_purge_queued_blocking_copy_impl(
	struct efa_proto_ope *ope, struct efa_proto_recv_progress *receiver);

/**
 * @brief Purge the queued blocking copies of a releasing ope and return its
 * blocking copy slot, if it holds either
 *
 * @param[in,out] ope ope being released
 * @param[in,out] receiver the receiver of @p ope
 */
static inline void efa_proto_ep_purge_queued_blocking_copy(
	struct efa_proto_ope *ope, struct efa_proto_recv_progress *receiver)
{
	if (OFI_UNLIKELY(receiver->bytes_queued_blocking_copy ||
			 receiver->cuda_copy_method ==
				 EFA_PROTO_CUDA_COPY_BLOCKING))
		efa_proto_ep_purge_queued_blocking_copy_impl(ope, receiver);
}

#define efa_proto_rx_flags(efa_proto_ep) ((efa_proto_ep)->base_ep.util_ep.rx_op_flags)
#define efa_proto_tx_flags(efa_proto_ep) ((efa_proto_ep)->base_ep.util_ep.tx_op_flags)

struct efa_ep_addr *efa_proto_ep_raw_addr(struct efa_proto_ep *ep);

struct efa_proto_peer *efa_proto_ep_get_peer_explicit(struct efa_proto_ep *ep, fi_addr_t addr);

int32_t efa_proto_ep_get_peer_ahn(struct efa_proto_ep *ep, fi_addr_t addr);

struct efa_proto_peer *efa_proto_ep_get_peer_implicit_unsafe(struct efa_proto_ep *ep,
							 fi_addr_t addr)
	OFI_TSA_REQUIRES(efa_util_domain_lock_sym, efa_implicit_av_lock_sym);

int efa_proto_ep_peer_map_init(struct efa_av_array **arr);

struct efa_proto_peer *efa_proto_ep_peer_map_lookup(struct efa_av_array *arr, fi_addr_t addr);

int efa_proto_ep_peer_map_insert(struct efa_av_array *arr, fi_addr_t addr, struct efa_proto_peer *peer)
	OFI_TSA_REQUIRES(efa_ctrl_lock_sym);

struct efa_proto_peer *efa_proto_ep_peer_map_remove(struct efa_av_array *arr, fi_addr_t addr)
	OFI_TSA_REQUIRES(efa_ctrl_lock_sym);

struct efa_proto_ope *efa_proto_ep_alloc_rxe(struct efa_proto_ep *ep,
					     struct efa_proto_peer *peer,
					     uint32_t op,
					     struct efa_proto_iface *proto);

/**
 * @brief resolve a txe id, rejecting one that no longer names its own txe
 *
 * A txe id is only a hint until it is checked. The pool slot it names is
 * handed to an unrelated transfer as soon as the original txe is released, so
 * an id that outlived its txe must be rejected rather than applied to the
 * slot's new occupant. This is the only way to turn a txe id off the wire
 * into a txe, since resolving one without checking the generation would
 * discard the very bits that catch a recycled slot.
 *
 * @param[in] ep	endpoint that created @p txe_id
 * @param[in] txe_id	txe id read out of a received packet
 * @return the txe that created @p txe_id, or NULL if it is no longer live
 */
static inline struct efa_proto_ope *
efa_proto_ep_live_txe_from_id(struct efa_proto_ep *ep, uint32_t txe_id)
{
	struct efa_proto_ope *txe;
	size_t index;

	if (txe_id == EFA_PROTO_OPE_ID_INVALID || efa_proto_ope_id_is_rxe(txe_id)) {
		EFA_DBG(FI_LOG_EP_DATA,
			"ep %p: txe id %u does not name a txe\n", ep, txe_id);
		return NULL;
	}

	index = efa_proto_txe_id_index(txe_id);
	if (!ofi_bufpool_ibuf_is_valid(ep->base_ep.txe_pool, index)) {
		EFA_DBG(FI_LOG_EP_DATA,
			"ep %p: txe id %u names txe pool slot %zu, which holds no txe\n",
			ep, txe_id, index);
		return NULL;
	}

	txe = ofi_bufpool_get_ibuf(ep->base_ep.txe_pool, index);
	assert(txe->type == EFA_PROTO_TXE);

	if (txe->gen != efa_proto_txe_id_gen(txe_id)) {
		EFA_DBG(FI_LOG_EP_DATA,
			"ep %p: txe id %u is from generation %u, but txe pool slot %zu is on generation %u\n",
			ep, txe_id, efa_proto_txe_id_gen(txe_id), index,
			(unsigned) txe->gen);
		return NULL;
	}

	return txe;
}

/**
 * @brief look up the ope named by an ope id the peer echoed back
 *
 * The two pools have independent index spaces, so the pool comes from the
 * id's own tag.
 *
 * @param[in] ep	endpoint that minted @p ope_id
 * @param[in] ope_id	ope id read out of a received packet
 * @return the ope named by @p ope_id
 */
static inline struct efa_proto_ope *
efa_proto_ep_get_ope_from_ope_id(struct efa_proto_ep *ep, uint32_t ope_id)
{
	size_t index;

	if (efa_proto_ope_id_is_rxe(ope_id)) {
		index = efa_proto_rxe_id_index(ope_id);
		assert(ofi_bufpool_ibuf_is_valid(ep->base_ep.rxe_pool, index));
		return ofi_bufpool_get_ibuf(ep->base_ep.rxe_pool, index);
	}

	index = efa_proto_txe_id_index(ope_id);
	assert(ofi_bufpool_ibuf_is_valid(ep->base_ep.txe_pool, index));
	return ofi_bufpool_get_ibuf(ep->base_ep.txe_pool, index);
}

/**
 * @brief resolve an ope id, rejecting one that no longer names its own ope
 *
 * Same contract as efa_proto_ep_live_txe_from_id(), for the ids whose pool is
 * only known from the tag. An rxe id carries no generation, so its pool slot
 * is only checked for still holding a live rxe.
 *
 * @param[in] ep	endpoint that created @p ope_id
 * @param[in] ope_id	ope id read out of a received packet
 * @return the ope that created @p ope_id, or NULL if it is no longer live
 */
static inline struct efa_proto_ope *
efa_proto_ep_live_ope_from_id(struct efa_proto_ep *ep, uint32_t ope_id)
{
	struct efa_proto_ope *ope;
	size_t index;

	if (!efa_proto_ope_id_is_rxe(ope_id))
		return efa_proto_ep_live_txe_from_id(ep, ope_id);

	index = efa_proto_rxe_id_index(ope_id);
	if (!ofi_bufpool_ibuf_is_valid(ep->base_ep.rxe_pool, index)) {
		EFA_DBG(FI_LOG_EP_DATA,
			"ep %p: rxe id %u names rxe pool slot %zu, which holds no rxe\n",
			ep, ope_id, index);
		return NULL;
	}

	ope = ofi_bufpool_get_ibuf(ep->base_ep.rxe_pool, index);
	assert(ope->type == EFA_PROTO_RXE);

	return ope;
}

void efa_proto_ep_record_tx_op_submitted(struct efa_proto_ep *ep, struct efa_proto_pke *pkt_entry);

void efa_proto_ep_record_tx_op_completed(struct efa_proto_ep *ep, struct efa_proto_pke *pkt_entry);

static inline int efa_proto_ep_need_sas(struct efa_proto_ep *ep)
{
	return ((ep->base_ep.info->tx_attr->msg_order & FI_ORDER_SAS) || (ep->base_ep.info->rx_attr->msg_order & FI_ORDER_SAS));
}

/**
 * @brief Get the ordering mode of an endpoint from its msg_order
 *
 * RTM is ordered under FI_ORDER_SAS, RTA under any FI_ORDER_ATOMIC_* bit.
 *
 * @param[in]	ep	endpoint, with base_ep.info set
 * @return	the ordering mode
 */
static inline enum efa_proto_order_mode
efa_proto_ep_get_order_mode(struct efa_proto_ep *ep)
{
	uint64_t msg_order = ep->base_ep.info->tx_attr->msg_order |
			     ep->base_ep.info->rx_attr->msg_order;
	bool order_rtm = msg_order & FI_ORDER_SAS;
	bool order_rta = msg_order & EFA_PROTO_ATOMIC_ORDER_MASK;

	if (order_rtm && order_rta)
		return EFA_PROTO_ORDER_ALL;
	if (order_rtm)
		return EFA_PROTO_ORDER_RTM_ONLY;
	if (order_rta)
		return EFA_PROTO_ORDER_RTA_ONLY;
	return EFA_PROTO_ORDER_NONE;
}

/* Initialization functions */
int efa_proto_ep_open(struct fid_domain *domain, struct fi_info *info,
		    struct fid_ep **ep, void *context);

struct efa_proto_peer;

void efa_proto_ep_queue_rnr_pkt(struct efa_proto_ep *ep, struct efa_proto_pke *pkt_entry);

ssize_t efa_proto_ep_post_queued_pkts(struct efa_proto_ep *ep,
				    struct dlist_entry *pkts);

/**
 * @brief Get memory alignment for given ep and hmem iface
 *
 * @param ep efa proto ep
 * @param iface hmem iface
 * @return size_t the memory alignment
 */
static inline size_t efa_proto_ep_get_memory_alignment(struct efa_proto_ep *ep,
						     enum fi_hmem_iface iface)
{
	size_t memory_alignment = EFA_PROTO_EP_DEFAULT_MEMORY_ALIGNMENT;

	if (ep->sendrecv_in_order_aligned_128_bytes) {
		memory_alignment = EFA_PROTO_EP_IN_ORDER_ALIGNMENT;
	} else if (iface == FI_HMEM_CUDA) {
		memory_alignment = EFA_PROTO_EP_CUDA_MEMORY_ALIGNMENT;
	}

	return memory_alignment;
}

static inline
struct efa_domain *efa_proto_ep_domain(struct efa_proto_ep *ep)
{
	return container_of(ep->base_ep.util_ep.domain, struct efa_domain, util_domain);
}

static inline
struct efa_proto_domain *efa_proto_ep_proto_domain(struct efa_proto_ep *ep)
{
	return (struct efa_proto_domain *) efa_proto_ep_domain(ep);
}

void efa_proto_ep_post_internal_rx_pkts(struct efa_proto_ep *ep)
	OFI_TSA_REQUIRES(efa_srx_lock_sym);

int efa_proto_ep_bulk_post_internal_rx_pkts(struct efa_proto_ep *ep)
	OFI_TSA_REQUIRES(efa_srx_lock_sym);

/*
 * @brief: check whether we should use p2p for this transaction
 *
 * @param[in]	ep	efa_proto_ep
 * @param[in]	efa_mr	memory registration struct
 *
 * @return: 0 if p2p should not be used, 1 if it should, and negative FI code
 * if the transfer should fail.
 */
static inline
int efa_proto_ep_use_p2p_for_mr(struct efa_proto_ep *efa_proto_ep, struct efa_mr *efa_mr)
{
	/*
	 * P2P is always available for host memory (Unregistered buffer will be
	 * regarded as host memory as EFA provider requires FI_MR_HMEM)
	 */
	if (!efa_mr || efa_mr->iface == FI_HMEM_SYSTEM)
		return 1;

	if (g_efa_hmem_info[efa_mr->iface].p2p_supported_by_device)
		return (efa_proto_ep->hmem_p2p_opt != FI_HMEM_P2P_DISABLED);

	if (efa_proto_ep->hmem_p2p_opt == FI_HMEM_P2P_REQUIRED) {
		EFA_WARN(FI_LOG_EP_CTRL,
			 "Peer to peer support is currently required, but not available.\n");
		return -FI_ENOSYS;
	}

	return 0;
}

/**
 * @brief Check whether p2p can be used for every iov of a transfer.
 *
 * An RDMA based protocol reaches every iov, so p2p must be usable for all of
 * them, not only the first.
 *
 * @return: 0 if p2p should not be used, 1 if it should, and negative FI code
 * if the transfer should fail.
 */
static inline
int efa_proto_ep_use_p2p_for_iovs(struct efa_proto_ep *efa_proto_ep,
				  void **desc, size_t iov_count)
{
	int ret, use_p2p = 1;
	size_t i;

	for (i = 0; i < iov_count; i++) {
		ret = efa_proto_ep_use_p2p_for_mr(efa_proto_ep, desc[i]);
		if (ret < 0)
			return ret;
		use_p2p &= ret;
	}

	return use_p2p;
}

/**
 * @brief Endpoint-level p2p capability check.
 *
 * Unlike efa_proto_ep_use_p2p_for_mr() which checks a specific memory
 * registration, this function checks the general endpoint-level p2p
 * capability without per-MR granularity. It is used to determine what
 * to advertise in the handshake (peer's view of our p2p capability)
 * and to check the peer's p2p capability for homogeneous/self peers.
 *
 * Returns true if FI_HMEM is not requested (all buffers are system memory),
 * or if hmem_p2p_opt is not DISABLED (device has p2p support).
 *
 * @param[in] ep	efa_proto_ep
 * @return bool		Whether the endpoint supports p2p
 */
static inline
bool efa_proto_ep_use_p2p(struct efa_proto_ep *ep)
{
	return !(ep->base_ep.info->caps & FI_HMEM) ||
	       (ep->hmem_p2p_opt != FI_HMEM_P2P_DISABLED);
}

/**
 * @brief Check whether both local and remote sides support p2p for one-sided RMA.
 *
 * For one-sided fi_read/fi_write, there is no NACK fallback. The sender must
 * know upfront that both sides can do p2p.
 *
 * use_p2p is a per-MR level check that reflects whether the specific local
 * buffer is NIC-accessible. It is always checked first as the authoritative
 * local gating condition.
 *
 * The ep/peer level p2p (efa_proto_ep_support_p2p / peer->p2p_supported) is
 * a best-effort check that lacks per-buffer granularity — it reflects the
 * general capability advertised during handshake.
 *
 * @param[in] ep	Endpoint
 * @param[in] peer	Peer
 * @param[in] use_p2p	Per-MR local p2p availability
 * @return bool		Whether both sides support p2p
 */
static inline
bool efa_both_support_p2p(struct efa_proto_ep *ep, struct efa_proto_peer *peer,
			  bool use_p2p)
{
	if (!use_p2p)
		return false;

	if (ep->homogeneous_peers || peer->is_self)
		return efa_proto_ep_use_p2p(ep);

	assert(peer->flags & EFA_PROTO_PEER_HANDSHAKE_RECEIVED);
	return peer->p2p_supported;
}

/*
 * @brief: check whether RDMA read is allowed and supported.
 *
 * @param[in]	endpoint	struct efa_proto_ep*
 *
 * @return: true if rdma read is supported. false otherwise.
 */
static inline
bool efa_proto_ep_support_rdma_read(struct efa_proto_ep *ep)
{
	if (!ep->use_device_rdma)
		return false;
	return efa_proto_ep_domain(ep)->device->device_caps & EFADV_DEVICE_ATTR_CAPS_RDMA_READ;
}

/**
 * @brief determine if both peers support RDMA read
 *
 * This function can only return true if a handshake packet has already
 * been exchanged and the peer set the EFA_PROTO_EXTRA_FEATURE_RDMA_READ flag.
 * @params[in]		ep		Endpoint for communication with peer
 * @params[in]		peer		An EFA peer
 * @return		boolean		both self and peer support RDMA read
 */
static inline
bool efa_both_support_rdma_read(struct efa_proto_ep *ep, struct efa_proto_peer *peer)
{
	return efa_proto_ep_support_rdma_read(ep) &&
	       efa_proto_peer_support_rdma_read(peer);
}

/**
 * @brief Whether what @peer supports is still unknown to @ep: it is not @ep
 * itself, peers are not declared homogeneous, and its handshake has not
 * arrived. A protocol that depends on the peer's capabilities, such as RDMA
 * read, cannot be chosen until then.
 */
static inline
bool efa_proto_ep_peer_needs_handshake(struct efa_proto_ep *ep,
				       struct efa_proto_peer *peer)
{
	return !ep->homogeneous_peers && !peer->is_self &&
	       !(peer->flags & EFA_PROTO_PEER_HANDSHAKE_RECEIVED);
}

/**
 * @brief Determine interoperability for RDMA read between peers
 *
 * RDMA read is currently not interoperable between all EFA platforms; older
 * platforms cannot fully interoperate with newer platforms. The platform
 * version can be inferred from ibv_device_attr.vendor_part_id (see
 * ibv_query_device(3)).
 *
 * In this context, version 0xEFA0 is considered "older", while versions 0xEFA1+
 * are considered "newer"
 *
 * @todo Either:
 * - Refactor this logic if the interoperability is ever reported
 *   directly via firmware or rdma-core
 * - Remove altogether if RDMA read becomes interoperable between all EFA
 *   platforms
 *
 * @param[in]	ep	Endpoint for communication with peer
 * @param[in]	peer	An EFA peer
 *
 * @return true if peers can interoperate via RDMA read; false otherwise
 */
static inline
bool efa_proto_interop_rdma_read(struct efa_proto_ep *ep, struct efa_proto_peer *peer)
{
	uint32_t ep_dev_ver, peer_dev_ver;

	if (ep->homogeneous_peers || peer->is_self)
		return efa_proto_ep_support_rdma_read(ep);

	if (!efa_both_support_rdma_read(ep, peer))
		return false;

	ep_dev_ver = efa_proto_ep_domain(ep)->device->ibv_attr.vendor_part_id;
	peer_dev_ver = peer->device_version;

	return (ep_dev_ver == 0xEFA0) ? (peer_dev_ver == 0xEFA0) : (peer_dev_ver != 0xEFA0);
}

/*
 * @brief: check whether the endpoint supports rdma write
 *
 * @param[in]	endpoint	struct efa_proto_ep*
 *
 * @return: true if rdma write is supported. false otherwise.
 */
static inline
bool efa_proto_ep_support_rdma_write(struct efa_proto_ep *ep)
{
	if (!ep->use_device_rdma)
		return false;

#if HAVE_CAPS_RDMA_WRITE
	return efa_proto_ep_domain(ep)->device->device_caps & EFADV_DEVICE_ATTR_CAPS_RDMA_WRITE;
#else
	return false;
#endif
}

/**
 * @brief determine if both peers support RDMA write
 *
 * This function can only return true if peers are homogeneous, or
 * a handshake packet has already been exchanged and the peer set
 * the EFA_PROTO_EXTRA_FEATURE_RDMA_WRITE flag.
 * @params[in]		ep		Endpoint for communication with peer
 * @params[in]		peer		An EFA peer
 * @return		boolean		both self and peer support RDMA write
 */
static inline
bool efa_both_support_rdma_write(struct efa_proto_ep *ep, struct efa_proto_peer *peer)
{
	return efa_proto_ep_support_rdma_write(ep) &&
	       (ep->homogeneous_peers || peer->is_self || efa_proto_peer_support_rdma_write(peer));
}

/**
 * @brief determine if the peer expects zero-copy data transfer
 *
 * This is used for backwards compatibility with older peers that have
 * zero-copy receive enabled. When the peer advertises USER_RECV_QP,
 * we must send headerless eager RTM packets to the peer's user_recv_qp.
 *
 * @params[in]		peer		An EFA peer
 * @return		boolean		peer expects zero-copy data transfer
 */
static inline
bool efa_proto_peer_expects_zero_hdr_data_transfer(struct efa_proto_peer *peer)
{
	return (peer->extra_info[0] & EFA_PROTO_EXTRA_FEATURE_REQUEST_USER_RECV_QP);
}

/**
 * @brief check whether endpoint was configured with FI_RMA capability
 * @return -FI_EOPNOTSUPP if FI_RMA wasn't requested, 0 if it was.
 */
static inline int efa_proto_ep_cap_check_rma(struct efa_proto_ep *ep) {
	if ((ep->base_ep.info->caps & FI_RMA) == FI_RMA)
		return 0;
	EFA_WARN_ONCE(FI_LOG_EP_DATA, "Operation requires FI_RMA capability, which was not requested.\n");
	return -FI_EOPNOTSUPP;
}

/**
 * @brief check whether endpoint was configured with FI_ATOMIC capability
 * @return -FI_EOPNOTSUPP if FI_ATOMIC wasn't requested, 0 if it was.
 */
static inline int efa_proto_ep_cap_check_atomic(struct efa_proto_ep *ep) {
	if ((ep->base_ep.info->caps & FI_ATOMIC) == FI_ATOMIC)
		return 0;
	EFA_WARN_ONCE(FI_LOG_EP_DATA, "Operation requires FI_ATOMIC capability, which was not requested.\n");
	return -FI_EOPNOTSUPP;
}

/**
 * @brief Get the peer_srx from ep
 *
 * @param ep efa proto endpoint
 * @return struct fid_peer_srx* a ptr to the peer srx
 */
static inline struct fid_peer_srx *efa_proto_ep_get_peer_srx(struct efa_proto_ep *ep)
{
	return container_of(ep->peer_srx_ep, struct fid_peer_srx, ep_fid);
}

static inline struct util_srx_ctx *efa_proto_ep_get_peer_srx_ctx(struct efa_proto_ep *ep)
{
	return (struct util_srx_ctx *) ep->peer_srx_ep->fid.context;
}

ssize_t efa_proto_ep_trigger_handshake(struct efa_proto_ep *ep, struct efa_proto_peer *peer);

ssize_t efa_proto_ep_post_handshake(struct efa_proto_ep *ep, struct efa_proto_peer *peer);

int efa_proto_ep_enforce_handshake_for_txe(struct efa_proto_ep *ep, struct efa_proto_ope *txe);

void efa_proto_ep_post_handshake_or_queue(struct efa_proto_ep *ep,
				     struct efa_proto_peer *peer);

static inline int efa_proto_attempt_to_sync_memops_iov(struct efa_proto_ep *ep, struct iovec *iov, void **desc, int num_desc)
{
	int err = 0, i;
	struct efa_proto_mr *efa_proto_mr;

	if (!desc)
		return err;

	if (OFI_UNLIKELY(ep->cuda_api_permitted)) {
		for (i = 0; i < num_desc; i++) {
			efa_proto_mr = (struct efa_proto_mr *) desc[i];
			if (efa_proto_mr && efa_proto_mr->needs_sync) {
				err = efa_hmem_set_sync_memops(
					iov[i].iov_base, efa_proto_mr->device);
				if (err) {
					EFA_WARN(FI_LOG_MR,
						 "Unable to set memops for "
						 "cuda ptr %p\n",
						 iov[i].iov_base);
					return err;
				}
				efa_proto_mr->needs_sync = false;
			}
		}
	}

	return err;
}

static inline int efa_proto_attempt_to_sync_memops_ioc(struct efa_proto_ep *ep, struct fi_ioc *ioc, void **desc, int num_desc)
{
	int err = 0, i;
	struct efa_proto_mr *efa_proto_mr;

	if (!desc)
		return err;

	if (OFI_UNLIKELY(ep->cuda_api_permitted)) {
		for (i = 0; i < num_desc; i++) {
			efa_proto_mr = (struct efa_proto_mr *) desc[i];
			if (efa_proto_mr && efa_proto_mr->needs_sync) {
				err = efa_hmem_set_sync_memops(
					ioc[i].addr, efa_proto_mr->device);
				if (err) {
					EFA_WARN(FI_LOG_MR,
						 "Unable to set memops for "
						 "cuda ptr %p\n",
						 ioc[i].addr);
					return err;
				}
				efa_proto_mr->needs_sync = false;
			}
		}
	}

	return err;
}

static inline
bool efa_proto_ep_support_unsolicited_write_recv(struct efa_proto_ep *ep)
{
	return ep->extra_info[0] & EFA_PROTO_EXTRA_FEATURE_UNSOLICITED_WRITE_RECV;
}

bool efa_proto_ep_has_unfinished_send(struct efa_proto_ep *efa_proto_ep);

void efa_proto_ep_wait_send(struct efa_proto_ep *efa_proto_ep);

/* Macro for getting local endpoint address string */
#define EFA_PROTO_GET_EP_ADDR_STR(ep, ep_addr_str) \
	char ep_addr_str[OFI_ADDRSTRLEN] = {0}; \
	efa_base_ep_raw_addr_str(&ep->base_ep, ep_addr_str, &(size_t){sizeof ep_addr_str});

static inline
fi_addr_t efa_proto_ep_get_explicit_shm_fi_addr(struct efa_proto_ep *ep, fi_addr_t addr)
{
	struct efa_av_entry *entry;

	entry = efa_av_addr_to_entry(ep->base_ep.av, addr);
	return entry ? container_of(entry, struct efa_proto_av_entry, efa_av_entry)->shm_fi_addr : FI_ADDR_NOTAVAIL;
}

static inline size_t efa_proto_ep_get_available_tx_pkts(struct efa_proto_ep *ep)
{
	return ep->efa_max_outstanding_tx_ops - ep->efa_outstanding_tx_ops -
	       ep->efa_rnr_queued_pkt_cnt;
}

/**
 * @brief minimum rx size of an efa-protocol endpoint
 *
 * In efa-protocol, up to FI_EFA_INTERNAL_RX_REFILL_THRESHOLD rx packets can
 * be waiting for refill and up to FI_EFA_MAX_QUEUED_COPY can be held for
 * batched hmem copy. The rx pool must hold at least that many, otherwise all
 * rx packets can be held or waiting for refill. There will be no RX WQEs
 * posted and peers get RNR forever.
 *
 * @return	minimum rx size
 */
static inline size_t efa_proto_ep_get_min_rx_size(void)
{
	return efa_env.internal_rx_refill_threshold + efa_env.max_queued_copy;
}

/**
 * @brief rx size of an efa-protocol endpoint
 *
 * Raise the requested rx size to at least efa_proto_ep_get_min_rx_size() and
 * cap it at the device limit.
 *
 * @param[in]	device_rx_size	rx size supported by the device
 * @param[in]	requested_rx_size	rx size requested by the app
 * @return	rx size of the endpoint
 */
static inline size_t efa_proto_ep_get_rx_size(size_t device_rx_size,
					    size_t requested_rx_size)
{
	return MIN(device_rx_size,
		   MAX(efa_proto_ep_get_min_rx_size(), requested_rx_size));
}

#endif
