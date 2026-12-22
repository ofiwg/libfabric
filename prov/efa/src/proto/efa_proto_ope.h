/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef _EFA_PROTO_OPE_H
#define _EFA_PROTO_OPE_H

#include <assert.h>
#include <stddef.h>
#include <ofi_proto.h>

#include "efa_proto_pke.h"
#include "efa_cacheline.h"

#define EFA_PROTO_IOV_LIMIT		(4)

struct efa_proto_atomic_rta;

/**
 * @brief EFA proto operation entry (ope) type
 */
enum efa_proto_ope_type {
	EFA_PROTO_TXE = 1, /**< this ope is for an TX operation */
	EFA_PROTO_RXE,     /**< this ope is for an RX operation */
};

/*
 * These values are serialized in efa_proto_peer_error_hdr
 * (emitter_ope_type), so they are wire format and may never change.
 */
static_assert(EFA_PROTO_TXE == 1 && EFA_PROTO_RXE == 2,
	      "efa_proto_ope_type values are serialized in efa_proto_peer_error_hdr");

/**
 * @brief EFA proto operation entry (ope)'s state
 */
enum efa_proto_ope_state {
	EFA_PROTO_TXE_REQ = 1,	/**< txe sending REQ packet */
	EFA_PROTO_OPE_SEND,	/**< ope sending data in progress */
	EFA_PROTO_RXE_INIT,	/**< rxe ready to recv RTM */
	EFA_PROTO_RXE_UNEXP,	/**< rxe unexp msg waiting for post recv */
	EFA_PROTO_RXE_MATCHED,	/**< rxe matched with RTM */
	EFA_PROTO_RXE_RECV,	/**< rxe large msg recv data pkts */
	EFA_PROTO_OPE_ERR, /*< ope is in error state */
};

/**
 * @brief basic information of an atomic operation
 * used by all 3 types of atomic operations: fetch, compare and write
 *
 * It is embedded at offset 448 of an atomic txe and 368 of an atomic rxe in
 * a release build. Its cache line comments count from its own start.
 */
struct efa_proto_atomic_hdr {
	/* cache line 1 start */
	/* shared fast path fields */
	/* atomic_op is different from tx_op */
	uint32_t atomic_op;
	uint32_t datatype;
};

/**
 * @brief extra information that is not included in fi_msg_atomic
 * used by fetch atomic and compare atomic.
 *     resp stands for response
 *     comp stands for compare
 *
 * It is embedded at offset 464 of an atomic txe in a release build. Its
 * cache line comments count from its own start.
 */
struct efa_proto_atomic_ex {
	/* cache line 1 start */
	/* shared fast path fields */
	struct iovec resp_iov[EFA_PROTO_IOV_LIMIT];
	/* cache line 2 start */
	void *result_desc[EFA_PROTO_IOV_LIMIT];
	int resp_iov_count;
	/* tx fast path fields */
	int comp_iov_count;
	/* cache line 3 starts inside following struct */
	struct iovec comp_iov[EFA_PROTO_IOV_LIMIT];
	/* cache line 4 starts inside following struct */
	void *compare_desc[EFA_PROTO_IOV_LIMIT];
};

/**
 * @brief how to copy data from bounce buffer to CUDA receive buffer
 */
enum efa_proto_cuda_copy_method {
	EFA_PROTO_CUDA_COPY_UNSPEC = 0,
	EFA_PROTO_CUDA_COPY_BLOCKING,   /** gdrcopy or cudaMemcpy */
	EFA_PROTO_CUDA_COPY_LOCALREAD   /** device driven copy by using local RDMA read */
};

/**
 * @brief EFA proto operation entry (ope)
 */
struct efa_proto_ope {
	/* cache line 1 start */
	/* shared fast path fields */
	EFA_CACHELINE_GROUP_BEGIN(pkt)
	/* enum efa_proto_ope_type */
	uint8_t type;
	/* enum efa_proto_ope_state */
	uint8_t state;
	uint8_t iov_count;
	/**
	 * @brief The REQ packet type selected for this ope.
	 */
	uint8_t req_pkt_type;
	/**
	 * @brief used by EFA provider to check status of an operation entry
	 * @details
	 * flags whose name started with EFA_PROTO_TXE or EFA_PROTO_RXE are
	 * applied (such as #EFA_PROTO_TXE_DELIVERY_COMPLETE_REQUESTED)
	 * on internal_flags, and is not visible from user.
	 * This flag is different from #cq_entry.flags, which is
	 * applied to CQ entry's returned to user.
	 */
	uint32_t internal_flags;
	struct efa_proto_iface *proto; /**< protocol of the operation */
	struct efa_proto_peer *peer;
	uint64_t total_len;
	uint32_t msg_id;
	uint32_t efa_outstanding_tx_ops;
	/** this ope's own id, from efa_proto_ope_get_ope_id() */
	uint32_t local_ope_id;
	EFA_CACHELINE_GROUP_END(pkt)
	/* cache line 2 starts inside following struct */
	EFA_CACHELINE_GROUP_BEGIN(iov)
	struct iovec iov[EFA_PROTO_IOV_LIMIT];
	/* queued_entry is linked with ope_queued_list in efa_proto_ep */
	struct dlist_entry queued_entry;
	EFA_CACHELINE_GROUP_END(iov)
	/* cache line 3 start */
	EFA_CACHELINE_GROUP_BEGIN(copy)
	struct fi_cq_tagged_entry cq_entry;
	EFA_CACHELINE_GROUP_END(copy)
	/* cache line 4 starts inside following struct */
	EFA_CACHELINE_GROUP_BEGIN(lists)
	void *desc[EFA_PROTO_IOV_LIMIT];
	/* ep_entry is linked to base_ep.ope_list */
	struct dlist_entry ep_entry;
	/* linked with tx/rxe_list in rdm_peer */
	struct dlist_entry peer_entry;
	/* Queued packets due to TX queue full or RNR backoff */
	struct dlist_entry queued_pkts;
	EFA_CACHELINE_GROUP_END(lists)
	/* cache line 5 start */
	EFA_CACHELINE_GROUP_BEGIN(ctsdata)
	/**
	 * Snapshots of each desc[i] efa_proto_mr generation counter,
	 * captured at dispatch time (and re-captured whenever desc[] is
	 * rewritten). Used by the data path to detect a closed MR.
	 */
	uint32_t desc_gen[EFA_PROTO_IOV_LIMIT];
	struct efa_proto_ep *ep;
	/* entry is linked with ope_longcts_send_list in efa_proto_ep */
	struct dlist_entry entry;
	uint8_t queued_ctrl_type;
	/**
	 * @brief generation of this pool slot
	 *
	 * Bumped on release and preserved across the release-time poisoning,
	 * so it tells this occupant of the slot from any earlier one. A pke
	 * snapshots it to catch a stale ope back-pointer, and a txe id carries
	 * it so a peer's id stops resolving once the slot moves on. That second
	 * use is not debug only, so this must stay correct in release builds.
	 */
	uint8_t gen;
	/* ofi_op_* */
	uint8_t op;
	/** the id of the peer's ope of the same transfer */
	uint32_t remote_ope_id;
	uint64_t fi_flags;
	EFA_CACHELINE_GROUP_END(ctsdata)
	/* cache line 6 starts inside following struct */
	EFA_CACHELINE_GROUP_BEGIN(mr)
	struct fid_mr *mr[EFA_PROTO_IOV_LIMIT];
	EFA_CACHELINE_GROUP_END(mr)
#if ENABLE_DEBUG
	/* slow path fields */
	/* linked with ope_recv_list in efa_proto_ep */
	struct dlist_entry pending_recv_entry;
#endif
};

EFA_ASSERT_SHARED_STRUCT_SIZE(struct dlist_entry, 2 * sizeof(void *));
EFA_ASSERT_SHARED_STRUCT_SIZE(struct fi_cq_tagged_entry,
			      2 * sizeof(void *) + sizeof(size_t) +
			      3 * sizeof(uint64_t));
EFA_ASSERT_FAST_PATH_MAX_CACHELINES(struct efa_proto_ope, mr, 6);
EFA_ASSERT_GROUP_MAX_CACHELINES(struct efa_proto_ope, pkt, type, 1);
EFA_ASSERT_GROUP_MAX_CACHELINES(struct efa_proto_ope, iov, iov, 2);
EFA_ASSERT_GROUP_MAX_CACHELINES(struct efa_proto_ope, copy, cq_entry, 1);
EFA_ASSERT_GROUP_MAX_CACHELINES(struct efa_proto_ope, lists, desc, 2);
EFA_ASSERT_GROUP_MAX_CACHELINES(struct efa_proto_ope, ctsdata, desc_gen, 1);
EFA_ASSERT_GROUP_MAX_CACHELINES(struct efa_proto_ope, mr, mr, 2);

/* Every bit set is reserved as an ope id that is never legal, so a peer-owned
 * id that has not been learned yet cannot be mistaken for a pool index. */
#define EFA_PROTO_OPE_ID_INVALID		UINT32_MAX

/* Bit 31 of an ope id tags the kind, set for a txe id and clear for an rxe id,
 * and the 31 bits below it carry the id. */
#define EFA_PROTO_OPE_ID_TAG		((uint32_t) 1 << 31)
#define EFA_PROTO_OPE_ID_MASK		(~EFA_PROTO_OPE_ID_TAG)

/* An rxe id spends the whole payload on its pool index, and its pool holds at
 * most as many entries as that payload can name. */
#define EFA_PROTO_RXE_POOL_MAX_CNT	((size_t) EFA_PROTO_OPE_ID_MASK + 1)

/* A txe id splits the payload: bits 21:0 are its pool index and bits 29:22 the
 * slot generation, which tells a live id from one that outlived the slot. That
 * leaves bit 30 unspent, which is what keeps a txe id clear of the sentinel. */
#define EFA_PROTO_TXE_ID_INDEX_BITS	(22)
#define EFA_PROTO_TXE_ID_INDEX_MASK \
	(((uint32_t) 1 << EFA_PROTO_TXE_ID_INDEX_BITS) - 1)
#define EFA_PROTO_TXE_ID_GEN_SHIFT	(EFA_PROTO_TXE_ID_INDEX_BITS)
/* the generation field is exactly as wide as ope::gen, so a generation always
 * fits the field it is shifted into and never needs masking on the way in */
#define EFA_PROTO_TXE_ID_GEN_MASK \
	((uint32_t) UINT8_MAX << EFA_PROTO_TXE_ID_GEN_SHIFT)
#define EFA_PROTO_TXE_POOL_MAX_CNT \
	((size_t) 1 << EFA_PROTO_TXE_ID_INDEX_BITS)

/* Default cap on concurrent tx operations, see FI_EFA_RDM_TXE_POOL_SIZE. */
/* TODO: lower this in the future. */
#define EFA_PROTO_TXE_POOL_SIZE_DEFAULT	EFA_PROTO_TXE_POOL_MAX_CNT

/* Entries the txe pool starts at and grows by. */
#define EFA_PROTO_TXE_POOL_CHUNK_SIZE	(8192)

static_assert((EFA_PROTO_OPE_ID_INVALID & EFA_PROTO_OPE_ID_TAG) != 0,
	      "the sentinel must be txe tagged so no rxe id can reach it");
static_assert(EFA_PROTO_RXE_POOL_MAX_CNT - 1 <= EFA_PROTO_OPE_ID_MASK,
	      "an rxe pool index must fit in the ope id payload");
static_assert((EFA_PROTO_TXE_ID_GEN_MASK & EFA_PROTO_TXE_ID_INDEX_MASK) == 0,
	      "a txe id's generation and index fields must not overlap");
static_assert((EFA_PROTO_OPE_ID_TAG | EFA_PROTO_TXE_ID_GEN_MASK |
	       EFA_PROTO_TXE_ID_INDEX_MASK) < EFA_PROTO_OPE_ID_INVALID,
	      "the largest txe id must stop short of the sentinel");
static_assert(EFA_PROTO_TXE_POOL_SIZE_DEFAULT <= EFA_PROTO_TXE_POOL_MAX_CNT,
	      "the default txe pool cap must fit in a txe id");
static_assert(sizeof(((struct efa_proto_ope *) NULL)->gen) == sizeof(uint8_t),
	      "the generation field must match the width of ope::gen");

/**
 * @brief The header of every rxe
 */
struct efa_proto_rxe {
	/* cache line 1 start */
	/* cache line 2-6 starts inside following struct */
	/* shared fast path fields */
	struct efa_proto_ope base;
	/** linked to ope_posted_ack_list in efa_proto_ep */
	struct dlist_entry ack_list_entry;
	/* progress fast path fields */
	/** error from posting the rxe's next CTS, or zero */
	int cts_post_err;
};

static inline struct efa_proto_rxe *efa_proto_rxe(struct efa_proto_ope *ope)
{
	assert(ope->type == EFA_PROTO_RXE);
	return (struct efa_proto_rxe *) ope;
}

/**
 * @brief Whether an rxe receives its data: a message or an emulated write
 */
static inline bool efa_proto_rxe_has_receiver(const struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	return rxe->op == ofi_op_msg || rxe->op == ofi_op_tagged ||
	       rxe->op == ofi_op_write;
}

/**
 * @brief The error from posting an rxe's next CTS, or zero
 */
static inline int efa_proto_rxe_cts_post_err(struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	return efa_proto_rxe(rxe)->cts_post_err;
}

/**
 * @brief The remote memory an ope writes, reads or applies an atomic to
 *
 * In a release build it is embedded at offset 344 of every RMA and atomic
 * txe and at offset 32 of a reader, so at 480 of a read message rxe and
 * 448 of a read write rxe. Its cache line comments count from its own
 * start.
 */
struct efa_proto_rma_target {
	/* cache line 1 start */
	/* shared fast path fields */
	size_t rma_iov_count;
	/* cache line 2 starts inside following struct */
	struct fi_rma_iov rma_iov[EFA_PROTO_IOV_LIMIT];
};

/**
 * @brief The progress of the RDMA reads an ope posts
 *
 * In a release build it is embedded at offset 448 of a device read txe and
 * at the start of a reader, so at 448 of a read message rxe and 416 of a
 * read write rxe. Its cache line comments count from its own start.
 */
struct efa_proto_read_progress {
	/* cache line 1 start */
	/* shared fast path fields */
	uint64_t bytes_read_completed;
	uint64_t bytes_read_submitted;
	uint64_t bytes_read_total_len;
	uint64_t bytes_read_offset;
};

/**
 * @brief The progress of the RDMA writes a txe posts
 *
 * In a release build it is embedded at offset 448 of a device write txe.
 * Its cache line comments count from its own start.
 */
struct efa_proto_write_progress {
	/* cache line 1 start */
	/* shared fast path fields */
	uint64_t bytes_write_completed;
	uint64_t bytes_write_total_len;
	/* tx fast path fields */
	uint64_t bytes_write_submitted;
};

/**
 * @brief The progress of an ope that sends its data as CTSDATA
 *
 * In a release build it is embedded at offset 352 of a long CTS message
 * txe, 448 of a long CTS write txe and 368 of a read responder rxe. Its
 * cache line comments count from its own start.
 */
struct efa_proto_ctsdata_send_progress {
	/* cache line 1 start */
	/* shared fast path fields */
	uint64_t bytes_sent;
	/* progress fast path fields */
	/** bytes the receiver allows to be sent */
	int64_t window;
	uint64_t bytes_acked;
};

/**
 * @brief The progress of a runt read txe, which sends the runt of its data
 *
 * In a release build it is embedded at offset 352 of a runt read txe. Its
 * cache line comments count from its own start.
 */
struct efa_proto_runt_send_progress {
	/* cache line 1 start */
	/* shared fast path fields */
	uint64_t bytes_sent;
	/** bytes sent in the REQ packets */
	uint64_t bytes_runt;
	/** runt bytes sent and not yet completed */
	uint64_t bytes_runt_in_flight;
	/* progress fast path fields */
	uint64_t bytes_acked;
};

/**
 * @brief The progress of an ope that receives its data
 *
 * In a release build it is embedded at offset 368 of every message and
 * write rxe and 448 of an emulated read txe. Its cache line comments count
 * from its own start.
 */
struct efa_proto_recv_progress {
	/* cache line 1 start */
	/* shared fast path fields */
	/** bytes the receiver allowed the sender to send */
	int64_t window;
	uint64_t bytes_received;
	uint64_t bytes_received_via_mulreq;
	uint64_t bytes_copied;
	uint64_t bytes_queued_blocking_copy;
	enum efa_proto_cuda_copy_method cuda_copy_method;
};

/**
 * @brief The txe of an eager, zero copy or long read message
 *
 * Every message txe struct starts with it.
 */
struct efa_proto_txe_msg {
	/* cache line 1 start */
	/* cache line 2-6 starts inside following struct */
	/* shared fast path fields */
	struct efa_proto_ope base;
	/* slow path fields */
	/** provider errno the PEER_ERROR packet of an aborted send carries */
	int peer_error_prov_errno;
};

/**
 * @brief The txe of a medium message
 */
struct efa_proto_txe_medium_msg {
	/* cache line 1 start */
	/* cache line 2-6 starts inside following struct */
	/* shared fast path fields */
	EFA_CACHELINE_GROUP_BEGIN(shared)
	struct efa_proto_txe_msg msg;
	uint64_t bytes_acked;
	EFA_CACHELINE_GROUP_END(shared)
};

/**
 * @brief The txe of a long CTS message
 */
struct efa_proto_txe_longcts_msg {
	/* cache line 1 start */
	/* cache line 2-6 starts inside following struct */
	/* shared fast path fields */
	EFA_CACHELINE_GROUP_BEGIN(shared)
	struct efa_proto_txe_msg msg;
	struct efa_proto_ctsdata_send_progress sender;
	EFA_CACHELINE_GROUP_END(shared)
};

/**
 * @brief The txe of a runt read message
 */
struct efa_proto_txe_runtread_msg {
	/* cache line 1 start */
	/* cache line 2-6 starts inside following struct */
	/* shared fast path fields */
	struct efa_proto_txe_msg msg;
	struct efa_proto_runt_send_progress runt;
};

/*
 * An RMA txe sets its remote iovs before its protocol is chosen, and takes
 * that protocol in place. Every RMA and atomic txe struct starts with struct
 * efa_proto_txe_rma, so the remote iovs stay where they are when the txe's
 * protocol changes.
 */

/**
 * @brief The txe of an RMA waiting for the handshake, an emulated eager write,
 * an emulated long read write and a handshake txe
 */
struct efa_proto_txe_rma {
	/* cache line 1 start */
	/* cache line 2-6 starts inside following struct */
	/* shared fast path fields */
	struct efa_proto_ope base;
	/* cache line 7 starts inside following struct */
	struct efa_proto_rma_target rma;
};

/**
 * @brief The txe of an emulated long CTS write
 */
struct efa_proto_txe_longcts_write {
	/* cache line 1 start */
	/* cache line 2-7 starts inside following struct */
	/* shared fast path fields */
	struct efa_proto_txe_rma rma_txe;
	/* cache line 8 start */
	struct efa_proto_ctsdata_send_progress sender;
};

/**
 * @brief The txe of an emulated short or long CTS read
 */
struct efa_proto_txe_rtr {
	/* cache line 1 start */
	/* cache line 2-7 starts inside following struct */
	/* shared fast path fields */
	struct efa_proto_txe_rma rma_txe;
	/* cache line 8 start */
	struct efa_proto_recv_progress receiver;
};

/**
 * @brief The txe of a read the device does, or of a local read
 */
struct efa_proto_txe_device_read {
	/* cache line 1 start */
	/* cache line 2-7 starts inside following struct */
	/* shared fast path fields */
	struct efa_proto_txe_rma rma_txe;
	/* cache line 8 start */
	struct efa_proto_read_progress read;
	/** the source packet entry of a local read, or NULL */
	struct efa_proto_pke *local_read_pkt_entry;
};

/**
 * @brief The txe of a write the device does
 */
struct efa_proto_txe_device_write {
	/* cache line 1 start */
	/* cache line 2-7 starts inside following struct */
	/* shared fast path fields */
	struct efa_proto_txe_rma rma_txe;
	/* cache line 8 start */
	struct efa_proto_write_progress write;
};

/**
 * @brief The txe of an atomic
 *
 * atomic_hdr and atomic_rta are tx fast path fields, but they sit among the
 * shared fast path fields ahead of atomic_ex, so that a fetch or compare
 * atomic finds them in cache line 8 with the start of atomic_ex.
 */
struct efa_proto_txe_atomic {
	/* cache line 1 start */
	/* cache line 2-7 starts inside following struct */
	/* shared fast path fields */
	struct efa_proto_txe_rma rma_txe;
	/* cache line 8 start */
	struct efa_proto_atomic_hdr atomic_hdr;
	const struct efa_proto_atomic_rta *atomic_rta;
	/* cache line 9-11 starts inside following struct */
	struct efa_proto_atomic_ex atomic_ex;
};

/* Release build only: a debug-only ope member moves these by 16 bytes */
#if !ENABLE_DEBUG
EFA_ASSERT_GROUP_MAX_CACHELINES(struct efa_proto_txe_medium_msg,
				shared, msg, 6);
EFA_ASSERT_GROUP_MAX_CACHELINES(struct efa_proto_txe_longcts_msg,
				shared, msg, 6);
#endif

/*
 * An RMA waiting for the handshake clears the space after its rma group,
 * where a long CTS write keeps its sender and an emulated read its receiver.
 */
#define EFA_PROTO_TXE_RMA_END	(sizeof(struct efa_proto_txe_rma))
static_assert(offsetof(struct efa_proto_txe_longcts_write, sender) ==
	      EFA_PROTO_TXE_RMA_END,
	      "a long CTS write must keep its sender right after rma");
static_assert(offsetof(struct efa_proto_txe_rtr, receiver) ==
	      EFA_PROTO_TXE_RMA_END,
	      "an emulated read must keep its receiver right after rma");
static_assert(sizeof(struct efa_proto_ctsdata_send_progress) <=
	      sizeof(struct efa_proto_recv_progress),
	      "clearing a receiver's space must clear a sender too");

/**
 * @brief The start of every message and write rxe
 *
 * It sits at offset 0 of each message and write rxe, and every rxe starts a
 * 64-byte aligned rxe pool slot, so in a release build its cache line
 * comments are the real lines.
 */
struct efa_proto_rxe_recv {
	/* cache line 1 start */
	/* cache line 2-6 starts inside following struct */
	/* shared fast path fields */
	struct efa_proto_rxe rxe;
	/* cache line 7 starts inside following struct */
	struct efa_proto_recv_progress receiver;
};

/**
 * @brief The remote memory an rxe reads its data from, and the progress of
 * those reads
 *
 * The read progress comes first, so a read of one remote iov touches one
 * contiguous range: read, rma_iov_count and rma_iov[0].
 *
 * Its cache line comments count from the start of the reader. In a release
 * build the reader starts at offset 448 of a read message rxe, where cache
 * line 8 of the rxe starts, and at offset 416 of a read write rxe, in cache
 * line 7.
 */
struct efa_proto_rxe_reader {
	/* cache line 1 start */
	/* shared fast path fields */
	struct efa_proto_read_progress read;
	/* cache line 2-3 starts inside following struct */
	struct efa_proto_rma_target rma;
};

/**
 * @brief The rxe of an eager, medium or long CTS message
 *
 * Every message rxe struct starts with it.
 */
struct efa_proto_rxe_msg {
	/* cache line 1 start */
	/* cache line 2-7 starts inside following struct */
	/* shared fast path fields */
	EFA_CACHELINE_GROUP_BEGIN(shared)
	struct efa_proto_rxe_recv recv;
	/** the head of the list of the unexpected packets of the message */
	struct efa_proto_pke *unexp_pkt;
	/** the peer SRX entry of the message */
	struct fi_peer_rx_entry *peer_rxe;
	/** the rxe_map the rxe is in, or NULL */
	struct efa_proto_rxe_map *rxe_map;
	/** bytes the sender sent in the REQ packets of a runt read */
	uint64_t bytes_runt;
	EFA_CACHELINE_GROUP_END(shared)
};

/* Release build only: a debug-only ope member moves these by 16 bytes */
#if !ENABLE_DEBUG
EFA_ASSERT_GROUP_MAX_CACHELINES(struct efa_proto_rxe_msg, shared, recv, 7);
#endif

/**
 * @brief The rxe of a long read or runt read message
 *
 * A READ NACK switches a long read or runt read rxe to long CTS in place, so
 * it starts with the message rxe.
 */
struct efa_proto_rxe_read_msg {
	/* cache line 1 start */
	/* cache line 2-7 starts inside following struct */
	/* shared fast path fields */
	EFA_CACHELINE_GROUP_BEGIN(msg)
	struct efa_proto_rxe_msg msg;
	EFA_CACHELINE_GROUP_END(msg)
	/* cache line 8 start */
	/* cache line 9-10 starts inside following struct */
	EFA_CACHELINE_GROUP_BEGIN(reader)
	struct efa_proto_rxe_reader reader;
	EFA_CACHELINE_GROUP_END(reader)
	/* slow path fields */
	/**
	 * provider errno the PEER_ERROR packet of an aborted read carries. Only
	 * a message rxe whose RDMA read fails sends that packet.
	 */
	int peer_error_prov_errno;
};

/* Release build only: a debug-only ope member moves these by 16 bytes */
#if !ENABLE_DEBUG
EFA_ASSERT_FAST_PATH_MAX_CACHELINES(struct efa_proto_rxe_read_msg, reader, 10);
EFA_ASSERT_GROUP_MAX_CACHELINES(struct efa_proto_rxe_read_msg, msg, msg, 7);
EFA_ASSERT_GROUP_MAX_CACHELINES(struct efa_proto_rxe_read_msg, reader, reader,
				3);
#endif

/**
 * @brief The rxe of an emulated eager or long CTS write
 */
struct efa_proto_rxe_write {
	/* cache line 1 start */
	/* cache line 2-7 starts inside following struct */
	/* progress fast path fields */
	struct efa_proto_rxe_recv recv;
};

/**
 * @brief The rxe of an emulated long read write
 */
struct efa_proto_rxe_read_write {
	/* cache line 1 start */
	/* cache line 2-7 starts inside following struct */
	/* progress fast path fields */
	struct efa_proto_rxe_recv recv;
	/* cache line 8-9 starts inside following struct */
	struct efa_proto_rxe_reader reader;
};

/**
 * @brief The rxe of an emulated read's responder
 */
struct efa_proto_rxe_read_rsp {
	/* cache line 1 start */
	/* cache line 2-6 starts inside following struct */
	/* progress fast path fields */
	struct efa_proto_rxe rxe;
	/* cache line 7 starts inside following struct */
	struct efa_proto_ctsdata_send_progress sender;
};

/*
 * efa_proto_ep_alloc_rxe() clears the space after the rxe header, where a
 * message or write rxe keeps its receiver, a message rxe its message state
 * after it, and a read responder its sender.
 */
static_assert(offsetof(struct efa_proto_rxe_recv, receiver) ==
	      sizeof(struct efa_proto_rxe),
	      "an rxe must keep its receiver right after the header");
static_assert(offsetof(struct efa_proto_rxe_msg, unexp_pkt) ==
	      sizeof(struct efa_proto_rxe_recv),
	      "a message rxe must keep its message state after the receiver");
static_assert(offsetof(struct efa_proto_rxe_read_rsp, sender) ==
	      sizeof(struct efa_proto_rxe),
	      "a read responder must keep its sender right after the header");

/**
 * @brief The rxe of an atomic's RTA
 */
struct efa_proto_rxe_atomic {
	/* cache line 1 start */
	/* cache line 2-6 starts inside following struct */
	/* progress fast path fields */
	struct efa_proto_rxe rxe;
	struct efa_proto_atomic_hdr atomic_hdr;
	/* the response of a fetch or compare atomic */
	char *atomrsp_data;
};

/**
 * @brief An entry of the txe pool, which holds a txe of any protocol
 */
union efa_proto_txe_slot {
	struct efa_proto_ope txe;
	struct efa_proto_txe_msg msg;
	struct efa_proto_txe_medium_msg medium_msg;
	struct efa_proto_txe_longcts_msg longcts_msg;
	struct efa_proto_txe_runtread_msg runtread_msg;
	struct efa_proto_txe_rma rma;
	struct efa_proto_txe_longcts_write longcts_write;
	struct efa_proto_txe_rtr rtr;
	struct efa_proto_txe_device_read device_read;
	struct efa_proto_txe_device_write device_write;
	struct efa_proto_txe_atomic atomic;
};

/**
 * @brief An entry of the rxe pool, which holds an rxe of any protocol
 */
union efa_proto_rxe_slot {
	struct efa_proto_rxe rxe;
	struct efa_proto_rxe_msg msg;
	struct efa_proto_rxe_read_msg read_msg;
	struct efa_proto_rxe_write write;
	struct efa_proto_rxe_read_write read_write;
	struct efa_proto_rxe_read_rsp read_rsp;
	struct efa_proto_rxe_atomic atomic;
};

/**
 * @brief The remote memory of an RMA or atomic txe, whatever its protocol
 *
 * Asserts the txe's op, not its protocol: every RMA and atomic txe keeps the
 * rma group at the same offset.
 */
static inline struct efa_proto_rma_target *
efa_proto_txe_rma(struct efa_proto_ope *txe)
{
	assert(txe->type == EFA_PROTO_TXE);
	assert(txe->op == ofi_op_write || txe->op == ofi_op_read_req ||
	       txe->op == ofi_op_atomic || txe->op == ofi_op_atomic_fetch ||
	       txe->op == ofi_op_atomic_compare);
	return &((struct efa_proto_txe_rma *) txe)->rma;
}

/**
 * @brief The receiver of an ope that receives its data
 *
 * For code that only has the ope, such as the data copy paths. An rxe keeps
 * it right after the rxe header, an emulated read txe right after its rma
 * group. Like efa_proto_ope_post_queued_read(), this is generic code that
 * picks the txe or rxe layout by the ope's type.
 */
static inline struct efa_proto_recv_progress *
efa_proto_ope_recv_progress(struct efa_proto_ope *ope)
{
	assert(ope->type == EFA_PROTO_RXE ? efa_proto_rxe_has_receiver(ope) :
					    ope->op == ofi_op_read_req);
	if (ope->type == EFA_PROTO_RXE)
		return &((struct efa_proto_rxe_recv *) ope)->receiver;

	return &((struct efa_proto_txe_rtr *) ope)->receiver;
}

/**
 * @brief The receiver of an rxe that receives its data
 *
 * For code that knows it has an rxe, which keeps its receiver right after
 * the rxe header.
 */
static inline struct efa_proto_recv_progress *
efa_proto_rxe_recv_progress(struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	assert(efa_proto_rxe_has_receiver(rxe));
	return &((struct efa_proto_rxe_recv *) rxe)->receiver;
}

/**
 * @brief The sender of an emulated read's responder rxe
 */
static inline struct efa_proto_ctsdata_send_progress *
efa_proto_rxe_read_rsp_send_progress(struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	assert(rxe->op == ofi_op_read_rsp);
	return &((struct efa_proto_rxe_read_rsp *) rxe)->sender;
}

/**
 * @brief The message state of a message txe, whatever its protocol
 *
 * Asserts the txe's op, not its protocol: every message txe starts
 * with struct efa_proto_txe_msg.
 */
static inline struct efa_proto_txe_msg *
efa_proto_txe_msg(struct efa_proto_ope *txe)
{
	assert(txe->type == EFA_PROTO_TXE);
	assert(txe->op == ofi_op_msg || txe->op == ofi_op_tagged);
	return (struct efa_proto_txe_msg *) txe;
}

/**
 * @brief Whether an rxe receives a message
 */
static inline bool efa_proto_rxe_is_msg(const struct efa_proto_ope *rxe)
{
	assert(rxe->type == EFA_PROTO_RXE);
	return rxe->op == ofi_op_msg || rxe->op == ofi_op_tagged;
}

/**
 * @brief The message state of a message rxe, whatever its protocol
 */
static inline struct efa_proto_rxe_msg *
efa_proto_rxe_msg(struct efa_proto_ope *rxe)
{
	assert(efa_proto_rxe_is_msg(rxe));
	return (struct efa_proto_rxe_msg *) rxe;
}

/**
 * @brief whether an ope id names an rxe, which is to say its tag is clear
 */
static inline bool efa_proto_ope_id_is_rxe(uint32_t ope_id)
{
	return !(ope_id & EFA_PROTO_OPE_ID_TAG);
}

/**
 * @brief pool index named by an rxe id
 */
static inline size_t efa_proto_rxe_id_index(uint32_t rxe_id)
{
	return rxe_id & EFA_PROTO_OPE_ID_MASK;
}

/**
 * @brief pool index named by a txe id
 */
static inline size_t efa_proto_txe_id_index(uint32_t txe_id)
{
	return txe_id & EFA_PROTO_TXE_ID_INDEX_MASK;
}

/**
 * @brief slot generation named by a txe id
 */
static inline uint32_t efa_proto_txe_id_gen(uint32_t txe_id)
{
	return (txe_id & EFA_PROTO_TXE_ID_GEN_MASK) >> EFA_PROTO_TXE_ID_GEN_SHIFT;
}

/**
 * @brief Initialize the ope id
 */
static inline uint32_t efa_proto_ope_get_ope_id(struct efa_proto_ope *ope)
{
	size_t index = ofi_buf_index(ope);

	/* each index must fit the id field that will carry it */
	if (ope->type == EFA_PROTO_RXE) {
		assert(index <= EFA_PROTO_OPE_ID_MASK);
		return (uint32_t) index;	/* the clear tag marks it rxe */
	}

	assert(ope->type == EFA_PROTO_TXE);
	assert(index <= EFA_PROTO_TXE_ID_INDEX_MASK);
	return EFA_PROTO_OPE_ID_TAG |
	       ((uint32_t) ope->gen << EFA_PROTO_TXE_ID_GEN_SHIFT) |
	       (uint32_t) index;
}
/**
 * @brief Initialize the txe fields that every TX path needs.
 *
 * Does not touch the buffers: efa_proto_txe_init_buffers() fills
 * txe->iov, iov_count, total_len, txe->mr, txe->desc and the MR generation
 * snapshot before the txe is filled, so that protocol selection can attempt
 * memory registration. Callers that have not already filled them must use
 * efa_proto_txe_construct() instead.
 */
void efa_proto_txe_construct_common(struct efa_proto_ope *txe,
				  struct efa_proto_ep *ep,
				  struct efa_proto_peer *peer,
				  const struct fi_msg *msg,
				  uint32_t op, uint64_t fi_flags,
				  uint32_t internal_flags);

void efa_proto_txe_construct(struct efa_proto_ope *txe,
			   struct efa_proto_ep *ep,
		      	   struct efa_proto_peer *peer,
			   const struct fi_msg *msg,
			   uint32_t op, struct efa_proto_iface *proto,
			   uint64_t fi_flags, uint32_t internal_flags);

void efa_proto_txe_release(struct efa_proto_ope *txe);

void efa_proto_txe_continue_after_read_nack(struct efa_proto_ope *txe,
					    uint64_t bytes_sent,
					    uint64_t bytes_acked);

void efa_proto_rxe_release(struct efa_proto_ope *rxe);

void efa_proto_rxe_release_control_error_if_drained(struct efa_proto_ope *rxe, int pkt_type);

void efa_proto_rxe_release_internal(struct efa_proto_ope *rxe);

/* The follow flags are applied to the internal_flags field
 * of an efa_proto_ope*/

/**
 * @brief indicate an ope's receive has been cancel
 *
 * @todo: In future we will send RECV_CANCEL signal to sender,
 * to stop transmitting large message, this flag is also
 * used for fi_discard which has similar behavior.
 */
#define EFA_PROTO_RXE_RECV_CANCEL		BIT_ULL(3)

/**
 * @brief Flag to tell if the transmission is using FI_DELIVERY_COMPLETE
 * protocols
 */
#define EFA_PROTO_TXE_DELIVERY_COMPLETE_REQUESTED	BIT_ULL(6)

/**
 * @brief flag to tell if an ope encouter RNR when sending packets
 *
 * If an ope has this flag, it is on the ope_queued_list
 * of the endpoint.
 */
#define EFA_PROTO_OPE_QUEUED_RNR BIT_ULL(9)

/**
 * @brief Flag to indicate an rxe has an EOR or RECEIPT in flight.
 *
 * This flag is set when an EOR or RECEIPT packet has been sent or
 * queued but its send completion has not yet arrived. While set,
 * the rxe cannot be released.
 *
 * For EOR: set in efa_proto_pke_handle_rma_read_completion,
 *          cleared in efa_proto_pke_handle_eor_send_completion.
 * For RECEIPT: set in efa_proto_ope_handle_recv_completed (before
 *              posting RECEIPT), cleared in
 *              efa_proto_pke_handle_receipt_send_completion.
 */
#define EFA_PROTO_RXE_ACK_IN_FLIGHT BIT_ULL(10)

/**
 * @brief The peer-abort machinery owns this ope's drain-gated cleanup.
 *
 * Set on the first peer-abort failure (rxe: efa_proto_rxe_mark_peer_aborted_if_needed();
 * txe: the sender-side abort paths) -- one shared bit since an ope is only ever
 * one type, sticky until free. Once every WR using the ope as wr_id has drained
 * (efa_outstanding_tx_ops == 0, nothing queued), the type's drain helper writes
 * the deferred FI_ECANCELED / FI_EFA_ERR_PEER_ABORTED completion and frees the
 * ope. The rxe emits its PEER_ERROR_PKT eagerly at mark time; the txe defers the
 * emit/suppress into its drain helper.
 */
#define EFA_PROTO_OPE_PEER_ABORT_PENDING BIT_ULL(20)

/**
 * @brief flag to indicate an ope has queued ctrl packet,
 *
 * If this flag is on, the op_entyr is on the ope_queued_list
 * of the endpoint
 */
#define EFA_PROTO_OPE_QUEUED_CTRL BIT_ULL(11)

/**
 * @brief flag to indicate an ope has queued read requests
 *
 * When this flag is on, the ope is on ope_queued_list
 * of the endpoint
 */
#define EFA_PROTO_OPE_QUEUED_READ 	BIT_ULL(12)

/**
 * @brief flag to indicate that the ope corresponds to a long CTS transfer
 * that's used as a fallback for long read protocol
 *
 */
#define EFA_PROTO_OPE_READ_NACK 	BIT_ULL(13)

/**
 * @brief flag to indicate that the ope was queued because it hasn't
 * made a handshake with the peer. Because this happens before
 * EFA provider makes any protocol selection, the progress engine
 * needs to determine the protocol from the peer status when
 * progressing the queued opes.
 */
#define EFA_PROTO_OPE_QUEUED_BEFORE_HANDSHAKE	BIT_ULL(14)

/**
 * @brief flag to indicate that the ope was created
 * for internal operations, so it should not generate
 * any cq entry or err entry.
 */
#define EFA_PROTO_OPE_INTERNAL			BIT_ULL(15)

/**
 * @brief Flag to indicate that a txe has received a remote
 * acknowledgment (RECEIPT or ATOMRSP).
 *
 * For DC protocols: set in efa_proto_handle_receipt_recv when
 *                   the RECEIPT packet arrives from the remote.
 * For fetch/compare atomics: set in efa_proto_pke_handle_atomrsp_recv
 *                            when the ATOMRSP packet arrives.
 *
 * The txe can only be released when both this flag is set AND all
 * outstanding TX ops have completed (efa_outstanding_tx_ops == 0).
 */
#define EFA_PROTO_TXE_REMOTE_ACK_RECEIVED		BIT_ULL(16)

/**
 * @brief flag to indicate an ope does not need to report completion to user
 *
 * This flag suppresses the success CQ entry; counters are still
 * updated unless #EFA_PROTO_TXE_NO_COUNTER is also set.
 *
 * It is used by emulated injection (per inject semantics, the op
 * completes without a CQ entry but still counts as a completed
 * transfer), by #efa_proto_ep_trigger_handshake, and by the partial-post
 * error paths (see #EFA_PROTO_TXE_NO_COUNTER).
 */
#define EFA_PROTO_TXE_NO_COMPLETION	BIT_ULL(17)
/**
 * @brief flag to indicate an ope does not need to increase counter
 *
 * This flag suppresses the counter update; a CQ entry is still
 * written unless #EFA_PROTO_TXE_NO_COMPLETION is also set.
 *
 * It is used by #efa_proto_ep_trigger_handshake, and by the partial-post
 * error paths of efa_proto_rma_generic_writemsg() /
 * efa_proto_rma_generic_readmsg(): those paths report the error to the
 * app synchronously (via the return value of the data transfer call)
 * and set EFA_PROTO_TXE_NO_COMPLETION | EFA_PROTO_TXE_NO_COUNTER so the
 * in-flight segments' deferred completions are fully silent.
 *
 * A non-internal txe with both flags set is an op whose error was
 * already returned synchronously: efa_proto_txe_handle_error() relies on
 * this combination to suppress the duplicate error CQ entry and error
 * counter. Inject ops set only EFA_PROTO_TXE_NO_COMPLETION, so an inject
 * op that fails asynchronously still writes the error CQ entry required
 * by fi_msg(3) / fi_rma(3).
 */
#define EFA_PROTO_TXE_NO_COUNTER		BIT_ULL(18)

/**
 * @brief flag to indicate that efa_proto_ope_handle_recv_completed was called.
 *
 * For txe: this means an emulated read protocol received all data from
 * the remote. For rxe: this means all data has been received and copied
 * to the application buffer. The ope can only be released when both
 * this flag is set AND all outstanding TX ops have completed.
 */
#define EFA_PROTO_OPE_RECV_COMPLETED		BIT_ULL(19)

/**
 * @brief flag to indicate the ope has already emitted its PEER_ERROR_PKT.
 */
#define EFA_PROTO_PEER_ERROR_EMITTED_OR_SKIPPED	BIT_ULL(21)

/**
 * @brief flag: this txe bumped num_read_msg_in_flight.
 *
 * Set at every site that bumps the counter (LONGREAD RTM sent; first
 * segment of a tail-read RUNTREAD sent); consumed, exactly once per
 * txe, by whichever decrement site resolves the transfer first --
 * EOR, READ_NACK, or PEER_ERROR receipt, or the sender-side abort
 * path -- via efa_proto_txe_release_read_msg_slot(). An RTM canceled before
 * its first post never set the flag.
 */
#define EFA_PROTO_TXE_READ_MSG_COUNTED		BIT_ULL(22)

/**
 * @brief release this txe's num_read_msg_in_flight slot, if it holds one.
 *
 * Test-and-clears EFA_PROTO_TXE_READ_MSG_COUNTED so concurrent resolution
 * paths (receiver's terminal packet vs. sender-side abort) decrement
 * exactly once between them. No-op for a txe that never bumped.
 */
void efa_proto_txe_release_read_msg_slot(struct efa_proto_ope *txe);

#define EFA_PROTO_OPE_QUEUED_FLAGS (EFA_PROTO_OPE_QUEUED_RNR | EFA_PROTO_OPE_QUEUED_CTRL | EFA_PROTO_OPE_QUEUED_READ | EFA_PROTO_OPE_QUEUED_BEFORE_HANDSHAKE)

bool efa_proto_ope_is_internal_atomic_response(const struct efa_proto_ope *ope, int pkt_type);

/**
 * @brief Whether an ope is in scope for the peer-abort (MR abort) protocol.
 *
 * Only msg/tagged ops are: they own a per-peer msg_id and owe exactly one
 * terminal completion. Emulated RMA and atomic ops are not supported, and
 * device RMA needs no efa protocol cleanup.
 */
static inline bool efa_proto_ope_is_peer_abort_capable(struct efa_proto_ope *ope)
{
	return ope->op == ofi_op_msg || ope->op == ofi_op_tagged;
}

void efa_proto_ope_try_fill_desc(struct efa_proto_ope *ope, int mr_iov_start, uint64_t access);

void efa_proto_ope_close_mr(struct efa_proto_ope *ope, size_t i);

/**
 * @brief Close the MRs the provider registered for an ope's buffers
 */
static inline void efa_proto_ope_close_mrs(struct efa_proto_ope *ope)
{
	size_t i;

	for (i = 0; i < ope->iov_count; i++) {
		if (ope->mr[i])
			efa_proto_ope_close_mr(ope, i);
	}
}

int efa_proto_txe_prepare_to_be_read(struct efa_proto_ope *txe,
				    struct fi_rma_iov *read_iov);

size_t efa_proto_ope_mulreq_total_data_size(struct efa_proto_ope *ope, int pkt_type);

bool efa_proto_txe_handle_error(struct efa_proto_ope *txe, int err, int prov_errno);

void efa_proto_txe_release_error_if_drained(struct efa_proto_ope *txe);

void efa_proto_rxe_handle_error(struct efa_proto_ope *rxe, int err, int prov_errno);

void efa_proto_rxe_handle_cts_post_error(struct efa_proto_ope *rxe, int err);
void efa_proto_rxe_finish_cts_post_error(struct efa_proto_ope *rxe);

bool efa_proto_rxe_mark_peer_aborted_if_needed(struct efa_proto_ope *rxe, int prov_errno);

void efa_proto_rxe_emit_peer_error(struct efa_proto_ope *rxe, int prov_errno);

void efa_proto_txe_progress_peer_abort_if_drained(struct efa_proto_ope *txe);

void efa_proto_rxe_release_peer_abort_if_drained(struct efa_proto_ope *rxe);

void efa_proto_txe_report_completion(struct efa_proto_ope *txe);

void efa_proto_rxe_report_completion(struct efa_proto_ope *rxe);

void efa_proto_ope_handle_recv_completed(struct efa_proto_ope *ope);

void efa_proto_ope_handle_send_completed(struct efa_proto_ope *ope);

/**
 * @brief Check if a DC or atomic txe is ready for release.
 *
 * Used by: DC eager/medium/longcts msg/tag/write, callback-based DC_WRITE_RTA,
 *          DC CTSDATA, callback-based FETCH_RTA/COMPARE_RTA.
 *
 * These protocols require a remote acknowledgment (RECEIPT for DC,
 * ATOMRSP for fetch/compare atomics) before the txe can complete.
 * The txe is only released when both:
 * 1. The remote ack has arrived (EFA_PROTO_TXE_REMOTE_ACK_RECEIVED set)
 * 2. All packet send completions have arrived (efa_outstanding_tx_ops == 0)
 *
 * @param[in] txe TX operation entry to check
 * @return true if txe is ready for release, false otherwise
 */
static inline bool efa_proto_txe_with_remote_ack_ready_for_release(struct efa_proto_ope *txe)
{
	return (txe->efa_outstanding_tx_ops == 0 &&
	       (txe->internal_flags & EFA_PROTO_TXE_REMOTE_ACK_RECEIVED));
}

/**
 * @brief Whether none of an ope's packets are in flight and none of its work
 * is queued to be sent.
 */
static inline bool efa_proto_ope_drained(struct efa_proto_ope *ope)
{
	return ope->efa_outstanding_tx_ops == 0 &&
	       !(ope->internal_flags & EFA_PROTO_OPE_QUEUED_FLAGS);
}

/**
 * @brief Whether all of an ope's data is acked, none of its packets are in
 * flight, and none of its work is queued to be sent.
 *
 * @param[in]	ope		the ope that sends the data
 * @param[in]	bytes_acked	the bytes of its data acked so far
 */
static inline bool efa_proto_ope_send_done(struct efa_proto_ope *ope,
					   uint64_t bytes_acked)
{
	return ope->total_len == bytes_acked && efa_proto_ope_drained(ope);
}

/**
 * @brief Check if a longcts rxe is ready for release.
 *
 * Used by: CTS send completion handler for longcts msg/write
 * (both DC and non-DC).
 *
 * The rxe can only be released when all of:
 * 1. Recv completed (EFA_PROTO_OPE_RECV_COMPLETED set)
 * 2. All send completions arrived (efa_outstanding_tx_ops == 0)
 * 3. For DC: no ack packet (RECEIPT) is in flight
 *    (EFA_PROTO_RXE_ACK_IN_FLIGHT clear). The ACK_IN_FLIGHT check
 *    is needed because RECEIPT may be queued (not yet posted),
 *    in which case efa_outstanding_tx_ops has not been
 *    incremented yet.
 *
 * @param[in] rxe RX operation entry to check
 * @return true if rxe is ready for release, false otherwise
 */
static inline bool efa_proto_rxe_cts_ready_for_release(struct efa_proto_ope *rxe)
{
	return (rxe->efa_outstanding_tx_ops == 0 &&
		(rxe->internal_flags & EFA_PROTO_OPE_RECV_COMPLETED) &&
		!(rxe->internal_flags & EFA_PROTO_RXE_ACK_IN_FLIGHT));
}

/**
 * @brief Check if an emulated read txe is ready for release.
 *
 * Used by: SHORT_RTR and LONGCTS_RTR send completion handlers,
 *          and CTS send completion handler for emulated longcts read.
 *
 * In emulated read, the txe posts an RTR (or CTS for longcts read)
 * and then receives data from the remote. The txe can only be
 * released when both:
 * 1. Recv completed (EFA_PROTO_OPE_RECV_COMPLETED set)
 * 2. All send completions arrived (efa_outstanding_tx_ops == 0)
 *
 * @param[in] txe TX operation entry to check
 * @return true if txe is ready for release, false otherwise
 */
static inline bool efa_proto_txe_emulated_read_ready_for_release(struct efa_proto_ope *txe)
{
	return (txe->efa_outstanding_tx_ops == 0 &&
	       (txe->internal_flags & EFA_PROTO_OPE_RECV_COMPLETED));
}

int efa_proto_ope_prepare_to_post_read(struct efa_proto_ope *ope,
				       struct efa_proto_rma_target *rma,
				       struct efa_proto_read_progress *read,
				       uint64_t offset);

void efa_proto_ope_prepare_to_post_write(
	struct efa_proto_txe_device_write *device_write);

int efa_proto_ope_post_read(struct efa_proto_ope *ope,
			    struct efa_proto_rma_target *rma,
			    struct efa_proto_read_progress *read);

int efa_proto_ope_post_remote_write(
	struct efa_proto_txe_device_write *device_write);

int efa_proto_ope_post_remote_read_or_queue(
	struct efa_proto_ope *ope, struct efa_proto_rma_target *rma,
	struct efa_proto_read_progress *read, uint64_t offset);

int efa_proto_rxe_post_local_read_or_queue(struct efa_proto_ope *rxe,
					  size_t rx_data_offset,
					  struct efa_proto_pke *pkt_entry,
					  char *pkt_data, size_t data_size);

ssize_t efa_proto_ope_post_send_or_queue(struct efa_proto_ope *ope, int pkt_type);

ssize_t efa_proto_ope_repost_ope_queued_before_handshake(struct efa_proto_ope *ope);

ssize_t efa_proto_txe_prepare_local_read_pkt_entry(struct efa_proto_ope *txe);

int efa_proto_ope_process_queued_ope(struct efa_proto_ope *ope);

#endif
