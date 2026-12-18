/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. */

#ifndef FI_XPU_DEVICE_EFA_H
#define FI_XPU_DEVICE_EFA_H

/*
 * EFA provider - XPU device-side layouts.
 *
 * The host export calls fill in the endpoint, CQ and counter handles below
 * and copy them to device memory. The structs are defined only so the device
 * functions inline; consumers MUST treat handles as opaque and call only the
 * fi_xpu_* dispatch functions.
 *
 * The peer and MR descriptor are values, not handles: the host gets each with
 * an fi_*() call and copies it to the device, and the kernel passes it to the
 * data transfer calls. Their sizes are fi_xpu_ctx_query()'s av_addr_size and
 * mr_desc_size.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <rdma/fi_xpu.h>
#include "fi_efa_io_defs.h"

/*
 * fi_xpu_device.h defines FI_XPU_FUNC before it includes this header. Define it
 * here too, so the header also compiles on its own.
 */
#ifndef FI_XPU_FUNC
#define FI_XPU_FUNC static inline
#endif

/*
 * Build the EFA device path only on x86_64 and aarch64, where EFA is deployed.
 * A SYCL device compile defines those architecture macros too, but it would
 * pick the host versions of the fences and atomics below, which are wrong on a
 * device, so it is left out.
 */
#if (defined(__x86_64__) || defined(__aarch64__)) && \
    !defined(__SYCL_DEVICE_ONLY__)
#define FI_XPU_HAVE_EFA 1
#endif

#ifdef FI_XPU_HAVE_EFA
/*
 * Device intrinsics. There is one set of these macros for CUDA, one for HIP and
 * one for host builds, so the code below is written once.
 *
 * The fences order this thread's writes as seen by the NIC (system scope), by
 * the other threads of the GPU (device scope), or by the other threads of the
 * work group (block scope). The atomics work on 32-bit words, and there is also
 * a 64-bit add. EFA_XPU_LOAD and EFA_XPU_STORE are plain volatile accesses, not
 * atomics: an aligned word is always read or written whole, and volatile makes
 * a spin loop read memory every time instead of a stale register. The other
 * macros give a thread its rank in the work group, the work group its size and
 * barrier, and a subgroup its active lanes, lane number, leader lane, lane
 * count, barrier, broadcast and ballot. A ballot returns only the bits of its
 * mask. The leader of a lane mask is its lowest lane, so the partial last
 * subgroup of a work group still has one.
 */
#if defined(__CUDACC__)
  #define EFA_XPU_DEVICE_COMPILE 1
  #define EFA_XPU_FENCE_SYSTEM() __threadfence_system()
  #define EFA_XPU_FENCE_DEVICE() __threadfence()
  #define EFA_XPU_FENCE_BLOCK()  __threadfence_block()
  #define EFA_XPU_ATOMIC_CAS(ptr, exp, des) \
	atomicCAS((unsigned int *)(ptr), (exp), (des))
  #define EFA_XPU_ATOMIC_EXCH(ptr, val) \
	atomicExch((unsigned int *)(ptr), (val))
  #define EFA_XPU_ATOMIC_ADD(ptr, val) \
	atomicAdd((unsigned int *)(ptr), (val))
  #define EFA_XPU_ATOMIC_ADD64(ptr, val) \
	atomicAdd((unsigned long long *)(ptr), (unsigned long long)(val))
  #define EFA_XPU_ATOMIC_MIN(ptr, val) \
	atomicMin((unsigned int *)(ptr), (val))
  #define EFA_XPU_LOAD(ptr)	(*(volatile unsigned int *)(ptr))
  #define EFA_XPU_STORE(ptr, val)	(*(volatile unsigned int *)(ptr) = (val))
  #define EFA_XPU_LOAD64(ptr)	(*(volatile unsigned long long *)(ptr))
  #define EFA_XPU_THREAD_RANK() \
	(threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z))
  #define EFA_XPU_SUBGROUP_MASK()		__activemask()
  #define EFA_XPU_SUBGROUP_LEADER_LANE(mask) \
	(__ffs((unsigned int)(mask)) - 1)
  #define EFA_XPU_SUBGROUP_LANE()		(EFA_XPU_THREAD_RANK() & \
						 (warpSize - 1))
  #define EFA_XPU_SUBGROUP_POPC(mask) \
	__popcll((unsigned long long)(mask))
  #define EFA_XPU_SUBGROUP_SYNC(mask)		__syncwarp((unsigned int)(mask))
  #define EFA_XPU_SUBGROUP_BCAST(mask, val, lane) \
	__shfl_sync((unsigned int)(mask), (val), (lane))
  #define EFA_XPU_SUBGROUP_BALLOT(mask, pred) \
	((unsigned int)(mask) & __ballot_sync((unsigned int)(mask), (pred)))
  #define EFA_XPU_WORK_GROUP_SYNC()		__syncthreads()
  #define EFA_XPU_WORK_GROUP_SIZE() \
	(blockDim.x * blockDim.y * blockDim.z)
  #define EFA_XPU_SHARED			__shared__
#elif defined(__HIPCC__)
  /*
   * The functions below are __device__ even in the host pass of a HIP compile
   * (see FI_XPU_FUNC). Unlike nvcc, hipcc does not include the runtime header
   * that declares the intrinsics on its own, so include it here.
   */
  #include <hip/hip_runtime.h>
  /*
   * The threads of a wavefront run in lockstep, so the subgroup barrier only
   * has to stop the compiler from moving memory accesses across it.
   */
  #define EFA_XPU_DEVICE_COMPILE 1
  #define EFA_XPU_FENCE_SYSTEM() __threadfence_system()
  #define EFA_XPU_FENCE_DEVICE() __threadfence()
  #define EFA_XPU_FENCE_BLOCK()  __threadfence_block()
  #define EFA_XPU_ATOMIC_CAS(ptr, exp, des) \
	atomicCAS((unsigned int *)(ptr), (exp), (des))
  #define EFA_XPU_ATOMIC_EXCH(ptr, val) \
	atomicExch((unsigned int *)(ptr), (val))
  #define EFA_XPU_ATOMIC_ADD(ptr, val) \
	atomicAdd((unsigned int *)(ptr), (val))
  #define EFA_XPU_ATOMIC_ADD64(ptr, val) \
	atomicAdd((unsigned long long *)(ptr), (unsigned long long)(val))
  #define EFA_XPU_ATOMIC_MIN(ptr, val) \
	atomicMin((unsigned int *)(ptr), (val))
  #define EFA_XPU_LOAD(ptr)	(*(volatile unsigned int *)(ptr))
  #define EFA_XPU_STORE(ptr, val)	(*(volatile unsigned int *)(ptr) = (val))
  #define EFA_XPU_LOAD64(ptr)	(*(volatile unsigned long long *)(ptr))
  #define EFA_XPU_THREAD_RANK() \
	(threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z))
  /*
   * The active lanes, like CUDA's __activemask(). HIP declares __activemask()
   * only from ROCm 7, or with HIP_ENABLE_WARP_SYNC_BUILTINS, and defines it as
   * this same ballot.
   */
  #define EFA_XPU_SUBGROUP_MASK()		__ballot(1)
  #define EFA_XPU_SUBGROUP_LEADER_LANE(mask)	(__ffsll((unsigned long long) \
							 (mask)) - 1)
  #define EFA_XPU_SUBGROUP_LANE()		__lane_id()
  #define EFA_XPU_SUBGROUP_POPC(mask) \
	__popcll((unsigned long long)(mask))
  #define EFA_XPU_SUBGROUP_SYNC(mask) \
	do { (void)(mask); __builtin_amdgcn_wave_barrier(); } while (0)
  #define EFA_XPU_SUBGROUP_BCAST(mask, val, lane) \
	((void)(mask), __shfl((val), (lane)))
  #define EFA_XPU_SUBGROUP_BALLOT(mask, pred) \
	((unsigned long long)(mask) & __ballot(pred))
  #define EFA_XPU_WORK_GROUP_SYNC()		__syncthreads()
  #define EFA_XPU_WORK_GROUP_SIZE() \
	(blockDim.x * blockDim.y * blockDim.z)
  #define EFA_XPU_SHARED			__shared__
#else
  /*
   * Host builds. Here every group is just the calling thread, so the fences do
   * nothing and the atomics are plain reads and writes. No kernel uses these,
   * but the gtests run the header through them.
   */
  static inline int efa_xpu_host_popc(unsigned long long mask)
  {
	int n = 0;

	for (; mask; mask &= mask - 1)
		n++;
	return n;
  }
  #define EFA_XPU_FENCE_SYSTEM()		((void) 0)
  #define EFA_XPU_FENCE_DEVICE()		((void) 0)
  #define EFA_XPU_FENCE_BLOCK()		((void) 0)
  #define EFA_XPU_ATOMIC_CAS(ptr, exp, des) \
	(*(unsigned int *)(ptr) == (exp) ? \
		(*(unsigned int *)(ptr) = (des), (exp)) : \
		*(unsigned int *)(ptr))
  #define EFA_XPU_ATOMIC_EXCH(ptr, val) \
	({ unsigned int _o = *(unsigned int *)(ptr); \
	   *(unsigned int *)(ptr) = (val); _o; })
  #define EFA_XPU_ATOMIC_ADD(ptr, val) \
	({ unsigned int _o = *(unsigned int *)(ptr); \
	   *(unsigned int *)(ptr) = _o + (val); _o; })
  #define EFA_XPU_ATOMIC_ADD64(ptr, val) \
	({ unsigned long long _o = *(unsigned long long *)(ptr); \
	   *(unsigned long long *)(ptr) = _o + (val); _o; })
  #define EFA_XPU_ATOMIC_MIN(ptr, val) \
	({ unsigned int _o = *(unsigned int *)(ptr); \
	   if ((val) < _o) *(unsigned int *)(ptr) = (val); _o; })
  #define EFA_XPU_LOAD(ptr)	(*(volatile unsigned int *)(ptr))
  #define EFA_XPU_STORE(ptr, val)	(*(volatile unsigned int *)(ptr) = (val))
  #define EFA_XPU_LOAD64(ptr)	(*(volatile unsigned long long *)(ptr))
  #define EFA_XPU_THREAD_RANK()			0
  #define EFA_XPU_SUBGROUP_MASK()		1u
  #define EFA_XPU_SUBGROUP_LEADER_LANE(mask)	((void)(mask), 0)
  #define EFA_XPU_SUBGROUP_LANE()		0
  #define EFA_XPU_SUBGROUP_POPC(mask) \
	efa_xpu_host_popc((unsigned long long)(mask))
  #define EFA_XPU_SUBGROUP_SYNC(mask)		((void)(mask))
  #define EFA_XPU_SUBGROUP_BCAST(mask, val, lane) \
	((void)(mask), (void)(lane), (val))
  #define EFA_XPU_SUBGROUP_BALLOT(mask, pred) \
	((unsigned long long)(mask) & ((pred) ? 1u : 0u))
  #define EFA_XPU_WORK_GROUP_SYNC()		((void) 0)
  #define EFA_XPU_WORK_GROUP_SIZE()		1
  #define EFA_XPU_SHARED
#endif
#endif /* FI_XPU_HAVE_EFA */

/*
 * Opaque device handle layouts — exported by the host-side functions
 */
/*
 * One NIC work queue. The cursors are 32-bit slot numbers that only move
 * forwards and wrap with the queue. ctx and slot_done are NULL where the
 * request ID carries the context.
 */
struct efa_xpu_wq {
	uint32_t  pc;		/* slots claimed by posters */
	uint32_t  released;	/* slots handed off to the next poster */
	uint32_t  db_rung;	/* last value written to the doorbell */
	int32_t   init_phase;	/* phase bit of the first pass */
	uint32_t  queue_mask;	/* entries - 1 */
	uint32_t  queue_size_shift; /* log2(entries) */
	uint32_t  max_batch;	/* descriptors staged between doorbells */
	uint32_t  entry_size;	/* descriptor size in bytes */
	uint8_t  *buf;		/* ring, mapped for the device */
	uint32_t *db;		/* doorbell, mapped for the device */
	const uint32_t *done;	/* completions consumed */
	uint32_t  depth;	/* descriptors the queue may hold at once */
	uint32_t  done_seen;	/* last value read through done */
	uint64_t *ctx;		/* context per slot, or NULL */
	const uint32_t *slot_done; /* completions consumed per slot, with ctx */
	uint32_t  shifted_gen;	/* QP generation, above the slot bits of req_id */
	uint32_t  pad0;
};

struct efa_xpu_ep {
	uint32_t		version;	/* FI_VERSION() of the exporter */
	uint32_t		pad0;
	struct efa_xpu_wq	sq;
	struct efa_xpu_wq	rq;
	uint32_t		sq_size;
	uint32_t		pad1;
};

/*
 * A peer, as fi_av_lookup2() with FI_XPU returns it: the address handle
 * number and the remote QP number and QKEY an EFA send queue descriptor
 * addresses a peer with.
 */
struct efa_xpu_peer {
	uint16_t ahn;
	uint16_t remote_qpn;
	uint32_t remote_qkey;
};

/*
 * A memory registration, as fi_mr_get_xpu_desc() with FI_XPU returns it: the
 * local key an EFA descriptor names the registered buffer with. The reserved
 * word is always zero; it keeps the descriptor 8 bytes, so it can carry more
 * without mr_desc_size changing.
 */
struct efa_xpu_desc {
	uint32_t lkey;
	uint32_t reserved;
};

#ifdef FI_XPU_HAVE_EFA

/*
 * The kind of group that the threads of a call form, which decides how they
 * meet and pass values: one thread alone, some lanes of one warp (a subgroup
 * call, or a batch of work item posts), or a whole work group.
 */
enum efa_xpu_group_kind {
	EFA_XPU_GROUP_SELF,	/* one thread: meeting and passing are no-ops */
	EFA_XPU_GROUP_LANES,	/* the lanes of one warp in mask */
	EFA_XPU_GROUP_BLOCK,	/* every thread of the work group */
};

struct efa_xpu_group {
	enum efa_xpu_group_kind kind;
	int		   rank;	/* this thread's index in the group */
	int		   size;	/* threads taking part */
	int		   leader;	/* 1 in rank 0, which does the bookkeeping */
	unsigned long long mask;	/* subgroup lanes taking part */
	int		   leader_lane;	/* the leader's lane in the subgroup */
};

/**
 * Wait until every member of the group has arrived. A group of one has nothing
 * to wait for. Used for the entry barrier of a call; will also be used between
 * the steps of posts and CQ reads.
 */
FI_XPU_FUNC void
efa_xpu_group_sync(struct efa_xpu_group *g)
{
	if (g->kind == EFA_XPU_GROUP_LANES)
		EFA_XPU_SUBGROUP_SYNC(g->mask);
	else if (g->kind == EFA_XPU_GROUP_BLOCK)
		EFA_XPU_WORK_GROUP_SYNC();
}

/*
 * Set up @g as the group of lanes in @mask, which must all belong to one warp.
 * The lowest lane in @mask is the leader, and each lane's rank counts the lanes
 * of @mask below it. Used by efa_xpu_group_enter() for a subgroup call (the
 * whole warp) and by efa_xpu_group_coalesce() for a batch of work item posts.
 */
FI_XPU_FUNC void
efa_xpu_group_lanes(struct efa_xpu_group *g, unsigned long long mask)
{
	unsigned int lane = EFA_XPU_SUBGROUP_LANE();

	g->kind = EFA_XPU_GROUP_LANES;
	g->mask = mask;
	g->leader_lane = EFA_XPU_SUBGROUP_LEADER_LANE(mask);
	g->leader = (lane == (unsigned int) g->leader_lane);
	/*
	 * Rank is the count of mask lanes below this one, not the lane
	 * number, so ranks are dense and the reserved slot range contiguous.
	 */
	g->size = EFA_XPU_SUBGROUP_POPC(mask);
	g->rank = EFA_XPU_SUBGROUP_POPC(mask & ((1ULL << lane) - 1ULL));
}

/**
 * Return the mask of every lane in this thread's warp, whether or not they are
 * converged: fi_xpu(3) makes the whole warp the group of an FI_XPU_SUBGROUP
 * call. The last warp of a work group whose size is not a multiple of the warp
 * size gets only its real lanes. Used by efa_xpu_group_enter().
 */
FI_XPU_FUNC unsigned long long
efa_xpu_subgroup_warp_mask(void)
{
#ifdef EFA_XPU_DEVICE_COMPILE
	unsigned int width = (unsigned int) warpSize;
	unsigned int first = (unsigned int) EFA_XPU_THREAD_RANK() & ~(width - 1u);
	unsigned int lanes = (unsigned int) EFA_XPU_WORK_GROUP_SIZE() - first;

	if (lanes > width)
		lanes = width;
	return lanes >= 64u ? ~0ULL : (1ULL << lanes) - 1ULL;
#else
	return 1ULL;
#endif
}

/**
 * Set up the group for a call made at @scope: the calling thread alone, its
 * warp, or its work group. The members then meet at an entry barrier, so the
 * call sees everything any member wrote before it. Returns 0, or -FI_EOPNOTSUPP
 * before anyone waits if @scope is not a scope. Will be used first by every
 * device call that takes a scope.
 */
FI_XPU_FUNC int
efa_xpu_group_enter(struct efa_xpu_group *g, int scope)
{
	g->kind = EFA_XPU_GROUP_SELF;
	g->mask = 0;
	g->leader_lane = 0;
	g->rank = 0;
	g->size = 1;

	switch (scope) {
	case FI_XPU_WORK_ITEM:
		g->leader = 1;
		break;
	case FI_XPU_SUBGROUP:
		efa_xpu_group_lanes(g, efa_xpu_subgroup_warp_mask());
		break;
	case FI_XPU_WORK_GROUP:
		g->kind = EFA_XPU_GROUP_BLOCK;
		g->rank = (int) EFA_XPU_THREAD_RANK();
		g->size = (int) EFA_XPU_WORK_GROUP_SIZE();
		g->leader = (g->rank == 0);
		break;
	default:
		/* Not a scope. */
		g->leader = 0;
		g->size = 0;
		return -FI_EOPNOTSUPP;
	}

	/* Entry barrier: the operation sees what every member prepared. */
	efa_xpu_group_sync(g);
	return 0;
}

/**
 * Return whether @pred is true in every lane of a batch of work item posts,
 * the group efa_xpu_group_coalesce() makes; a batch of one lane gets its own
 * @pred. Will be used by posts to take one decision for a whole batch, such as
 * deferring its doorbell.
 */
FI_XPU_FUNC int
efa_xpu_group_all(struct efa_xpu_group *g, int pred)
{
	return EFA_XPU_SUBGROUP_BALLOT(g->mask, pred) == g->mask;
}

/**
 * Return the leader's @val in every thread of the group. Each thread passes its
 * own @val, but only the leader's is returned. Used by efa_xpu_group_leave();
 * will be used by posts and CQ reads to share what the leader claimed.
 */
FI_XPU_FUNC uint32_t
efa_xpu_group_bcast_u32(struct efa_xpu_group *g, uint32_t val)
{
	if (g->kind == EFA_XPU_GROUP_LANES)
		return (uint32_t) EFA_XPU_SUBGROUP_BCAST(g->mask, val,
							 g->leader_lane);
#ifdef EFA_XPU_DEVICE_COMPILE
	if (g->kind == EFA_XPU_GROUP_BLOCK) {
		EFA_XPU_SHARED uint32_t group_val;

		if (g->leader)
			group_val = val;
		EFA_XPU_WORK_GROUP_SYNC();
		val = group_val;
		/* Hold the group until every thread has read it, so the next
		 * call through here can reuse the same storage. */
		EFA_XPU_WORK_GROUP_SYNC();
	}
#endif
	/* A group of one is its own leader. */
	return val;
}

/**
 * Return the lowest rank whose @pred is true, or the group size if none is.
 * Every thread gets the same answer. Will be used by posts and CQ reads to stop
 * at the first entry that cannot go ahead.
 */
FI_XPU_FUNC uint32_t
efa_xpu_group_first(struct efa_xpu_group *g, int pred)
{
	if (g->kind == EFA_XPU_GROUP_LANES) {
		unsigned long long hits = (unsigned long long)
			EFA_XPU_SUBGROUP_BALLOT(g->mask, pred);
		int lane;

		if (!hits)
			return (uint32_t) g->size;
		lane = EFA_XPU_SUBGROUP_LEADER_LANE(hits);
		return (uint32_t) EFA_XPU_SUBGROUP_POPC(g->mask &
							((1ULL << lane) - 1ULL));
	}
#ifdef EFA_XPU_DEVICE_COMPILE
	if (g->kind == EFA_XPU_GROUP_BLOCK) {
		EFA_XPU_SHARED uint32_t group_first;
		uint32_t first;

		if (g->leader)
			group_first = (uint32_t) g->size;
		EFA_XPU_WORK_GROUP_SYNC();
		if (pred)
			EFA_XPU_ATOMIC_MIN(&group_first, (uint32_t) g->rank);
		EFA_XPU_WORK_GROUP_SYNC();
		first = group_first;
		/* Hold the group until every thread has read it, so the next
		 * call through here can reuse the same storage. */
		EFA_XPU_WORK_GROUP_SYNC();
		return first;
	}
#endif
	return pred ? 0 : (uint32_t) g->size;
}

/**
 * Return the lanes of @mask whose @val equals this lane's. CUDA does this in
 * one instruction, __match_any_sync() (sm_70 and later). Elsewhere it takes one
 * round per distinct value: the lowest remaining lane broadcasts its value, and
 * the lanes holding it vote and drop out. Used by efa_xpu_group_coalesce();
 * will also be used by CQ reads.
 */
FI_XPU_FUNC unsigned long long
efa_xpu_subgroup_match(unsigned long long mask, uint64_t val)
{
#if defined(__CUDACC__)
	return (unsigned long long) __match_any_sync((unsigned int) mask,
						     (unsigned long long) val);
#else
	unsigned long long left = mask, mine = 0;

	while (left) {
		int lead = EFA_XPU_SUBGROUP_LEADER_LANE(left);
		uint32_t lo = (uint32_t) EFA_XPU_SUBGROUP_BCAST(left, (uint32_t) val,
								lead);
		uint32_t hi = (uint32_t) EFA_XPU_SUBGROUP_BCAST(left,
					(uint32_t) (val >> 32), lead);
		uint64_t v = ((uint64_t) hi << 32) | lo;
		unsigned long long same = (unsigned long long)
			EFA_XPU_SUBGROUP_BALLOT(left, val == v);

		if (val == v)
			mine = same;
		left &= ~same;
	}
	return mine;
#endif
}

/**
 * Group the converged lanes of this warp that are making a work item call on
 * the same @key (an endpoint or a queue) into one batch with its own leader.
 * Lanes naming different objects, such as a proxy warp driving one QP per lane,
 * form separate batches. No thread waits for another, and a thread that arrives
 * alone is a batch of one. Will be used by every post.
 */
FI_XPU_FUNC void
efa_xpu_group_coalesce(struct efa_xpu_group *g, const void *key)
{
	unsigned long long mask = (unsigned long long) EFA_XPU_SUBGROUP_MASK();
	uint64_t val = (uint64_t) (uintptr_t) key;

	efa_xpu_group_lanes(g, efa_xpu_subgroup_match(mask, val));
}

/**
 * End a call: every thread returns the leader's @ret, and a group of one
 * returns its own. In a work group the closing barrier also holds the group
 * until the operation is issued. Will be used last by every device call that
 * takes a scope.
 */
FI_XPU_FUNC int
efa_xpu_group_leave(struct efa_xpu_group *g, int ret)
{
	return (int) efa_xpu_group_bcast_u32(g, (uint32_t) ret);
}

FI_XPU_FUNC struct efa_xpu_ep *
efa_xpu_ep_resolve(void *ep)
{
	struct fid_xpu *fid = (struct fid_xpu *)ep;

	return (struct efa_xpu_ep *)(uintptr_t)fid->prov_ctx;
}

#define EFA_XPU_VERSION_MIN	FI_VERSION(2, 7)

FI_XPU_FUNC int
efa_xpu_ep_compat(struct efa_xpu_ep *ep)
{
	return FI_VERSION_GE(ep->version, EFA_XPU_VERSION_MIN);
}

FI_XPU_FUNC void
efa_xpu_init_meta(struct efa_io_tx_meta_desc *md, uint32_t op_type,
		  struct efa_xpu_peer *peer)
{
	md->ctrl1 = (uint8_t)(EFA_IO_TX_META_DESC_META_DESC_MASK |
			      (op_type & EFA_IO_TX_META_DESC_OP_TYPE_MASK));
	md->ctrl2 = (uint8_t)(EFA_IO_TX_META_DESC_FIRST_MASK |
			      EFA_IO_TX_META_DESC_LAST_MASK |
			      EFA_IO_TX_META_DESC_COMP_REQ_MASK);
	md->ah = peer->ahn;
	md->dest_qp_num = peer->remote_qpn;
	md->qkey = peer->remote_qkey;
}

FI_XPU_FUNC void
efa_xpu_set_remote(struct efa_io_remote_mem_addr *d,
		   uint32_t key, uint64_t addr, uint32_t len)
{
	d->length = len;
	d->rkey = key;
	d->buf_addr_lo = (uint32_t)(addr & 0xFFFFFFFF);
	d->buf_addr_hi = (uint32_t)(addr >> 32);
}

FI_XPU_FUNC void
efa_xpu_set_tx_buf(struct efa_io_tx_buf_desc *d,
		   uint32_t key, uint64_t addr, uint32_t len)
{
	d->length = len;
	d->lkey = key & EFA_IO_TX_BUF_DESC_LKEY_MASK;
	d->buf_addr_lo = (uint32_t)(addr & 0xFFFFFFFF);
	d->buf_addr_hi = (uint32_t)(addr >> 32);
}

/* Reverse the bytes of a 32-bit word, written out for CUDA and HIP. */
FI_XPU_FUNC uint32_t
efa_xpu_bswap32(uint32_t v)
{
	return (v << 24) | ((v & 0xFF00u) << 8) | ((v >> 8) & 0xFF00u) |
	       (v >> 24);
}

/*
 * Carry @data as the immediate, the way efa_send_wr_set_imm_data() does on the
 * host: libfabric passes the application's value as rdma-core's big-endian
 * immediate, which rdma-core stores with be32toh(), so the descriptor holds it
 * byte swapped on a little-endian host. A CQ read swaps it back.
 */
FI_XPU_FUNC void
efa_xpu_set_imm(struct efa_io_tx_meta_desc *md, uint64_t data)
{
	md->immediate_data = efa_xpu_bswap32((uint32_t) data);
	md->ctrl1 |= EFA_IO_TX_META_DESC_HAS_IMM_MASK;
}

/*
 * A receive with several buffers takes one descriptor per buffer. As in
 * rdma-core's efa_post_recv(), only the first carries FIRST and the request id
 * and only the last carries LAST.
 */
FI_XPU_FUNC void
efa_xpu_set_rx_desc(struct efa_io_rx_desc *rqe, uint64_t addr, size_t len,
		    uint32_t lkey, uint16_t req_id, int first, int last)
{
	rqe->buf_addr_lo = (uint32_t)(addr & 0xFFFFFFFF);
	rqe->buf_addr_hi = (uint32_t)(addr >> 32);
	rqe->req_id = first ? req_id : 0;
	rqe->length = len > UINT16_MAX ? UINT16_MAX : (uint16_t)len;
	rqe->lkey_ctrl = (lkey & EFA_IO_RX_DESC_LKEY_MASK) |
			 (first ? EFA_IO_RX_DESC_FIRST_MASK : 0) |
			 (last ? EFA_IO_RX_DESC_LAST_MASK : 0);
}

#include "fi_xpu_device_efa_wr.h"

#endif /* FI_XPU_HAVE_EFA */

#endif /* FI_XPU_DEVICE_EFA_H */
