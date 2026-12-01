/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. */

#ifndef FI_XPU_DEVICE_EFA_H
#define FI_XPU_DEVICE_EFA_H

/*
 * EFA provider - XPU device-side implementation, included by fi_xpu_device.h,
 * which dispatches on prov_id.
 *
 * The host export calls fill in the endpoint, CQ and counter handles below
 * and copy them to device memory. The structs are defined only so the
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
#include <rdma/fi_eq.h>
#include "fi_efa_errno.h"
#include "fi_efa_io_defs.h"
#include "fi_ext_efa.h"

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

/* Unroll the next loop in a GPU compile, so its loads issue together. */
#if defined(__CUDACC__) || defined(__HIPCC__)
#define EFA_XPU_UNROLL _Pragma("unroll")
#else
#define EFA_XPU_UNROLL
#endif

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
};

/*
 * CQ concurrency: a read claims the completions it takes by advancing cc with
 * a compare and swap, and only the thread that advanced it reports them, so
 * overlapping reads from any thread, group, block or kernel take disjoint
 * runs.
 */
/*
 * Per-QP state a device CQ read needs: the done cursors it advances for each
 * queue and, where used, the context tables. A completion names its QP only
 * by number, so qp_map is indexed by the QPN's low bits and the row's qpn is
 * checked. It has as many rows as the provider's QP table (max_qp rounded up
 * to a power of two), so no two live QPs share a row. A row is added when an
 * endpoint reporting to the CQ is exported (before or after the CQ) and
 * removed when it closes; state is stored last on add and first on removal,
 * so a read sees a row whole or not at all.
 */
enum {
	EFA_XPU_CQ_QP_EMPTY,
	EFA_XPU_CQ_QP_LIVE,
};

struct efa_xpu_cq_qp {
	uint32_t		qpn;
	uint32_t		state;		/* EFA_XPU_CQ_QP_* */
	uint32_t		*sq_done;	/* SQ's done cursor, or NULL */
	uint32_t		*rq_done;	/* RQ's done cursor, or NULL */
	const uint64_t		*sq_ctx;	/* or NULL: 64-bit request IDs */
	const uint64_t		*rq_ctx;
	uint32_t		*sq_slot_done;	/* slot_done, with sq_ctx */
	uint32_t		*rq_slot_done;	/* slot_done, with rq_ctx */
	uint32_t		sq_mask;
	uint32_t		rq_mask;
	uint16_t		sq_gen;		/* QP generation, as in req_id */
	uint16_t		rq_gen;
	uint32_t		pad0;
};

struct efa_xpu_cq {
	uint32_t		version;	/* FI_VERSION() of the exporter */
	uint32_t		pad0;
	uint32_t		cc;
	int32_t			init_phase;
	uint32_t		queue_mask;
	uint32_t		queue_size_shift;
	uint32_t		entry_size;	/* NIC completion size */
	uint32_t		format;		/* enum fi_cq_format */
	uint8_t			*buf;
	uint32_t		user_entry_size;/* one entry in that format */
	uint32_t		qp_map_mask;	/* qp_map rows - 1 */
	struct efa_xpu_cq_qp	*qp_map;
};

struct efa_xpu_cntr {
	uint32_t		version;	/* FI_VERSION() of the exporter */
	uint32_t		pad0;
	volatile uint64_t	*value;
	volatile uint64_t	*err_value;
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
#if !defined(EFA_XPU_DEVICE_COMPILE) && defined(EFA_XPU_TEST_BCAST)
	/*
	 * A host build runs one thread, so the posting core's unit tests
	 * emulate a batch by making the same call once per rank, and replay
	 * the leader's broadcasts to the later ranks (efa_test_bcast() in
	 * efa_gtest_xpu.cc). Not defined outside those tests.
	 */
	return EFA_XPU_TEST_BCAST(g, val);
#endif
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

FI_XPU_FUNC struct efa_xpu_cq *
efa_xpu_cq_resolve(void *cq)
{
	struct fid_xpu *fid = (struct fid_xpu *)cq;

	return (struct efa_xpu_cq *)(uintptr_t)fid->prov_ctx;
}

FI_XPU_FUNC struct efa_xpu_cntr *
efa_xpu_cntr_resolve(void *cntr)
{
	struct fid_xpu *fid = (struct fid_xpu *)cntr;

	return (struct efa_xpu_cntr *)(uintptr_t)fid->prov_ctx;
}

#define EFA_XPU_VERSION_MIN	FI_VERSION(2, 7)

FI_XPU_FUNC int
efa_xpu_ep_compat(struct efa_xpu_ep *ep)
{
	return FI_VERSION_GE(ep->version, EFA_XPU_VERSION_MIN);
}

FI_XPU_FUNC int
efa_xpu_cq_compat(struct efa_xpu_cq *cq)
{
	return FI_VERSION_GE(cq->version, EFA_XPU_VERSION_MIN);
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

/*
 * Work queue production
 *
 * Posting is lock free. A poster claims a run of slots, one per descriptor,
 * with a compare and swap of pc, writes its descriptors, then rings the
 * doorbell once released reaches its first slot. Claiming keeps posters out
 * of each other's slots; ringing in slot order keeps the doorbell from naming
 * a descriptor still being written.
 */

/**
 * Ring the doorbell up to, not including, slot @target. Only the turn holder
 * may call this; the descriptors in [db_rung, target) were published by
 * earlier turn holders. Each writer fenced its own descriptor before handing
 * it on, so no fence is needed before the doorbell write: it only has to
 * follow the read that observed the turn, which it depends on.
 */
FI_XPU_FUNC void
efa_xpu_wq_ring(struct efa_xpu_wq *wq, uint32_t target)
{
	*wq->db = target;
	EFA_XPU_FENCE_SYSTEM();	/* order the doorbell MMIO write */

	EFA_XPU_STORE(&wq->db_rung, target);
}

/**
 * How many of the @want slots from @base fit within the queue depth, judged
 * against done, the CQ reader's cursor. The cached done_seen is tried first,
 * so done, possibly host memory, is read only when the cache shows too little
 * room. Only CQ reads (often fi_cq_read() on the host) free room, so posts
 * return -FI_EAGAIN rather than wait, which could deadlock a kernel that also
 * reads its own completions.
 *
 * @fresh is set if done was read, so the caller must order that read before
 * its stores (see efa_xpu_wq_claim()).
 */
FI_XPU_FUNC uint32_t
efa_xpu_wq_room(struct efa_xpu_wq *wq, uint32_t base, uint32_t want,
		int *fresh)
{
	uint32_t seen, used;

	seen = EFA_XPU_LOAD(&wq->done_seen);
	used = base - seen;
	if (used > wq->depth || wq->depth - used < want) {
		*fresh = 1;
		seen = EFA_XPU_LOAD(wq->done);
		/*
		 * A hint for the next poster, so a racing store of an older
		 * value only costs it one more read of done.
		 */
		EFA_XPU_STORE(&wq->done_seen, seen);
		used = base - seen;
		if (used > wq->depth)
			return 0;
	}

	return wq->depth - used < want ? wq->depth - used : want;
}

/**
 * Whether @slot's context table entry is free: every earlier use of it has
 * had its completion read. slot >> queue_size_shift counts earlier uses of
 * entry slot & queue_mask and slot_done[entry] counts completions read there;
 * they are compared modulo the 32 - queue_size_shift pass bits by shifting
 * the difference left. The count only grows, so a free slot stays free for
 * its claimer.
 */
FI_XPU_FUNC int
efa_xpu_wq_slot_free(const struct efa_xpu_wq *wq, uint32_t slot)
{
	const uint32_t *done = &wq->slot_done[slot & wq->queue_mask];
	uint32_t pass = slot >> wq->queue_size_shift;

	return !(uint32_t)((EFA_XPU_LOAD(done) - pass) << wq->queue_size_shift);
}

/**
 * Wait for the posters in flight below @b to hand off, then return ~0u so the
 * claim looks again. A refused post cannot ring, so it must not return
 * -FI_EAGAIN while one of them might still defer its doorbell after seeing
 * room this post did not. Room only grows, so a refusal that follows every
 * handoff below @b means the last of them found the queue full and rang.
 *
 * The refusal read done before it read released, so a handoff seen complete
 * may have seen room the refusal did not. The claim looks again even then,
 * once per @b, so its last look reads done after the handoffs.
 */
FI_XPU_FUNC uint32_t
efa_xpu_wq_wait_handoffs(struct efa_xpu_wq *wq, uint32_t b)
{
	while (EFA_XPU_LOAD(&wq->released) != b &&
	       EFA_XPU_LOAD(&wq->pc) == b)
		;
	/* Order the handoff's reads of done before this poster's. */
	EFA_XPU_FENCE_DEVICE();
	return ~0u;
}

/**
 * Claim slots for batch @g; returns the count and the first slot in @base,
 * the same in every thread. The batch gets a prefix of its ranks: those within
 * the depth (efa_xpu_wq_room()) and, with a context table, those with free
 * entries up to the first busy one (efa_xpu_wq_slot_free()). The rest get
 * -FI_EAGAIN. The leader claims with a compare and swap of pc and retries if
 * another poster claimed in between, and looks once more after a refusal
 * (efa_xpu_wq_wait_handoffs()).
 */
FI_XPU_FUNC uint32_t
efa_xpu_wq_claim(struct efa_xpu_wq *wq, struct efa_xpu_group *g,
		 uint32_t *base)
{
	uint32_t want = (uint32_t) g->size;
	uint32_t b = 0, n, looked_b = 0;
	int fresh = 0, looked = 0;

	for (;;) {
		if (g->leader)
			b = EFA_XPU_LOAD(&wq->pc);
		b = efa_xpu_group_bcast_u32(g, b);

		n = want;
		if (wq->ctx)
			n = efa_xpu_group_first(g, !efa_xpu_wq_slot_free(
				wq, b + (uint32_t) g->rank));

		if (g->leader) {
			n = efa_xpu_wq_room(wq, b, n, &fresh);
			/* ~0u: another poster claimed first, look again. */
			if (n && EFA_XPU_ATOMIC_CAS(&wq->pc, b, b + n) != b)
				n = ~0u;
			else if (!n && (!looked || looked_b != b)) {
				n = efa_xpu_wq_wait_handoffs(wq, b);
				looked = 1;
				looked_b = b;
			}
		}
		n = efa_xpu_group_bcast_u32(g, n);
		if (n != ~0u)
			break;
	}

	/*
	 * Order the reads that found the slots and entries free before the
	 * stores that fill them. A claim the cache had room for read nothing
	 * new: the poster that last read done fenced after it.
	 */
	if (n && (fresh || wq->ctx))
		EFA_XPU_FENCE_DEVICE();
	*base = b;
	return n;
}

/**
 * Whether the queue can take a post at @slot: there is room for one more slot
 * and, with a context table, the slot's entry is free. @fresh is set as by
 * efa_xpu_wq_room().
 */
FI_XPU_FUNC int
efa_xpu_wq_can_take(struct efa_xpu_wq *wq, uint32_t slot, int *fresh)
{
	if (!efa_xpu_wq_room(wq, slot, 1, fresh))
		return 0;

	return !wq->ctx || efa_xpu_wq_slot_free(wq, slot);
}

/**
 * Wait until the @count claimed slots from @base may be written without the
 * unrung run exceeding the NIC staging limit. This waits only for
 * earlier posters still in their post calls, never for completions; depth was
 * checked at claim time (efa_xpu_wq_claim()).
 */
FI_XPU_FUNC void
efa_xpu_wq_wait_room(struct efa_xpu_wq *wq, uint32_t base, uint32_t count)
{
	uint32_t max_batch = wq->max_batch;
	uint32_t next = base + count;

	/*
	 * Ring rather than wait to be rung: a poster that deferred its
	 * doorbell has already handed on the turn and will not return. Only
	 * the turn holder rings, up to its own first slot, below which every
	 * deferred descriptor is already written.
	 */
	while ((next - EFA_XPU_LOAD(&wq->db_rung)) > max_batch) {
		if (EFA_XPU_LOAD(&wq->released) == base) {
			uint32_t db_rung = EFA_XPU_LOAD(&wq->db_rung);

			if (db_rung != base)
				efa_xpu_wq_ring(wq, base);
		}
	}
}

/**
 * Pass the turn for the @count slots from @base to the next poster, ringing
 * the doorbell first unless @defer leaves it to a later post. The descriptors
 * must already be published, since a fence orders only its own thread's
 * writes. The exception is @solo, a batch of one: its descriptor is the
 * caller's, so it is published here after taking the turn, and that one fence
 * also orders the doorbell after the observed handoff.
 */
FI_XPU_FUNC void
efa_xpu_wq_handoff(struct efa_xpu_wq *wq, uint32_t base, uint32_t count,
		   int defer, int solo)
{
	uint32_t next = base + count;
	uint32_t db_rung;
	int fresh = 0;

	/* Take the turn in slot order, which keeps the doorbell sane. */
	while (EFA_XPU_LOAD(&wq->released) != base)
		;

	if (solo)
		EFA_XPU_FENCE_SYSTEM();

	db_rung = EFA_XPU_LOAD(&wq->db_rung);

	/*
	 * Ring past this run, not just the deferred ones: holding the turn
	 * means everything below is written, so one doorbell drains it all.
	 * A deferred post rings anyway when it leaves the queue unable to take
	 * another, since only the CQ reads this doorbell leads to free room.
	 */
	if (!defer || (next - db_rung) >= wq->max_batch ||
	    !efa_xpu_wq_can_take(wq, next, &fresh))
		efa_xpu_wq_ring(wq, next);
	else if (fresh)
		/* A claim that trusts the done_seen stored here relies on it. */
		EFA_XPU_FENCE_DEVICE();

	EFA_XPU_STORE(&wq->released, next);
}

/*
 * Batch posting
 *
 * A batch is the work item posts that reach a queue together (see
 * efa_xpu_group_coalesce()). The leader claims one contiguous run of slots
 * (efa_xpu_wq_claim()) and broadcasts its base, each thread writes its own
 * descriptor at base + rank, and the leader hands the descriptors to the NIC.
 *
 * The run is walked in chunks of at most max_batch, the number of
 * descriptors the NIC stages between doorbells:
 *
 *	efa_xpu_post_begin(&p, wq, &g, flags);
 *	while (efa_xpu_post_next(&p))
 *		if (p.active)
 *			<write this thread's descriptor into slot p.slot>
 *
 * efa_xpu_post_next() closes the previous chunk before opening the next, so
 * the loop body needs no barrier. Closing a chunk is a barrier across the
 * batch, so every thread must run the loop to completion, active or not.
 */
struct efa_xpu_post {
	struct efa_xpu_wq *wq;
	struct efa_xpu_group *g;
	uint32_t base;		/* the batch's first slot */
	uint32_t size;		/* ranks granted a slot */
	uint32_t next_rank;	/* rank the next chunk starts at */
	uint32_t chunk_base;	/* the open chunk's first slot */
	uint32_t chunk_size;
	uint32_t slot;		/* this thread's slot, if active */
	int active;		/* this thread writes this chunk */
	int open;		/* a chunk is open */
	int defer;		/* FI_MORE: leave the doorbell */
};

FI_XPU_FUNC void
efa_xpu_post_begin(struct efa_xpu_post *p, struct efa_xpu_wq *wq,
		   struct efa_xpu_group *g, uint64_t flags)
{
	uint32_t base = 0;

	p->wq = wq;
	p->g = g;
	p->next_rank = 0;
	p->chunk_base = 0;
	p->chunk_size = 0;
	p->slot = 0;
	p->active = 0;
	p->open = 0;
	p->defer = efa_xpu_group_all(g, !!(flags & FI_MORE));

	/* One claim for the batch, which is what makes the run contiguous. */
	p->size = efa_xpu_wq_claim(wq, g, &base);
	p->base = base;

	/* Lanes refused return an error, which must flush deferred work. */
	if (p->size < (uint32_t) g->size)
		p->defer = 0;
}

/* What a member of the batch returns: 0 if it was granted a slot. */
FI_XPU_FUNC int
efa_xpu_post_result(const struct efa_xpu_post *p)
{
	return (uint32_t) p->g->rank < p->size ? 0 : -FI_EAGAIN;
}

FI_XPU_FUNC void
efa_xpu_post_open(struct efa_xpu_post *p)
{
	struct efa_xpu_group *g = p->g;
	uint32_t max_batch = p->wq->max_batch;
	uint32_t first = p->next_rank;
	uint32_t size = p->size - first;

	if (size > max_batch)
		size = max_batch;

	p->chunk_base = p->base + first;
	p->chunk_size = size;
	p->next_rank = first + size;

	/*
	 * The leader makes room for the whole chunk before any of it is
	 * written, so the batch waits once here instead of once per thread.
	 */
	if (g->leader)
		efa_xpu_wq_wait_room(p->wq, p->chunk_base, size);
	efa_xpu_group_sync(g);

	p->active = ((uint32_t)g->rank >= first &&
		     (uint32_t)g->rank < p->next_rank);
	p->slot = p->active ? p->chunk_base + ((uint32_t)g->rank - first) : 0;
	p->open = 1;
}

FI_XPU_FUNC void
efa_xpu_post_close(struct efa_xpu_post *p)
{
	struct efa_xpu_group *g = p->g;

	/*
	 * A batch of one (every group-scope post, or a lone work item post) has
	 * no other descriptor to wait for: its fence is taken after the turn
	 * (efa_xpu_wq_handoff()), so one fence publishes the descriptor and
	 * orders the doorbell, with no group to hold.
	 */
	if (g->size == 1) {
		efa_xpu_wq_handoff(p->wq, p->chunk_base, p->chunk_size,
				   p->defer, 1);
		p->open = 0;
		return;
	}

	/*
	 * A fence orders only the issuing thread's writes, so each thread
	 * publishes its own descriptor before the leader hands the chunk on.
	 */
	EFA_XPU_FENCE_SYSTEM();
	efa_xpu_group_sync(g);

	if (g->leader)
		efa_xpu_wq_handoff(p->wq, p->chunk_base, p->chunk_size,
				   p->defer, 0);

	/*
	 * Hold the group until the chunk is handed on, so the next chunk sees a
	 * release cursor that covers this one. Not needed after the last chunk.
	 */
	if (p->next_rank < p->size)
		efa_xpu_group_sync(g);
	p->open = 0;
}

FI_XPU_FUNC int
efa_xpu_post_next(struct efa_xpu_post *p)
{
	if (p->open)
		efa_xpu_post_close(p);

	if (p->next_rank >= p->size)
		return 0;

	efa_xpu_post_open(p);
	return 1;
}

/*
 * Copy @size bytes (a multiple of 8) to the MMIO ring as 64-bit stores, like
 * the host's mmio_memcpy_x64(). @src is read with memcpy, not through a
 * uint64_t pointer, which the compiler may assume does not alias the
 * descriptor's field stores.
 */
FI_XPU_FUNC void
efa_xpu_mmio_memcpy_x64(uint64_t *dst, const void *src, size_t size)
{
	size_t i;

	for (i = 0; i < size / sizeof(*dst); i++) {
		uint64_t word;

		memcpy(&word, (const uint8_t *) src + i * sizeof(word),
		       sizeof(word));
		dst[i] = word;
	}
}

/*
 * Write the WQE's request ID: the application's context with 64-bit request
 * IDs, or the slot when the context goes in the queue's context table (see
 * efa_xpu_post_wqe_batch()).
 */
FI_XPU_FUNC void
efa_xpu_set_wrid(struct efa_io_tx_meta_desc *md, void *context)
{
	uint64_t wr_id = (uint64_t)(uintptr_t)context;

	md->req_id = (uint16_t)wr_id;
	md->req_id_ex.w[0] = (uint16_t)(wr_id >> 16);
	md->req_id_ex.w[1] = (uint16_t)(wr_id >> 32);
	md->req_id_ex.w[2] = (uint16_t)(wr_id >> 48);
}

/**
 * Post one send queue descriptor per thread of the batch @g.
 *
 * Each thread's WQE arrives built in the 128-byte layout, as on the host; this
 * adds the slot-dependent parts, the phase bit and the request ID, and copies
 * as much of it as one of the queue's entries holds (64 or 128 bytes). With
 * 64-bit request IDs the request ID is @context; otherwise it is the slot, and
 * @context is stored in the queue's context table before the fence that
 * publishes the descriptor.
 *
 * Returns 0 if posted, or -FI_EAGAIN if the queue had no room (see
 * efa_xpu_wq_claim()).
 */
FI_XPU_FUNC int
efa_xpu_post_wqe_batch(struct efa_xpu_ep *ep, struct efa_xpu_group *g,
		       struct efa_io_tx_wqe_128 *wqe, void *context,
		       uint64_t flags)
{
	/* A 128-byte entry takes the whole WQE, any other entry 64 bytes. */
	int wide = ep->sq.entry_size >= (uint32_t)sizeof(*wqe);
	struct efa_xpu_post p;

	efa_xpu_post_begin(&p, &ep->sq, g, flags);

	while (efa_xpu_post_next(&p)) {
		uint32_t sq_offset;
		uint64_t *dst;

		if (!p.active)
			continue;

		/* Phase bit */
		wqe->meta.ctrl2 &= (uint8_t)~EFA_IO_TX_META_DESC_PHASE_MASK;
		if ((ep->sq.init_phase ^
		     (int)(p.slot >> ep->sq.queue_size_shift)) & 1)
			wqe->meta.ctrl2 |= EFA_IO_TX_META_DESC_PHASE_MASK;

		if (ep->sq.ctx) {
			ep->sq.ctx[p.slot & ep->sq.queue_mask] =
				(uint64_t)(uintptr_t)context;
			efa_xpu_set_wrid(&wqe->meta, (void *)(uintptr_t)
					 ((p.slot & ep->sq.queue_mask) |
					  ep->sq.shifted_gen));
		} else {
			efa_xpu_set_wrid(&wqe->meta, context);
		}

		/* Write the descriptor to its SQ slot (BAR MMIO). */
		sq_offset = (p.slot & ep->sq.queue_mask) * ep->sq.entry_size;
		dst = (uint64_t *)(ep->sq.buf + sq_offset);
		/* Constant sizes, so each copy unrolls into its stores. */
		if (wide)
			efa_xpu_mmio_memcpy_x64(dst, wqe, sizeof(*wqe));
		else
			efa_xpu_mmio_memcpy_x64(dst, wqe,
						sizeof(struct efa_io_tx_wqe));
	}

	return efa_xpu_post_result(&p);
}

/*
 * Post this thread's send queue descriptor, in a batch with the converged lanes
 * posting with it. Will be used by the endpoint device calls.
 */
FI_XPU_FUNC int
efa_xpu_post_wqe(struct efa_xpu_ep *ep, struct efa_io_tx_wqe_128 *wqe,
		 void *context, uint64_t flags)
{
	struct efa_xpu_group batch;

	efa_xpu_group_coalesce(&batch, ep);
	return efa_xpu_post_wqe_batch(ep, &batch, wqe, context, flags);
}

/**
 * Post one receive descriptor per thread of the batch @g.
 *
 * Room is bounded as on the send queue (see efa_xpu_wq_claim()). A receive
 * descriptor has no phase bit and a 16-bit request ID, which carries the
 * slot; @context goes in the queue's context table at that slot.
 *
 * Returns 0 or -FI_EAGAIN per thread, as efa_xpu_post_wqe_batch() does.
 */
FI_XPU_FUNC int
efa_xpu_post_rqe_batch(struct efa_xpu_ep *ep, struct efa_xpu_group *g,
		       void *buf, size_t len, uint32_t lkey, void *context,
		       uint64_t flags)
{
	struct efa_xpu_post p;

	efa_xpu_post_begin(&p, &ep->rq, g, flags);

	while (efa_xpu_post_next(&p)) {
		struct efa_io_rx_desc rqe;
		uint32_t rq_offset;
		uint32_t *dst;
		size_t i;

		if (!p.active)
			continue;

		if (ep->rq.ctx) {
			ep->rq.ctx[p.slot & ep->rq.queue_mask] =
				(uint64_t)(uintptr_t)context;
		}

		efa_xpu_set_rx_desc(&rqe, (uint64_t)(uintptr_t)buf, len, lkey,
				    (uint16_t)((p.slot & ep->rq.queue_mask) |
					       ep->rq.shifted_gen), 1, 1);

		/* Gathered with memcpy for the reason given in
		 * efa_xpu_mmio_memcpy_x64(). */
		rq_offset = (p.slot & ep->rq.queue_mask) *
			    (uint32_t)sizeof(rqe);
		dst = (uint32_t *)(ep->rq.buf + rq_offset);
		for (i = 0; i < sizeof(rqe) / sizeof(*dst); i++) {
			uint32_t word;

			memcpy(&word, (const uint8_t *)&rqe + i * sizeof(word),
			       sizeof(word));
			dst[i] = word;
		}
	}

	return efa_xpu_post_result(&p);
}

/*
 * Post this thread's receive descriptor, batched as on the send queue. Will be
 * used by the receive device call.
 */
FI_XPU_FUNC int
efa_xpu_post_rqe(struct efa_xpu_ep *ep, void *buf, size_t len, uint32_t lkey,
		 void *context, uint64_t flags)
{
	struct efa_xpu_group batch;

	efa_xpu_group_coalesce(&batch, ep);
	return efa_xpu_post_rqe_batch(ep, &batch, buf, len, lkey, context,
				      flags);
}

/* Start a send queue descriptor for @op_type to @peer. */
FI_XPU_FUNC void
efa_xpu_init_wqe(struct efa_io_tx_wqe_128 *wqe, uint32_t op_type,
		 struct efa_xpu_peer *peer)
{
	memset(wqe, 0, sizeof(*wqe));
	efa_xpu_init_meta(&wqe->meta, op_type, peer);
}

/*
 * Build the descriptor of a device data transfer call from its arguments, one
 * local buffer each. Will be used by the endpoint device calls: write and
 * writedata, read, send and senddata.
 */
FI_XPU_FUNC void
efa_xpu_wqe_write(struct efa_io_tx_wqe_128 *wqe, struct efa_xpu_peer *peer,
		  const void *buf, size_t len, uint32_t lkey, uint64_t addr,
		  uint64_t key, uint64_t data, uint64_t flags)
{
	efa_xpu_init_wqe(wqe, EFA_IO_RDMA_WRITE, peer);
	if (flags & FI_REMOTE_CQ_DATA) {
		efa_xpu_set_imm(&wqe->meta, data);
	}
	/* As on the host: hint the device to favor message rate. */
	if (flags & FI_EFA_WR_HIGH_PPS)
		wqe->meta.ctrl3 |= (uint8_t)
			(EFA_IO_PROCESSING_HINT_BURST_PPS_SENSITIVE &
			 EFA_IO_TX_META_DESC_PROCESSING_HINTS_MASK);
	efa_xpu_set_remote(&wqe->data.rdma_req.remote_mem,
			   (uint32_t)key, addr, (uint32_t)len);
	efa_xpu_set_tx_buf(&wqe->data.rdma_req.local_mem[0], lkey,
			(uint64_t)(uintptr_t)buf, (uint32_t)len);
	wqe->meta.length = 1;
}

FI_XPU_FUNC void
efa_xpu_wqe_read(struct efa_io_tx_wqe_128 *wqe, struct efa_xpu_peer *peer,
		 void *buf, size_t len, uint32_t lkey, uint64_t addr,
		 uint64_t key)
{
	efa_xpu_init_wqe(wqe, EFA_IO_RDMA_READ, peer);
	efa_xpu_set_remote(&wqe->data.rdma_req.remote_mem,
			   (uint32_t)key, addr, (uint32_t)len);
	efa_xpu_set_tx_buf(&wqe->data.rdma_req.local_mem[0], lkey,
			(uint64_t)(uintptr_t)buf, (uint32_t)len);
	wqe->meta.length = 1;
}

FI_XPU_FUNC void
efa_xpu_wqe_send(struct efa_io_tx_wqe_128 *wqe, struct efa_xpu_peer *peer,
		 const void *buf, size_t len, uint32_t lkey, uint64_t data,
		 uint64_t flags)
{
	efa_xpu_init_wqe(wqe, EFA_IO_SEND, peer);
	if (flags & FI_REMOTE_CQ_DATA) {
		efa_xpu_set_imm(&wqe->meta, data);
	}
	efa_xpu_set_tx_buf(&wqe->data.sgl[0], lkey,
			(uint64_t)(uintptr_t)buf, (uint32_t)len);
	wqe->meta.length = 1;
}

/*
 * Device-side data transfer operations. EFA does not use the sharing mode
 * yet: every call is safe for FI_XPU_SHARE_SAFE.
 */
FI_XPU_FUNC int
efa_xpu_write(void *ep, const void *buf, size_t len, void *desc,
		 uint64_t data, void *dest_addr, uint64_t addr,
		 uint64_t key, void *context, uint64_t flags, int scope,
		 int sharing_mode)
{
	struct efa_xpu_ep *e = efa_xpu_ep_resolve(ep);
	struct efa_xpu_desc *d = (struct efa_xpu_desc *)desc;
	struct efa_xpu_peer *p = (struct efa_xpu_peer *)dest_addr;
	struct efa_xpu_group g;
	struct efa_io_tx_wqe_128 wqe;
	int ret;

	if (!efa_xpu_ep_compat(e))
		return -FI_EOPNOTSUPP;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	/*
	 * A group-scope call is one operation, so only the leader posts it; at
	 * work item scope every thread is its own leader.
	 */
	if (g.leader) {
		efa_xpu_wqe_write(&wqe, p, buf, len, d->lkey, addr, key, data,
				  flags);
		ret = efa_xpu_post_wqe(e, &wqe, context, flags);
	}

	return efa_xpu_group_leave(&g, ret);
}

FI_XPU_FUNC int
efa_xpu_read(void *ep, void *buf, size_t len, void *desc,
		void *src_addr, uint64_t addr, uint64_t key,
		void *context, uint64_t flags, int scope, int sharing_mode)
{
	struct efa_xpu_ep *e = efa_xpu_ep_resolve(ep);
	struct efa_xpu_desc *d = (struct efa_xpu_desc *)desc;
	struct efa_xpu_peer *p = (struct efa_xpu_peer *)src_addr;
	struct efa_xpu_group g;
	struct efa_io_tx_wqe_128 wqe;
	int ret;

	if (!efa_xpu_ep_compat(e))
		return -FI_EOPNOTSUPP;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	/* The group's one operation, as for efa_xpu_write(). */
	if (g.leader) {
		efa_xpu_wqe_read(&wqe, p, buf, len, d->lkey, addr, key);
		ret = efa_xpu_post_wqe(e, &wqe, context, flags);
	}

	return efa_xpu_group_leave(&g, ret);
}

FI_XPU_FUNC int
efa_xpu_send(void *ep, const void *buf, size_t len, void *desc,
		uint64_t data, void *dest_addr, void *context,
		uint64_t flags, int scope, int sharing_mode)
{
	struct efa_xpu_ep *e = efa_xpu_ep_resolve(ep);
	struct efa_xpu_desc *d = (struct efa_xpu_desc *)desc;
	struct efa_xpu_peer *p = (struct efa_xpu_peer *)dest_addr;
	struct efa_xpu_group g;
	struct efa_io_tx_wqe_128 wqe;
	int ret;

	if (!efa_xpu_ep_compat(e))
		return -FI_EOPNOTSUPP;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	/* The group's one operation, as for efa_xpu_write(). */
	if (g.leader) {
		efa_xpu_wqe_send(&wqe, p, buf, len, d->lkey, data, flags);
		ret = efa_xpu_post_wqe(e, &wqe, context, flags);
	}

	return efa_xpu_group_leave(&g, ret);
}

FI_XPU_FUNC int
efa_xpu_recv(void *ep, void *buf, size_t len, void *desc,
		void *src_addr, void *context, uint64_t flags, int scope,
		int sharing_mode)
{
	struct efa_xpu_ep *e = efa_xpu_ep_resolve(ep);
	struct efa_xpu_desc *d = (struct efa_xpu_desc *)desc;
	struct efa_xpu_group g;
	int ret;

	(void)src_addr;

	if (!efa_xpu_ep_compat(e))
		return -FI_EOPNOTSUPP;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	/* The group's one receive, as on the send queue. */
	if (g.leader)
		ret = efa_xpu_post_rqe(e, buf, len, d->lkey, context, flags);

	return efa_xpu_group_leave(&g, ret);
}
#include "fi_xpu_device_efa_wr.h"

/*
 * Counter operations
 *
 * Counters are only read here, never advanced. A read is one load of a word
 * the NIC writes and every thread sees the same value, so no counter call is
 * collective: the scope is ignored and there is no barrier, which lets a
 * thread call them from divergent code. efa_xpu_cntr_read and
 * efa_xpu_cntr_readerr return the value itself and cannot report an
 * incompatible handle; a kernel reaches them only after its endpoint or CQ
 * passed efa_xpu_ep_compat / efa_xpu_cq_compat.
 */
FI_XPU_FUNC uint64_t
efa_xpu_cntr_read(void *cntr, int scope, int sharing_mode)
{
	struct efa_xpu_cntr *c = efa_xpu_cntr_resolve(cntr);

	(void)scope;
	return *c->value;
}

FI_XPU_FUNC uint64_t
efa_xpu_cntr_readerr(void *cntr, int scope, int sharing_mode)
{
	struct efa_xpu_cntr *c = efa_xpu_cntr_resolve(cntr);

	(void)scope;
	if (!c->err_value)
		return 0;
	return *c->err_value;
}

FI_XPU_FUNC int
efa_xpu_cntr_wait(void *cntr, uint64_t threshold,
		     int timeout, int scope, int sharing_mode)
{
	struct efa_xpu_cntr *c = efa_xpu_cntr_resolve(cntr);
	uint64_t err;

	(void)timeout;
	(void)scope;

	/* Never spin on a handle whose layout this kernel cannot interpret. */
	if (!FI_VERSION_GE(c->version, EFA_XPU_VERSION_MIN))
		return -FI_EOPNOTSUPP;

	/*
	 * As fi_cntr_wait(): done at the threshold, -FI_EAVAIL once an error
	 * is counted. No group needed: each thread spins for itself, and a
	 * kernel wanting its group in step meets at its next group call.
	 */
	err = c->err_value ? *c->err_value : 0;
	while (*c->value < threshold) {
		if (c->err_value && *c->err_value != err)
			return -FI_EAVAIL;
	}
	return 0;
}

/*
 * CQ operations
 */

/*
 * EFA's success status. The status codes live in the provider's private
 * efa_errno.h; this is the base of that enumeration, fixed by the NIC
 * interface.
 */
#define EFA_XPU_COMP_STATUS_OK	0

/**
 * Read a field out of a completion's flags byte. The shift is derived from
 * @mask so efa_io_defs.h owns the offsets; callers pass constant masks, so
 * the loop folds away.
 */
FI_XPU_FUNC uint32_t
efa_xpu_field_get(uint32_t mask, uint32_t reg)
{
	uint32_t shift = 0;

	while (mask && !(mask & 1u)) {
		mask >>= 1;
		shift++;
	}

	return (reg >> shift) & mask;
}

/**
 * The libfabric completion flags for a NIC completion. A send queue
 * completion describes the local operation; a receive queue one describes
 * what arrived, including a remote RDMA write.
 */
FI_XPU_FUNC uint64_t
efa_xpu_cqe_flags(uint8_t cqe_flags)
{
	uint32_t q_type = efa_xpu_field_get(EFA_IO_CDESC_COMMON_Q_TYPE_MASK,
					    cqe_flags);
	uint32_t op_type = efa_xpu_field_get(EFA_IO_CDESC_COMMON_OP_TYPE_MASK,
					     cqe_flags);
	uint64_t flags = 0;

	if (q_type == EFA_IO_SEND_QUEUE) {
		switch (op_type) {
		case EFA_IO_RDMA_WRITE:
			flags = FI_RMA | FI_WRITE;
			break;
		case EFA_IO_RDMA_READ:
			flags = FI_RMA | FI_READ;
			break;
		default:
			flags = FI_MSG | FI_SEND;
			break;
		}
	} else {
		switch (op_type) {
		case EFA_IO_RDMA_WRITE:
			flags = FI_RMA | FI_REMOTE_WRITE;
			break;
		default:
			flags = FI_MSG | FI_RECV;
			break;
		}
		if (cqe_flags & EFA_IO_CDESC_COMMON_HAS_IMM_MASK)
			flags |= FI_REMOTE_CQ_DATA;
	}

	return flags;
}

/**
 * The CQ map row for @qpn, or NULL if none: a QP not bound to the CQ, or bound
 * after the CQ was exported. See struct efa_xpu_cq_qp.
 */
FI_XPU_FUNC const struct efa_xpu_cq_qp *
efa_xpu_cq_find_qp(struct efa_xpu_cq *c, uint32_t qpn)
{
	const struct efa_xpu_cq_qp *row;

	if (!c->qp_map)
		return NULL;

	row = &c->qp_map[qpn & c->qp_map_mask];
	/* The host stored the rest of the row before its state. */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
	{
		uint32_t state;

		asm volatile("ld.acquire.sys.u32 %0, [%1];"
			     : "=r"(state) : "l"(&row->state) : "memory");
		if (state != EFA_XPU_CQ_QP_LIVE)
			return NULL;
	}
#else
	if (EFA_XPU_LOAD(&row->state) != EFA_XPU_CQ_QP_LIVE)
		return NULL;
	EFA_XPU_FENCE_SYSTEM();
#endif
	if (row->qpn != qpn)
		return NULL;
	return row;
}

/** The number of bytes a receive queue completion transferred. */
FI_XPU_FUNC uint64_t
efa_xpu_cqe_len(struct efa_xpu_cq *c, const struct efa_io_rx_cdesc *rx)
{
	uint32_t op_type = efa_xpu_field_get(EFA_IO_CDESC_COMMON_OP_TYPE_MASK,
					     rx->common.flags);
	uint64_t len = rx->length;

	/*
	 * An RDMA write length can exceed 16 bits; the high 16 bits are in the
	 * extended completion, present only if the ring's entries hold it.
	 */
	if (op_type == EFA_IO_RDMA_WRITE &&
	    c->entry_size >= sizeof(struct efa_io_rx_cdesc_ex)) {
		const struct efa_io_rx_cdesc_ex *ex =
			(const struct efa_io_rx_cdesc_ex *) rx;

		len |= (uint64_t) ex->u.rdma_write.length_hi << 16;
	}

	return len;
}

/**
 * Fill one entry of the caller's buffer from a NIC completion, in the
 * CQ's format, so fi_xpu_cq_read() returns what fi_cq_read() would.
 */
/** The operation context of a completion; see efa_xpu_cq_fill(). */
FI_XPU_FUNC void *
efa_xpu_cq_ctx(const struct efa_xpu_cq_qp *qp,
	       const struct efa_io_cdesc_common *cqe)
{
	uint32_t q_type = efa_xpu_field_get(EFA_IO_CDESC_COMMON_Q_TYPE_MASK,
					    cqe->flags);

	/*
	 * The context is the request ID itself, or the context table entry at
	 * the slot the request ID names.
	 */
	if (q_type == EFA_IO_SEND_QUEUE) {
		const struct efa_io_tx_cdesc *tx =
			(const struct efa_io_tx_cdesc *) cqe;

		if (qp && qp->sq_ctx)
			return (void *) (uintptr_t)
				qp->sq_ctx[cqe->req_id & qp->sq_mask];
		return (void *) (uintptr_t)
			((uint64_t) tx->common.req_id |
			 ((uint64_t) tx->req_id_ex.w[0] << 16) |
			 ((uint64_t) tx->req_id_ex.w[1] << 32) |
			 ((uint64_t) tx->req_id_ex.w[2] << 48));
	}

	/* An unsolicited completion has no descriptor behind it at all. */
	if (cqe->flags & EFA_IO_CDESC_COMMON_UNSOLICITED_MASK)
		return NULL;
	if (qp && qp->rq_ctx)
		return (void *) (uintptr_t)
			qp->rq_ctx[cqe->req_id & qp->rq_mask];
	return (void *) (uintptr_t) cqe->req_id;
}

/**
 * efa_xpu_cq_fill() with the context already looked up. The three formats
 * are prefixes of one another, so each field the format has is stored
 * directly: a copy of a format-dependent length would be a byte loop on a
 * device.
 */
FI_XPU_FUNC void
efa_xpu_cq_fill_ctx(struct efa_xpu_cq *c, const struct efa_io_cdesc_common *cqe,
		    void *ctx, void *entry)
{
	struct fi_cq_data_entry *e = (struct fi_cq_data_entry *) entry;
	uint64_t flags, len = 0, data = 0;

	e->op_context = ctx;
	if (c->format == FI_CQ_FORMAT_CONTEXT)
		return;

	flags = efa_xpu_cqe_flags(cqe->flags);
	if (efa_xpu_field_get(EFA_IO_CDESC_COMMON_Q_TYPE_MASK, cqe->flags) !=
	    EFA_IO_SEND_QUEUE) {
		const struct efa_io_rx_cdesc *rx =
			(const struct efa_io_rx_cdesc *) cqe;

		len = efa_xpu_cqe_len(c, rx);
		if (flags & FI_REMOTE_CQ_DATA)
			/* The host's htobe32(): undo efa_xpu_set_imm()'s swap. */
			data = efa_xpu_bswap32(rx->imm);
	}
	e->flags = flags;
	e->len = len;
	if (c->format == FI_CQ_FORMAT_MSG)
		return;
	e->buf = NULL;
	e->data = data;
}

/**
 * Fill one entry of the caller's buffer from a NIC completion, in the
 * CQ's format, so fi_xpu_cq_read() returns what fi_cq_read() would.
 */
FI_XPU_FUNC void
efa_xpu_cq_fill(struct efa_xpu_cq *c, const struct efa_xpu_cq_qp *qp,
		const struct efa_io_cdesc_common *cqe, void *entry)
{
	efa_xpu_cq_fill_ctx(c, cqe, efa_xpu_cq_ctx(qp, cqe), entry);
}

/**
 * Find what a consumed completion releases: its queue's done cursor, which
 * bounds posts (see efa_xpu_wq_room()), and, with a context table, the slot
 * it frees (see efa_xpu_wq_slot_free()). An unsolicited completion took no
 * receive and frees nothing.
 *
 * Release only after the completion's context has been read out, so a poster
 * let go by the counts cannot overwrite it first.
 */
FI_XPU_FUNC void
efa_xpu_cq_release_targets(const struct efa_xpu_cq_qp *qp,
			   const struct efa_io_cdesc_common *cqe,
			   uint32_t **cursor, uint32_t **slot)
{
	uint32_t q_type = efa_xpu_field_get(EFA_IO_CDESC_COMMON_Q_TYPE_MASK,
					    cqe->flags);

	*cursor = NULL;
	*slot = NULL;
	if (!qp)
		return;

	if (q_type == EFA_IO_SEND_QUEUE) {
		*cursor = qp->sq_done;
		if (qp->sq_slot_done)
			*slot = &qp->sq_slot_done[cqe->req_id & qp->sq_mask];
	} else if (!(cqe->flags & EFA_IO_CDESC_COMMON_UNSOLICITED_MASK)) {
		*cursor = qp->rq_done;
		if (qp->rq_slot_done)
			*slot = &qp->rq_slot_done[cqe->req_id & qp->rq_mask];
	}
}

FI_XPU_FUNC void
efa_xpu_cq_release(const struct efa_xpu_cq_qp *qp,
		   const struct efa_io_cdesc_common *cqe)
{
	uint32_t *cursor, *slot;

	efa_xpu_cq_release_targets(qp, cqe, &cursor, &slot);
	if (!cursor && !slot)
		return;

	EFA_XPU_FENCE_DEVICE();
	if (slot)
		EFA_XPU_ATOMIC_ADD(slot, 1u);
	if (cursor)
		EFA_XPU_ATOMIC_ADD(cursor, 1u);
}

/**
 * Like efa_xpu_cq_release(), but converged lanes releasing into one queue add
 * to its done cursor once between them. Every converged lane must call this.
 *
 * Per-slot counts stay per lane, each after its own fence, since that count
 * lets a poster overwrite the slot's context. The done cursor only bounds how
 * far posts run ahead, so one lane may add it for the others.
 */
FI_XPU_FUNC void
efa_xpu_cq_release_combined(const struct efa_xpu_cq_qp *qp,
			    const struct efa_io_cdesc_common *cqe)
{
	uint32_t *cursor, *slot;

	efa_xpu_cq_release_targets(qp, cqe, &cursor, &slot);
	EFA_XPU_FENCE_DEVICE();
	if (slot)
		EFA_XPU_ATOMIC_ADD(slot, 1u);
#ifdef EFA_XPU_DEVICE_COMPILE
	{
		unsigned long long same = efa_xpu_subgroup_match(
			(unsigned long long) EFA_XPU_SUBGROUP_MASK(),
			(uint64_t) (uintptr_t) cursor);

		if (cursor && EFA_XPU_SUBGROUP_LANE() ==
			      (unsigned int) EFA_XPU_SUBGROUP_LEADER_LANE(same))
			EFA_XPU_ATOMIC_ADD(cursor,
					   (uint32_t) EFA_XPU_SUBGROUP_POPC(same));
	}
#else
	if (cursor)
		EFA_XPU_ATOMIC_ADD(cursor, 1u);
#endif
}

/** The completion at position @pos of the ring. */
FI_XPU_FUNC const struct efa_io_cdesc_common *
efa_xpu_cq_at(const struct efa_xpu_cq *c, uint32_t pos)
{
	return (const struct efa_io_cdesc_common *)
		(c->buf + (pos & c->queue_mask) * c->entry_size);
}

/**
 * Whether the NIC has written the completion at @pos on the ring pass @pos
 * names; the expected phase bit follows from @pos.
 */
FI_XPU_FUNC int
efa_xpu_cq_written(const struct efa_xpu_cq *c, uint32_t pos)
{
	const volatile uint8_t *flags = (const volatile uint8_t *)
		efa_xpu_cq_at(c, pos) +
		offsetof(struct efa_io_cdesc_common, flags);
	int expected = (c->init_phase ^ (int)(pos >> c->queue_size_shift)) & 1;

	return (*flags & EFA_IO_CDESC_COMMON_PHASE_MASK) == expected;
}

/**
 * efa_xpu_cq_written(), followed when true by a fence so nothing else in the
 * completion is read before the phase bit, or a wrapped ring returns the
 * previous pass's contents. It is a system fence because it orders against
 * the NIC's DMA.
 */
FI_XPU_FUNC int
efa_xpu_cq_ready(const struct efa_xpu_cq *c, uint32_t pos)
{
	if (!efa_xpu_cq_written(c, pos))
		return 0;

	EFA_XPU_FENCE_SYSTEM();
	return 1;
}

/**
 * Copy the completion at @pos out of the ring with volatile loads: the NIC
 * writes the ring by DMA, so an ordinary load may return a line cached on an
 * earlier pass. The copy also keeps the ring read only once.
 */
FI_XPU_FUNC void
efa_xpu_cq_fetch(const struct efa_xpu_cq *c, uint32_t pos,
		 struct efa_io_rx_cdesc_ex *out)
{
	const volatile uint32_t *src = (const volatile uint32_t *)
		efa_xpu_cq_at(c, pos);
	uint32_t size = c->entry_size < (uint32_t) sizeof(*out) ?
			c->entry_size : (uint32_t) sizeof(*out);
	uint32_t words = size / (uint32_t) sizeof(uint32_t);

#if defined(__CUDA_ARCH__)
	/* An aligned 32-byte entry: both loads in flight before either is used. */
	if (size == 32 && !((uintptr_t) src & 15)) {
		uint32_t w[8];

		asm volatile("ld.volatile.v4.u32 {%0, %1, %2, %3}, [%8];\n\t"
			     "ld.volatile.v4.u32 {%4, %5, %6, %7}, [%9];"
			     : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]),
			       "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7])
			     : "l"(src), "l"(src + 4));
		memcpy(out, w, sizeof(w));
		return;
	}
#endif
	for (uint32_t i = 0; i < words; i++) {
		uint32_t w = src[i];

		memcpy((uint8_t *) out + i * sizeof(w), &w, sizeof(w));
	}
}

/**
 * The status of the completion at @pos, which the caller has seen ready. A
 * volatile load, as the NIC writes the ring by DMA.
 */
FI_XPU_FUNC uint32_t
efa_xpu_cq_status(const struct efa_xpu_cq *c, uint32_t pos)
{
	const volatile uint8_t *st = (const volatile uint8_t *)
		efa_xpu_cq_at(c, pos) +
		offsetof(struct efa_io_cdesc_common, status);

	return *st;
}

/**
 * Whether to drop the completion at @pos, as the host does (see
 * efa_data_path_direct_start_poll()): its QP has no row in the map, or it is
 * from an earlier life of its queue.
 *
 * A destroyed QP's number can be reused while its completions are still in
 * the ring. The row's qpn compare (efa_xpu_cq_find_qp()) catches that where
 * the QP number encodes a generation, as on every device with 64-bit request
 * IDs. A queue with a context table also carries the generation in its
 * request ID bits above the slot, checked here as in
 * efa_data_path_direct_is_valid_wrid_qp_gen(); a send queue with 64-bit
 * request IDs has no room for it.
 */
FI_XPU_FUNC int
efa_xpu_cq_gen_ok(const struct efa_xpu_cq_qp *qp, uint16_t req_id,
		  uint8_t flags)
{
	uint16_t mask, gen;

	if (efa_xpu_field_get(EFA_IO_CDESC_COMMON_Q_TYPE_MASK, flags) ==
	    EFA_IO_SEND_QUEUE) {
		if (!qp->sq_ctx)
			return 1;
		mask = (uint16_t) qp->sq_mask;
		gen = qp->sq_gen;
	} else {
		if ((flags & EFA_IO_CDESC_COMMON_UNSOLICITED_MASK) ||
		    !qp->rq_ctx)
			return 1;
		mask = (uint16_t) qp->rq_mask;
		gen = qp->rq_gen;
	}
	return (uint16_t) (req_id & (uint16_t) ~mask) == gen;
}

FI_XPU_FUNC int
efa_xpu_cq_stale(const struct efa_xpu_cq *c, uint32_t pos)
{
	const volatile struct efa_io_cdesc_common *cqe =
		(const volatile struct efa_io_cdesc_common *)
			efa_xpu_cq_at(c, pos);
	uint16_t req_id = cqe->req_id;
	uint8_t flags = cqe->flags;
	const struct efa_xpu_cq_qp *qp;

	qp = efa_xpu_cq_find_qp((struct efa_xpu_cq *) c, cqe->qp_num);
	return !qp || !efa_xpu_cq_gen_ok(qp, req_id, flags);
}

/**
 * The row of a claimed completion, looked up once for its fill and release.
 * The claim found the row live, but the host may have cleared it since: the
 * memory it names stays allocated until the CQ closes, so the row is still
 * used while its QP number and generation match the completion's. No fence:
 * the claim's look-ahead, in this thread, already ordered the row's loads.
 */
FI_XPU_FUNC const struct efa_xpu_cq_qp *
efa_xpu_cq_claimed_qp(struct efa_xpu_cq *c,
		      const struct efa_io_cdesc_common *cqe)
{
	const struct efa_xpu_cq_qp *row;

	if (!c->qp_map)
		return NULL;
	row = &c->qp_map[cqe->qp_num & c->qp_map_mask];
	if (row->qpn != cqe->qp_num ||
	    !efa_xpu_cq_gen_ok(row, cqe->req_id, cqe->flags))
		return NULL;
	return row;
}


/**
 * Read up to @count successful completions into @buf: claim a run, then
 * fetch, translate and release each one.
 *
 * Returns the number read, -FI_EAVAIL if the completion at the cursor failed,
 * or -FI_EAGAIN if there is none.
 */
/* Completions one thread claims and reads out at once. */
#define EFA_XPU_CQ_RUN 16
/* Completions whose ring loads are in flight together. */
#define EFA_XPU_CQ_LANES 4

/**
 * Copy up to EFA_XPU_CQ_LANES completions from @pos into @out, all loads
 * issued before any is used: each is a round trip to memory the NIC writes.
 */
FI_XPU_FUNC void
efa_xpu_cq_fetch_lanes(const struct efa_xpu_cq *c, uint32_t pos,
		       struct efa_io_rx_cdesc_ex *out, uint32_t m)
{
#if defined(__CUDA_ARCH__)
	if (c->entry_size == 32 && !((uintptr_t) c->buf & 15)) {
		uint32_t w[EFA_XPU_CQ_LANES][8];

		EFA_XPU_UNROLL
		for (uint32_t k = 0; k < EFA_XPU_CQ_LANES; k++) {
			const volatile uint32_t *src =
				(const volatile uint32_t *)
					efa_xpu_cq_at(c, pos + k);

			if (k < m)
				asm volatile(
				"ld.volatile.v4.u32 {%0, %1, %2, %3}, [%8];\n\t"
				"ld.volatile.v4.u32 {%4, %5, %6, %7}, [%9];"
				: "=r"(w[k][0]), "=r"(w[k][1]), "=r"(w[k][2]),
				  "=r"(w[k][3]), "=r"(w[k][4]), "=r"(w[k][5]),
				  "=r"(w[k][6]), "=r"(w[k][7])
				: "l"(src), "l"(src + 4));
		}
		EFA_XPU_UNROLL
		for (uint32_t k = 0; k < EFA_XPU_CQ_LANES; k++)
			if (k < m)
				memcpy(&out[k], w[k], sizeof(w[k]));
		return;
	}
#endif
	for (uint32_t k = 0; k < m && k < EFA_XPU_CQ_LANES; k++)
		efa_xpu_cq_fetch(c, pos + k, &out[k]);
}

/**
 * Claim the run of successful completions from the consumer cursor, at most
 * @want (up to EFA_XPU_CQ_RUN), as efa-dp-direct's batch read does: look ahead
 * without consuming, then move the cursor past the run with one compare and
 * swap. A failed completion ends the run and stays at the head until
 * fi_xpu_cq_readerr() claims it, so no overlapping read drops or skips it.
 *
 * The look-ahead reads the run out into @run as it goes: the phase bits of the
 * whole window at once, one fence, then the entries a few at a time, and the
 * run is checked from the copies, so the ring is read once. A reader that
 * loses the compare and swap drops its copies and looks again. The NIC does
 * not rewrite a slot until the ring wraps, which a CQ sized for its queues
 * never does.
 *
 * Returns the run length with its first position in @base, or 0 with
 * @head_failed set if the read stopped at a failure. Both come from the one
 * look-ahead, never from a second look the NIC could change.
 */
FI_XPU_FUNC uint32_t
efa_xpu_cq_claim_run(struct efa_xpu_cq *c, uint32_t want,
		     struct efa_io_rx_cdesc_ex *run, uint32_t *base,
		     int *head_failed)
{
	for (;;) {
		uint32_t cc = EFA_XPU_LOAD(&c->cc), seen = want, n, k;
		uint32_t last_qpn = ~0u;
		const struct efa_xpu_cq_qp *row = NULL;
		int failed = 0, stale = 0;
		uint8_t ph[EFA_XPU_CQ_RUN];

		EFA_XPU_UNROLL
		for (k = 0; k < EFA_XPU_CQ_RUN; k++)
			if (k < want)
				ph[k] = *((const volatile uint8_t *)
					  efa_xpu_cq_at(c, cc + k) +
					  offsetof(struct efa_io_cdesc_common,
						   flags));
		EFA_XPU_UNROLL
		for (k = 0; k < EFA_XPU_CQ_RUN; k++) {
			int expected = (c->init_phase ^
					(int) ((cc + k) >> c->queue_size_shift)) & 1;

			if (k < seen && (ph[k] & EFA_IO_CDESC_COMMON_PHASE_MASK) !=
					expected)
				seen = k;
		}
		if (!seen) {
			*head_failed = 0;
			return 0;
		}
		/* Order the reads of the run after the phase bits. */
		EFA_XPU_FENCE_SYSTEM();
		for (k = 0; k < seen; k += EFA_XPU_CQ_LANES)
			efa_xpu_cq_fetch_lanes(c, cc + k, run + k, seen - k);

		for (n = 0; n < seen; n++) {
			const struct efa_io_cdesc_common *h = &run[n].base.common;

			/* A run is mostly one QP's: find its row once. */
			if (h->qp_num != last_qpn) {
				row = efa_xpu_cq_find_qp(c, h->qp_num);
				last_qpn = h->qp_num;
			}
			if (!row || !efa_xpu_cq_gen_ok(row, h->req_id, h->flags)) {
				stale = 1;
				break;
			}
			if (h->status != EFA_XPU_COMP_STATUS_OK) {
				failed = 1;
				break;
			}
		}

		/*
		 * A completion to drop ends the run, and at the head it is
		 * consumed.
		 */
		if (!n && stale) {
			EFA_XPU_ATOMIC_CAS(&c->cc, cc, cc + 1);
			continue;
		}
		if (!n) {
			*head_failed = failed;
			return 0;
		}
		if (EFA_XPU_ATOMIC_CAS(&c->cc, cc, cc + n) == cc) {
			*base = cc;
			*head_failed = 0;
			return n;
		}
	}
}

/**
 * Translate and release a claimed run: the context loads of the whole run in
 * flight together, then the entries, then one fence before every release, so
 * a poster let go by a count never overwrites a context not yet read. A run
 * of one queue adds to its done cursor once.
 */
FI_XPU_FUNC void
efa_xpu_cq_take_run(struct efa_xpu_cq *c,
		    const struct efa_io_rx_cdesc_ex *run, uint32_t n, void *buf)
{
	const struct efa_xpu_cq_qp *qp[EFA_XPU_CQ_RUN];
	void *ctx[EFA_XPU_CQ_RUN];
	uint32_t last_qpn = ~0u, k;
	const struct efa_xpu_cq_qp *row = NULL;

	/*
	 * The claim found each row live, but the host may have cleared it
	 * since; see efa_xpu_cq_claimed_qp().
	 */
	for (k = 0; k < n; k++) {
		const struct efa_io_cdesc_common *cqe = &run[k].base.common;

		qp[k] = NULL;
		if (!c->qp_map)
			continue;
		if (cqe->qp_num != last_qpn) {
			row = &c->qp_map[cqe->qp_num & c->qp_map_mask];
			last_qpn = row->qpn == cqe->qp_num ? cqe->qp_num : ~0u;
		}
		if (last_qpn == cqe->qp_num &&
		    efa_xpu_cq_gen_ok(row, cqe->req_id, cqe->flags))
			qp[k] = row;
	}
	EFA_XPU_UNROLL
	for (k = 0; k < EFA_XPU_CQ_RUN; k++)
		if (k < n)
			ctx[k] = efa_xpu_cq_ctx(qp[k], &run[k].base.common);
	for (k = 0; k < n; k++)
		efa_xpu_cq_fill_ctx(c, &run[k].base.common, ctx[k],
				    (uint8_t *) buf +
				    (size_t) k * c->user_entry_size);

	EFA_XPU_FENCE_DEVICE();
	for (k = 0; k < n; k++) {
		uint32_t *cursor, *slot, add = 1;

		efa_xpu_cq_release_targets(qp[k], &run[k].base.common,
					   &cursor, &slot);
		if (slot)
			EFA_XPU_ATOMIC_ADD(slot, 1u);
		if (!cursor)
			continue;
		while (k + 1 < n) {
			uint32_t *nc, *ns;

			efa_xpu_cq_release_targets(qp[k + 1],
						   &run[k + 1].base.common,
						   &nc, &ns);
			if (nc != cursor)
				break;
			k++;
			if (ns)
				EFA_XPU_ATOMIC_ADD(ns, 1u);
			add++;
		}
		EFA_XPU_ATOMIC_ADD(cursor, add);
	}
}

/**
 * Read up to @count successful completions into @buf, a run at a time.
 *
 * Returns the number read, -FI_EAVAIL if the completion at the cursor failed,
 * or -FI_EAGAIN if there is none.
 */
FI_XPU_FUNC int
efa_xpu_cq_poll(struct efa_xpu_cq *c, void *buf, uint32_t count)
{
	struct efa_io_rx_cdesc_ex run[EFA_XPU_CQ_RUN];
	uint32_t got = 0;

	while (got < count) {
		uint32_t want = count - got < EFA_XPU_CQ_RUN ?
				count - got : EFA_XPU_CQ_RUN;
		uint32_t base = 0, n;
		int head_failed = 0;

		n = efa_xpu_cq_claim_run(c, want, run, &base, &head_failed);
		if (!n) {
			if (got)
				break;
			return head_failed ? -FI_EAVAIL : -FI_EAGAIN;
		}
		efa_xpu_cq_take_run(c, run, n, (uint8_t *) buf +
				    (size_t) got * c->user_entry_size);
		got += n;
		if (n < want)
			break;
	}
	return (int) got;
}

/**
 * efa_xpu_cq_poll() divided across the group @g. The look-ahead checks a
 * window of the group's size at a time, one entry per thread, and stops at
 * the first entry that is not a successful completion; that same look decides
 * whether the read stopped at a failure. Only the leader moves the cursor;
 * then each thread reads out entries rank, rank + size, ... into the shared
 * @buf.
 *
 * Every decision is the group's (broadcast by the leader or agreed by
 * efa_xpu_group_first()), so the group stays together. Returns what
 * efa_xpu_cq_poll() does, the same in every thread.
 */
FI_XPU_FUNC int
efa_xpu_cq_poll_group(struct efa_xpu_cq *c, struct efa_xpu_group *g,
		      void *buf, uint32_t count)
{
	uint32_t size = (uint32_t) g->size, rank = (uint32_t) g->rank;

	for (;;) {
		uint32_t cc = 0, n = 0, i;
		int failed = 0, stale = 0, won = 0;

		if (g->leader)
			cc = EFA_XPU_LOAD(&c->cc);
		cc = efa_xpu_group_bcast_u32(g, cc);

		while (n < count) {
			uint32_t want = count - n < size ? count - n : size;
			int bad = 0, bad_failed = 0, bad_stale = 0;
			uint32_t first;

			if (rank < want) {
				uint32_t pos = cc + n + rank;

				if (!efa_xpu_cq_ready(c, pos))
					bad = 1;
				else if (efa_xpu_cq_stale(c, pos))
					bad = bad_stale = 1;
				else if (efa_xpu_cq_status(c, pos) !=
					 EFA_XPU_COMP_STATUS_OK)
					bad = bad_failed = 1;
			}

			first = efa_xpu_group_first(g, bad);
			if (first < want) {
				failed = efa_xpu_group_first(g, bad_failed) ==
					 first;
				stale = efa_xpu_group_first(g, bad_stale) ==
					first;
				n += first;
				break;
			}
			n += want;
		}

		/*
		 * A completion to drop ends the run, and at the head it is
		 * consumed.
		 */
		if (!n && stale) {
			if (g->leader)
				EFA_XPU_ATOMIC_CAS(&c->cc, cc, cc + 1);
			efa_xpu_group_sync(g);
			continue;
		}
		if (!n)
			return failed ? -FI_EAVAIL : -FI_EAGAIN;

		if (g->leader)
			won = EFA_XPU_ATOMIC_CAS(&c->cc, cc, cc + n) == cc;
		if (!efa_xpu_group_bcast_u32(g, (uint32_t) won))
			continue;	/* another reader moved the cursor */

		for (i = rank; i < n; i += size) {
			struct efa_io_rx_cdesc_ex copy;
			const struct efa_io_cdesc_common *cqe =
				(const struct efa_io_cdesc_common *) &copy;

			const struct efa_xpu_cq_qp *qp;

			efa_xpu_cq_fetch(c, cc + i, &copy);
			qp = efa_xpu_cq_claimed_qp(c, cqe);
			efa_xpu_cq_fill(c, qp, cqe, (uint8_t *) buf +
					(size_t) i * c->user_entry_size);
			efa_xpu_cq_release_combined(qp, cqe);
		}

		/* The buffer is complete for every thread once the group has
		 * met: each thread wrote only its own entries. */
		efa_xpu_group_sync(g);
		return (int) n;
	}
}

/**
 * The efa_strerror() message for an EFA completion status, built from the
 * same EFA_IO_COMP_STATUSES list (rdma/fi_efa_errno.h). The strings are
 * device-readable constants, so fi_xpu_cq_readerr() can hand one out as
 * provider-owned err_data.
 */
#define EFA_XPU_COMP_STATUS_CASE(code, suffix, ...) \
	case code: return #__VA_ARGS__;

FI_XPU_FUNC const char *
efa_xpu_comp_strerror(uint32_t status)
{
	switch (status) {
	EFA_IO_COMP_STATUSES(EFA_XPU_COMP_STATUS_CASE)
	default:
		return "Unknown error";
	}
}

#undef EFA_XPU_COMP_STATUS_CASE

/**
 * Set @msg as @e's error data per fi_cq_readerr(3): with a caller buffer
 * (@err_data_size non-zero), copy up to that many bytes, NUL included if it
 * fits, and set err_data_size to the bytes copied; otherwise point err_data
 * at the provider's constant string, valid while the kernel runs.
 */
FI_XPU_FUNC void
efa_xpu_cq_err_data(struct fi_cq_err_entry *e, void *err_data,
		    size_t err_data_size, const char *msg)
{
	size_t len = 0, i;
	uint32_t s;

	while (msg[len])
		len++;
	len++;	/* the NUL */

	/*
	 * An entry reused from an earlier read still points at a provider
	 * string; treat it as asking for the provider's string again, not as a
	 * caller buffer.
	 */
	for (s = 0; err_data && s < EFA_IO_COMP_STATUS_MAX; s++) {
		if (err_data == (const void *) efa_xpu_comp_strerror(s)) {
			err_data_size = 0;
			break;
		}
	}
	if (err_data == (const void *) efa_xpu_comp_strerror(UINT32_MAX))
		err_data_size = 0;

	if (err_data_size && err_data) {
		if (len > err_data_size)
			len = err_data_size;
		for (i = 0; i < len; i++)
			((char *) err_data)[i] = msg[i];
		e->err_data = err_data;
		e->err_data_size = len;
	} else {
		e->err_data = (void *) msg;
		e->err_data_size = len;
	}
}

/**
 * Take the failed completion at the head of the queue. It is claimed with the
 * same compare and swap a read uses, so exactly one racing reader takes it.
 *
 * Returns 1 with @e filled, or -FI_EAGAIN if the head is not a failure or
 * there is no completion.
 */
FI_XPU_FUNC int
efa_xpu_cq_take_err(struct efa_xpu_cq *c, struct fi_cq_err_entry *e)
{
	/* What the caller passed in, before the entry is cleared. */
	void *err_data = e->err_data;
	size_t err_data_size = e->err_data_size;

	for (;;) {
		uint32_t cc = EFA_XPU_LOAD(&c->cc);
		struct efa_io_rx_cdesc_ex copy;
		const struct efa_io_cdesc_common *cqe =
			(const struct efa_io_cdesc_common *) &copy;
		const struct efa_xpu_cq_qp *qp;
		struct fi_cq_data_entry d;

		if (!efa_xpu_cq_ready(c, cc))
			return -FI_EAGAIN;
		if (efa_xpu_cq_stale(c, cc)) {
			EFA_XPU_ATOMIC_CAS(&c->cc, cc, cc + 1);
			continue;
		}
		if (efa_xpu_cq_status(c, cc) == EFA_XPU_COMP_STATUS_OK)
			return -FI_EAGAIN;
		if (EFA_XPU_ATOMIC_CAS(&c->cc, cc, cc + 1) != cc)
			continue;	/* another reader moved the cursor */

		efa_xpu_cq_fetch(c, cc, &copy);
		qp = efa_xpu_cq_claimed_qp(c, cqe);
		efa_xpu_cq_fill(c, qp, cqe, &d);
		memset(e, 0, sizeof(*e));
		e->op_context = d.op_context;
		e->flags = d.flags;
		e->len = d.len;
		e->prov_errno = (int) cqe->status;
		e->err = FI_EIO;
		efa_xpu_cq_err_data(e, err_data, err_data_size,
				    efa_xpu_comp_strerror(cqe->status));
		efa_xpu_cq_release(qp, cqe);
		return 1;
	}
}


FI_XPU_FUNC int64_t
efa_xpu_cq_read(void *cq, void *buf, size_t count, int scope, int sharing_mode)
{
	struct efa_xpu_group g;
	int ret;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	/*
	 * A read is one poll for its group, with the same arguments in every
	 * thread. A group of more than one thread divides the poll
	 * (efa_xpu_cq_poll_group()) and every thread returns the same result;
	 * at work item scope each thread reads on its own, and overlapping
	 * reads take disjoint completions (efa_xpu_cq_claim_run()). count is capped
	 * at INT32_MAX because results pass between threads as an int. A NULL
	 * buf is refused: consumed completions could not be reported.
	 */
	if (g.size > 1) {
		struct efa_xpu_cq *c = efa_xpu_cq_resolve(cq);

		/* Every thread passed the same arguments, so every thread
		 * reaches the same answer here without telling the others. */
		if (!efa_xpu_cq_compat(c))
			return -FI_EOPNOTSUPP;
		if (!buf)
			return -FI_EINVAL;
		return efa_xpu_cq_poll_group(c, &g, buf, count > INT32_MAX ?
					     (uint32_t) INT32_MAX :
					     (uint32_t) count);
	}

	if (g.leader) {
		struct efa_xpu_cq *c = efa_xpu_cq_resolve(cq);

		if (!efa_xpu_cq_compat(c))
			ret = -FI_EOPNOTSUPP;
		else if (!buf)
			ret = -FI_EINVAL;
		else
			ret = efa_xpu_cq_poll(c, buf, count > INT32_MAX ?
					      (uint32_t) INT32_MAX :
					      (uint32_t) count);
	}
	efa_xpu_group_sync(&g);

	return efa_xpu_group_leave(&g, ret);
}

/** Read the failed completion at the head of the queue, as a read's group. */
FI_XPU_FUNC int64_t
efa_xpu_cq_readerr(void *cq, void *buf, uint64_t flags, int scope,
		   int sharing_mode)
{
	struct efa_xpu_group g;
	int ret;

	(void)flags;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	if (g.leader) {
		struct efa_xpu_cq *c = efa_xpu_cq_resolve(cq);

		if (!efa_xpu_cq_compat(c))
			ret = -FI_EOPNOTSUPP;
		else if (!buf)
			ret = -FI_EINVAL;
		else
			ret = efa_xpu_cq_take_err(c, (struct fi_cq_err_entry *) buf);
	}
	efa_xpu_group_sync(&g);

	return efa_xpu_group_leave(&g, ret);
}

#endif /* FI_XPU_HAVE_EFA */

#endif /* FI_XPU_DEVICE_EFA_H */
