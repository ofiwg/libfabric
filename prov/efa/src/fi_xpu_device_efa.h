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
#include <time.h>
#include <rdma/fi_xpu.h>
#include <rdma/fi_eq.h>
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
  #define EFA_XPU_ATOMIC_CAS_BLOCK(ptr, exp, des) \
	atomicCAS_block((unsigned int *)(ptr), (exp), (des))
  #define EFA_XPU_ATOMIC_ADD64(ptr, val) \
	atomicAdd((unsigned long long *)(ptr), (unsigned long long)(val))
  #define EFA_XPU_ATOMIC_MIN(ptr, val) \
	atomicMin((unsigned int *)(ptr), (val))
  #define EFA_XPU_LOAD(ptr)	(*(volatile unsigned int *)(ptr))
  #define EFA_XPU_STORE(ptr, val)	(*(volatile unsigned int *)(ptr) = (val))
  #define EFA_XPU_LOAD64(ptr)	(*(volatile unsigned long long *)(ptr))
  /* A system-scope acquire load, which orders the loads after it. */
  FI_XPU_FUNC unsigned long long
  efa_xpu_load64_acquire(const volatile void *ptr)
  {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
	unsigned long long v;

	asm volatile("ld.acquire.sys.u64 %0, [%1];"
		     : "=l"(v) : "l"(ptr) : "memory");
	return v;
#else
	unsigned long long v = EFA_XPU_LOAD64(ptr);

	__threadfence_system();
	return v;
#endif
  }
  /* Nanoseconds from the GPU's global timer. */
  FI_XPU_FUNC unsigned long long
  efa_xpu_now_ns(void)
  {
	unsigned long long t;

	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	return t;
  }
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
  #define EFA_XPU_ATOMIC_CAS_BLOCK(ptr, exp, des) \
	({ unsigned int _e = (exp); \
	   __hip_atomic_compare_exchange_strong((unsigned int *)(ptr), &_e, \
		(des), __ATOMIC_RELAXED, __ATOMIC_RELAXED, \
		__HIP_MEMORY_SCOPE_WORKGROUP); \
	   _e; })
  #define EFA_XPU_ATOMIC_ADD64(ptr, val) \
	atomicAdd((unsigned long long *)(ptr), (unsigned long long)(val))
  #define EFA_XPU_ATOMIC_MIN(ptr, val) \
	atomicMin((unsigned int *)(ptr), (val))
  #define EFA_XPU_LOAD(ptr)	(*(volatile unsigned int *)(ptr))
  #define EFA_XPU_STORE(ptr, val)	(*(volatile unsigned int *)(ptr) = (val))
  #define EFA_XPU_LOAD64(ptr)	(*(volatile unsigned long long *)(ptr))
  FI_XPU_FUNC unsigned long long
  efa_xpu_load64_acquire(const volatile void *ptr)
  {
	return __hip_atomic_load((unsigned long long *)ptr, __ATOMIC_ACQUIRE,
				 __HIP_MEMORY_SCOPE_SYSTEM);
  }
  /* wall_clock64() counts at 100 MHz on the Instinct GPUs. */
  FI_XPU_FUNC unsigned long long
  efa_xpu_now_ns(void)
  {
	return wall_clock64() * 10ULL;
  }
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
  #define EFA_XPU_ATOMIC_CAS_BLOCK(ptr, exp, des) \
	EFA_XPU_ATOMIC_CAS(ptr, exp, des)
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
  static inline unsigned long long
  efa_xpu_load64_acquire(const volatile void *ptr)
  {
	return __atomic_load_n((const unsigned long long *)ptr,
			       __ATOMIC_ACQUIRE);
  }
  static inline unsigned long long
  efa_xpu_now_ns(void)
  {
  #ifdef CLOCK_MONOTONIC
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (unsigned long long) ts.tv_sec * 1000000000ULL +
	       (unsigned long long) ts.tv_nsec;
  #else
	/* ISO C has no monotonic clock; a spinning wait advances CPU time. */
	return (unsigned long long) clock() *
	       (1000000000ULL / CLOCKS_PER_SEC);
  #endif
  }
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

/** efa_xpu_group_bcast_u32() for a 64-bit @val. */
FI_XPU_FUNC uint64_t
efa_xpu_group_bcast_u64(struct efa_xpu_group *g, uint64_t val)
{
	uint32_t lo = efa_xpu_group_bcast_u32(g, (uint32_t) val);
	uint32_t hi = efa_xpu_group_bcast_u32(g, (uint32_t) (val >> 32));

	return ((uint64_t) hi << 32) | lo;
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
efa_xpu_cntr_compat(struct efa_xpu_cntr *cntr)
{
	return FI_VERSION_GE(cntr->version, EFA_XPU_VERSION_MIN);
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

/**
 * Move the cursor @ptr from @exp to @des with the narrowest atomic the
 * caller's @sharing_mode needs, and return the value it held, as a compare
 * and swap does. With FI_XPU_SHARE_SINGLE no other thread moves it, so a store
 * does; with FI_XPU_SHARE_GROUP only the work group's threads do, so a block
 * scope compare and swap does. Any other mode keeps device scope.
 */
FI_XPU_FUNC uint32_t
efa_xpu_cursor_cas(uint32_t *ptr, uint32_t exp, uint32_t des, int sharing_mode)
{
	switch (sharing_mode) {
	case FI_XPU_SHARE_SINGLE:
		EFA_XPU_STORE(ptr, des);
		return exp;
	case FI_XPU_SHARE_GROUP:
		return EFA_XPU_ATOMIC_CAS_BLOCK(ptr, exp, des);
	default:
		return EFA_XPU_ATOMIC_CAS(ptr, exp, des);
	}
}

/*
 * Work queue production
 *
 * Posting is lock free. A poster claims a run of slots, one per descriptor,
 * by moving pc (efa_xpu_cursor_cas()), writes its descriptors, then rings the
 * doorbell once released reaches its first slot. Claiming keeps posters out
 * of each other's slots; ringing in slot order keeps the doorbell from naming
 * a descriptor still being written. With FI_XPU_SHARE_SINGLE the caller is the
 * only poster, so released is always its first slot and is not waited on.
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
 * (efa_xpu_wq_wait_handoffs()) unless it is the only poster.
 */
FI_XPU_FUNC uint32_t
efa_xpu_wq_claim(struct efa_xpu_wq *wq, struct efa_xpu_group *g,
		 uint32_t *base, int sharing_mode)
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
			if (n && efa_xpu_cursor_cas(&wq->pc, b, b + n,
						    sharing_mode) != b)
				n = ~0u;
			else if (!n && sharing_mode != FI_XPU_SHARE_SINGLE &&
				 (!looked || looked_b != b)) {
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
		   int defer, int solo, int sharing_mode)
{
	uint32_t next = base + count;
	uint32_t db_rung;
	int fresh = 0;

	/* Take the turn in slot order, which keeps the doorbell sane. */
	if (sharing_mode != FI_XPU_SHARE_SINGLE)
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
	int sharing_mode;	/* the caller's FI_XPU_SHARE_* */
};

FI_XPU_FUNC void
efa_xpu_post_begin(struct efa_xpu_post *p, struct efa_xpu_wq *wq,
		   struct efa_xpu_group *g, uint64_t flags, int sharing_mode)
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
	p->sharing_mode = sharing_mode;

	/* One claim for the batch, which is what makes the run contiguous. */
	p->size = efa_xpu_wq_claim(wq, g, &base, sharing_mode);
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
				   p->defer, 1, p->sharing_mode);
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
				   p->defer, 0, p->sharing_mode);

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
		       uint64_t flags, int sharing_mode)
{
	/* A 128-byte entry takes the whole WQE, any other entry 64 bytes. */
	int wide = ep->sq.entry_size >= (uint32_t)sizeof(*wqe);
	struct efa_xpu_post p;

	efa_xpu_post_begin(&p, &ep->sq, g, flags, sharing_mode);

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
		 void *context, uint64_t flags, int sharing_mode)
{
	struct efa_xpu_group batch;

	efa_xpu_group_coalesce(&batch, ep);
	return efa_xpu_post_wqe_batch(ep, &batch, wqe, context, flags,
				      sharing_mode);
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
		       uint64_t flags, int sharing_mode)
{
	struct efa_xpu_post p;

	efa_xpu_post_begin(&p, &ep->rq, g, flags, sharing_mode);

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
		 void *context, uint64_t flags, int sharing_mode)
{
	struct efa_xpu_group batch;

	efa_xpu_group_coalesce(&batch, ep);
	return efa_xpu_post_rqe_batch(ep, &batch, buf, len, lkey, context,
				      flags, sharing_mode);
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
fi_xpu_write_efa(void *ep, const void *buf, size_t len, void *desc,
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
		ret = efa_xpu_post_wqe(e, &wqe, context, flags,
				       sharing_mode);
	}

	return efa_xpu_group_leave(&g, ret);
}

FI_XPU_FUNC int
fi_xpu_read_efa(void *ep, void *buf, size_t len, void *desc,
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

	/* The group's one operation, as for fi_xpu_write_efa(). */
	if (g.leader) {
		efa_xpu_wqe_read(&wqe, p, buf, len, d->lkey, addr, key);
		ret = efa_xpu_post_wqe(e, &wqe, context, flags,
				       sharing_mode);
	}

	return efa_xpu_group_leave(&g, ret);
}

FI_XPU_FUNC int
fi_xpu_send_efa(void *ep, const void *buf, size_t len, void *desc,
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

	/* The group's one operation, as for fi_xpu_write_efa(). */
	if (g.leader) {
		efa_xpu_wqe_send(&wqe, p, buf, len, d->lkey, data, flags);
		ret = efa_xpu_post_wqe(e, &wqe, context, flags,
				       sharing_mode);
	}

	return efa_xpu_group_leave(&g, ret);
}

FI_XPU_FUNC int
fi_xpu_recv_efa(void *ep, void *buf, size_t len, void *desc,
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
		ret = efa_xpu_post_rqe(e, buf, len, d->lkey, context, flags,
				       sharing_mode);

	return efa_xpu_group_leave(&g, ret);
}
#include "fi_xpu_device_efa_wr.h"

/*
 * Counter operations
 *
 * Counters are only read here, never advanced: the NIC is their only writer,
 * so no call writes shared state and every sharing mode is safe. A group-scope
 * call is one read or wait by the leader, whose result every thread returns.
 * Each read is a system-scope acquire, so what the kernel reads after it, such
 * as data a counted remote write placed, is not older than the count.
 *
 * fi_xpu_cntr_read_efa() and fi_xpu_cntr_readerr_efa() return the value
 * itself, so they can report neither an incompatible handle nor a value that
 * is not a scope; they return 0 for the latter and do not check the former.
 */
FI_XPU_FUNC uint64_t
efa_xpu_cntr_load(void *cntr, int scope, int err)
{
	struct efa_xpu_cntr *c = efa_xpu_cntr_resolve(cntr);
	struct efa_xpu_group g;
	uint64_t v = 0;

	if (efa_xpu_group_enter(&g, scope))
		return 0;
	if (g.leader)
		v = efa_xpu_load64_acquire(err ? c->err_value : c->value);
	return efa_xpu_group_bcast_u64(&g, v);
}

FI_XPU_FUNC uint64_t
fi_xpu_cntr_read_efa(void *cntr, int scope, int sharing_mode)
{
	return efa_xpu_cntr_load(cntr, scope, 0);
}

FI_XPU_FUNC uint64_t
fi_xpu_cntr_readerr_efa(void *cntr, int scope, int sharing_mode)
{
	return efa_xpu_cntr_load(cntr, scope, 1);
}

/*
 * As fi_cntr_wait(): 0 at the threshold, -FI_EAVAIL once the error value
 * changes, -FI_ETIMEDOUT after @timeout milliseconds (never if negative).
 * The leader spins while the rest of its group waits at the closing barrier.
 */
FI_XPU_FUNC int
fi_xpu_cntr_wait_efa(void *cntr, uint64_t threshold, int timeout, int scope,
		     int sharing_mode)
{
	struct efa_xpu_cntr *c = efa_xpu_cntr_resolve(cntr);
	struct efa_xpu_group g;
	unsigned long long deadline = 0;
	uint64_t err;
	int ret;

	/* Never spin on a handle whose layout this kernel cannot interpret. */
	if (!efa_xpu_cntr_compat(c))
		return -FI_EOPNOTSUPP;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	if (g.leader) {
		err = EFA_XPU_LOAD64(c->err_value);
		while (EFA_XPU_LOAD64(c->value) < threshold) {
			if (EFA_XPU_LOAD64(c->err_value) != err) {
				ret = -FI_EAVAIL;
				break;
			}
			if (timeout < 0)
				continue;
			/* Read the clock only once the counter is behind. */
			if (!deadline)
				deadline = efa_xpu_now_ns() +
					   (unsigned long long) timeout *
					   1000000ULL;
			else if (efa_xpu_now_ns() >= deadline) {
				ret = -FI_ETIMEDOUT;
				break;
			}
		}
		/* Order what the kernel reads next after the count it saw. */
		if (!ret)
			(void) efa_xpu_load64_acquire(c->value);
	}

	return efa_xpu_group_leave(&g, ret);
}

#endif /* FI_XPU_HAVE_EFA */

#endif /* FI_XPU_DEVICE_EFA_H */
