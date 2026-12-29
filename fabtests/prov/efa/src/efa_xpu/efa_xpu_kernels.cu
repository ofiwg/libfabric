/*
 * Copyright (c) 2026, Amazon.com, Inc.  All rights reserved.
 *
 * This software is available to you under the BSD license below:
 *
 *     Redistribution and use in source and binary forms, with or
 *     without modification, are permitted provided that the following
 *     conditions are met:
 *
 *      - Redistributions of source code must retain the above
 *        copyright notice, this list of conditions and the following
 *        disclaimer.
 *
 *      - Redistributions in binary form must reproduce the above
 *        copyright notice, this list of conditions and the following
 *        disclaimer in the documentation and/or other materials
 *        provided with the distribution.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
 * BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
 * ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
 * CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include <cstdio>
#include <rdma/fi_xpu_device.h>
#include <rdma/fi_ext_efa.h>
#include "efa_xpu_kernels.h"
#include <assert.h>

#define CNTR_TIMEOUT -1 /* infinite wait */

/*
 * What a run hands back to the host, and what it measures its counters from.
 *
 * @failures counts the device-side errors of the run - a refused post, an
 * error counted on a counter - so the host reports a failure
 * rather than a pass when one happens. The kernels print each one too.
 *
 * The counter bases are read before the kernel starts, by a kernel of their own
 * (see ft_efa_xpu_begin()). The threads of a run share the counter, so they
 * must all measure from the same starting point, and with more than one block
 * no kernel can arrange that itself: a block cannot wait for another, so a late
 * block reading the base would read one that the other blocks had already
 * moved.
 */
struct ft_efa_xpu_status {
	int		failures;
	int		pad;
	uint64_t	cntr_base;
	uint64_t	err_base;
};

/*
 * How many endpoints the run posts on (--eps): the handles the kernels are
 * given are an array of this many, and each issuer posts on the one
 * ft_efa_xpu_ep_of() names.
 */
__device__ int ft_efa_xpu_eps = 1;

/*
 * --share: the sharing mode the posts pass (fi_xpu(3)). Counter reads stay
 * FI_XPU_SHARE_SAFE: every issuer shares the counters.
 */
__device__ int ft_efa_xpu_share = FI_XPU_SHARE_SAFE;

int ft_efa_xpu_set_share(int share)
{
	return cudaMemcpyToSymbol(ft_efa_xpu_share, &share, sizeof(share)) ==
	       cudaSuccess ? 0 : -1;
}

int ft_efa_xpu_set_eps(int eps)
{
	return cudaMemcpyToSymbol(ft_efa_xpu_eps, &eps, sizeof(eps)) ==
	       cudaSuccess ? 0 : -1;
}

/*
 * The issuers of a call.
 *
 * A call at a group scope is one operation for the group (fi_xpu(3)), and a
 * call at FI_XPU_WORK_ITEM one for its thread, so what a call by the grid makes
 * is one operation per issuer: per thread at the work item scope, per warp at
 * the subgroup scope, per block at the work group scope. A block that is not a
 * whole number of warps ends in a smaller warp, which is an issuer like the
 * rest. The host counts them the same way (xpu_issuers()).
 */
__device__ static int ft_efa_xpu_block_issuers(int scope)
{
	switch (scope) {
	case FI_XPU_SUBGROUP:
		return (int) ((blockDim.x + warpSize - 1) / warpSize);
	case FI_XPU_WORK_GROUP:
		return 1;
	default:
		return (int) blockDim.x;
	}
}

/* Every issuer of the grid, which is how many operations one call makes. */
__device__ static int ft_efa_xpu_issuers(int scope)
{
	return ft_efa_xpu_block_issuers(scope) * (int) gridDim.x;
}

/*
 * The endpoint issuer @me posts on, as the host maps it (xpu_ep_of()): with
 * several blocks, its block's, block b on endpoint b % eps; within one block,
 * issuer me on endpoint me % eps, so the lanes of a warp reach different QPs.
 */
__device__ static struct fid_xpu_ep *ft_efa_xpu_ep_of(struct fid_xpu_ep *ep,
							int me, int scope)
{
	if ((int) gridDim.x > 1)
		return ep + (me / ft_efa_xpu_block_issuers(scope)) %
			    ft_efa_xpu_eps;
	return ep + me % ft_efa_xpu_eps;
}

/*
 * The issuer this thread belongs to, as an index across the grid. Every thread
 * of a group computes the same one, which is what makes the arguments derived
 * from it identical across the group, as a group-scope call requires.
 */
__device__ static int ft_efa_xpu_issuer(int scope)
{
	int in_block;

	switch (scope) {
	case FI_XPU_SUBGROUP:
		in_block = (int) (threadIdx.x / warpSize);
		break;
	case FI_XPU_WORK_GROUP:
		in_block = 0;
		break;
	default:
		in_block = (int) threadIdx.x;
		break;
	}

	return (int) blockIdx.x * ft_efa_xpu_block_issuers(scope) + in_block;
}

/*
 * One issuer's slice of a grid-wide total, counted in operations.
 *
 * Every call by the grid makes one operation per issuer, so the grid walks
 * @total in rounds of its issuer count and each issuer owns one operation of
 * every round. The split is even because a group-scope call is a collective:
 * a group that made fewer calls than the rest would leave its threads waiting
 * at a barrier the others never reach. The host rounds every total down to a
 * multiple of the round, so nothing is lost to the division.
 */
__device__ static int ft_efa_xpu_issuer_share(int total, int scope)
{
	return total / ft_efa_xpu_issuers(scope);
}

/*
 * The context every operation carries: its issuer and its sequence among that
 * issuer's operations, each plus one so that no context is NULL. A completion
 * hands it back, which is what checks that the provider returns the context a
 * post was given - from the descriptor's 64-bit request ID, or from the
 * context table a 16-bit one indexes - rather than anything standing in for it.
 * The host decodes the same encoding (xpu_ctx_decode() in efa_xpu.c).
 */
#define FT_EFA_XPU_CTX(issuer, seq) \
	((void *) (uintptr_t) ((((uint64_t) (issuer) + 1) << 32) | \
			       ((uint64_t) (seq) + 1)))


/*
 * Wait for @cntr to reach @threshold, or for an error to be counted on it.
 *
 * fi_xpu_cntr_wait() only sees errors counted while it waits, and a failure
 * leaves the threshold unmet. So watch both against the run's error base, and
 * hand over to fi_xpu_cntr_wait() once the threshold is known to be met, so the
 * call is still exercised. No counter call is collective, so
 * every thread waits for itself and the scope only says who is calling.
 *
 * Returns -FI_EIO if an error was counted since the run began, else what
 * fi_xpu_cntr_wait() returns.
 */
__device__ static int ft_efa_xpu_cntr_wait(struct fid_xpu_cntr *cntr,
					   uint64_t threshold, uint64_t err_base,
					   int scope)
{
	while (fi_xpu_cntr_read(cntr, FI_XPU_WORK_ITEM,
				FI_XPU_SHARE_SAFE) < threshold) {
		if (fi_xpu_cntr_readerr(cntr, FI_XPU_WORK_ITEM,
					FI_XPU_SHARE_SAFE) != err_base)
			return -FI_EIO;
	}

	return fi_xpu_cntr_wait(cntr, threshold, CNTR_TIMEOUT, scope,
				FI_XPU_SHARE_SAFE);
}


__device__ static void ft_efa_xpu_fail(struct ft_efa_xpu_status *st)
{
	atomicAdd(&st->failures, 1);
}

__device__ static bool ft_efa_xpu_failed(struct ft_efa_xpu_status *st)
{
	return *(volatile int *) &st->failures != 0;
}

/* Read the counter bases a run measures from - see struct ft_efa_xpu_status. */
/*
 * The issuer kernels are launched with up to 1024 threads a block (--threads),
 * so tell the compiler to fit them in the registers a block of that size has:
 * without the bound it is free to use more per thread than a full block can
 * get, and the launch fails with "too many resources requested".
 */
#define FT_EFA_XPU_MAX_THREADS __launch_bounds__(1024)

__global__ void ft_efa_xpu_cntr_base_kernel(struct fid_xpu_cntr *cntr,
					    struct ft_efa_xpu_status *st)
{
	st->cntr_base = fi_xpu_cntr_read(cntr, FI_XPU_WORK_ITEM,
					 FI_XPU_SHARE_SAFE);
	st->err_base = fi_xpu_cntr_readerr(cntr, FI_XPU_WORK_ITEM,
					   FI_XPU_SHARE_SAFE);
}

/*
 * Set up a run: allocate the status block the kernel reports into and, when the
 * run waits on @cntr, fill in its bases ahead of it on the same stream.
 */
static int ft_efa_xpu_begin(const char *who, struct fid_xpu_cntr *cntr,
			    struct ft_efa_xpu_status **st, cudaStream_t stream)
{
	cudaError_t err;

	err = cudaMalloc((void **) st, sizeof(**st));
	if (err != cudaSuccess) {
		fprintf(stderr, "%s: cudaMalloc: %s\n", who,
			cudaGetErrorString(err));
		return -1;
	}

	err = cudaMemsetAsync(*st, 0, sizeof(**st), stream);
	if (err == cudaSuccess)
		err = cudaStreamSynchronize(stream);
	if (err == cudaSuccess && cntr) {
		ft_efa_xpu_cntr_base_kernel<<<1, 1, 0, stream>>>(cntr, *st);
		err = cudaGetLastError();
	}
	if (err != cudaSuccess) {
		fprintf(stderr, "%s: %s\n", who, cudaGetErrorString(err));
		cudaFree(*st);
		return -1;
	}

	return 0;
}

/*
 * The device time of a run's main kernel, between two events recorded on its
 * stream around that launch only: the setup, the check that follows and the
 * host's wait are left out, so a run reports the time its operations took.
 */
static cudaEvent_t ft_efa_xpu_t0, ft_efa_xpu_t1;
static bool ft_efa_xpu_timed;
static uint64_t ft_efa_xpu_ns;

static void ft_efa_xpu_mark(bool stop, cudaStream_t stream)
{
	if (!ft_efa_xpu_t0 && (cudaEventCreate(&ft_efa_xpu_t0) != cudaSuccess ||
			       cudaEventCreate(&ft_efa_xpu_t1) != cudaSuccess))
		return;
	cudaEventRecord(stop ? ft_efa_xpu_t1 : ft_efa_xpu_t0, stream);
	ft_efa_xpu_timed = stop;
}

uint64_t ft_efa_xpu_last_run_ns(void)
{
	uint64_t ns = ft_efa_xpu_ns;

	ft_efa_xpu_ns = 0;
	return ns;
}

/*
 * Finish a run whose kernel was just launched: wait for it and report whether
 * it, or anything it did on the device, failed.
 */
static int ft_efa_xpu_end(const char *who, struct ft_efa_xpu_status *st,
			  cudaStream_t stream)
{
	cudaError_t err;
	int failures = -1;

	err = cudaGetLastError();
	if (err == cudaSuccess)
		err = cudaMemcpyAsync(&failures, &st->failures,
				      sizeof(failures), cudaMemcpyDeviceToHost,
				      stream);
	if (err == cudaSuccess)
		err = cudaStreamSynchronize(stream);

	cudaFree(st);

	if (err == cudaSuccess && ft_efa_xpu_timed) {
		float ms = 0;

		if (cudaEventElapsedTime(&ms, ft_efa_xpu_t0, ft_efa_xpu_t1) ==
		    cudaSuccess)
			ft_efa_xpu_ns = (uint64_t) ((double) ms * 1e6);
	}
	ft_efa_xpu_timed = false;

	if (err != cudaSuccess) {
		fprintf(stderr, "%s: %s\n", who, cudaGetErrorString(err));
		return -1;
	}
	if (failures)
		fprintf(stderr, "%s: %d device-side failure(s)\n", who,
			failures);

	return failures ? -1 : 0;
}

/*
 * Write latency, run by one thread. In a ping-pong each side writes its buffer
 * into the peer's, the last byte carrying the iteration's sequence number, and
 * spins on the last byte of its own buffer for the peer's write, as perftest's
 * ib_write_lat and NCCL GIN's ginPutLatency_pingPong do; no receive is posted.
 * With @local_only only the client writes, and waits for each write's own
 * completion, as ginPutLatency_ping does. The host reads the CQ: the kernel
 * waits on @cntr and retries a write that finds no room.
 */
__global__ void ft_efa_xpu_lat_write_kernel(struct fid_xpu_ep *ep, void *addr,
					    void *recv_buf, void *send_buf,
					    size_t len, void *desc,
					    uint64_t remote, uint64_t key,
					    uint32_t seq, int iters,
					    int is_client, int local_only,
					    struct fid_xpu_cntr *cntr,
					    struct ft_efa_xpu_status *st)
{
	volatile uint8_t *peer_seq = (volatile uint8_t *) recv_buf + len - 1;
	uint8_t *my_seq = (uint8_t *) send_buf + len - 1;
	int posted = 0, ret;

	for (int i = 0; i < iters; i++) {
		uint8_t want = (uint8_t) (seq + (uint32_t) i + 1);

		if (!is_client) {
			while (*peer_seq != want)
				;
		}

		*my_seq = want;
		/* A host CQ read checks the context; see xpu_ctx_account(). */
		while ((ret = fi_xpu_write(ep, send_buf, len, desc, 0, addr,
					   remote, key, FT_EFA_XPU_CTX(0, i), 0,
					   FI_XPU_WORK_ITEM,
					   ft_efa_xpu_share)) == -FI_EAGAIN)
			;
		if (ret) {
			printf("ft_efa_xpu_lat_write: write failed: %d\n", ret);
			ft_efa_xpu_fail(st);
			return;
		}
		posted++;

		if (local_only && cntr) {
			uint64_t want_cnt = st->cntr_base + (uint64_t) posted;

			while (fi_xpu_cntr_read(cntr, FI_XPU_WORK_ITEM,
						FI_XPU_SHARE_SAFE) < want_cnt) {
				if (fi_xpu_cntr_readerr(cntr, FI_XPU_WORK_ITEM,
							FI_XPU_SHARE_SAFE) !=
				    st->err_base) {
					printf("ft_efa_xpu_lat_write: write "
					       "failed\n");
					ft_efa_xpu_fail(st);
					return;
				}
			}
		} else if (is_client) {
			while (*peer_seq != want)
				;
		}
	}
}

int ft_efa_xpu_lat_write_launch(struct fid_xpu_ep *xpu_ep,
				void *dest_addr, void *recv_buf,
				void *send_buf, size_t len, void *desc,
				uint64_t remote_addr, uint64_t remote_key,
				uint32_t seq, int iters, int is_client,
				int local_only, struct fid_xpu_cntr *cntr,
				cudaStream_t stream, void **run)
{
	struct ft_efa_xpu_status *st;

	if (ft_efa_xpu_begin(__func__, cntr, &st, stream))
		return -1;

	ft_efa_xpu_mark(false, stream);
	ft_efa_xpu_lat_write_kernel<<<1, 1, 0, stream>>>(
		xpu_ep, dest_addr, recv_buf, send_buf, len, desc,
		remote_addr, remote_key, seq, iters, is_client, local_only,
		cntr, st);
	ft_efa_xpu_mark(true, stream);

	*run = st;
	return 0;
}

/* One operation of a bandwidth run: opcode 0 send, 1 write, 2 write with
 * immediate data, 3 read. */
__device__ static int ft_efa_xpu_post_one(int opcode, struct fid_xpu_ep *ep,
					  void *buf, size_t len, void *desc,
					  void *addr, uint64_t remote,
					  uint64_t key, void *ctx, int scope)
{
	/* Writes ask for the message rate hint, as NCCL GIN's puts do. */
	switch (opcode) {
	case 1:
		return fi_xpu_write(ep, buf, len, desc, 0, addr, remote, key,
				    ctx, FI_EFA_WR_HIGH_PPS, scope,
				    ft_efa_xpu_share);
	case 2:
		return fi_xpu_write(ep, buf, len, desc, 0x12345678, addr,
				    remote, key, ctx,
				    FI_REMOTE_CQ_DATA | FI_EFA_WR_HIGH_PPS,
				    scope, ft_efa_xpu_share);
	case 3:
		return fi_xpu_read(ep, buf, len, desc, addr, remote, key, ctx,
				   0, scope, ft_efa_xpu_share);
	default:
		return fi_xpu_send(ep, buf, len, desc, 0, addr, ctx, 0, scope,
				   ft_efa_xpu_share);
	}
}

/*
 * Post @iters receives as fast as the queue takes them, reading no completions:
 * the host drains the receive CQ meanwhile, so a post that finds no room is
 * only made again.
 */
__global__ void FT_EFA_XPU_MAX_THREADS ft_efa_xpu_recv_kernel(
	struct fid_xpu_ep *xpu_ep, void *buf, size_t len, void *desc,
	int iters, int scope, struct ft_efa_xpu_status *st)
{
	int me = ft_efa_xpu_issuer(scope);
	struct fid_xpu_ep *my_ep = ft_efa_xpu_ep_of(xpu_ep, me, scope);
	int my_ops = ft_efa_xpu_issuer_share(iters, scope);
	void *my_buf = (char *) buf + (size_t) me * len;
	int ret;

	for (int i = 0; i < my_ops; i++) {
		do {
			ret = fi_xpu_recv(my_ep, my_buf, len, desc, NULL,
					  FT_EFA_XPU_CTX(me, i), 0, scope,
					  ft_efa_xpu_share);
		} while (ret == -FI_EAGAIN && !ft_efa_xpu_failed(st));
		if (ret) {
			if (ret != -FI_EAGAIN) {
				printf("ft_efa_xpu_recv: post %d failed: %d\n",
				       i, ret);
				ft_efa_xpu_fail(st);
			}
			return;
		}
	}
}

int ft_efa_xpu_recv_launch(struct fid_xpu_ep *xpu_ep, void *buf, size_t len,
			   void *desc, int iters, int scope, int threads,
			   int blocks, cudaStream_t stream, void **run)
{
	struct ft_efa_xpu_status *st;

	if (ft_efa_xpu_begin(__func__, NULL, &st, stream))
		return -1;

	ft_efa_xpu_recv_kernel<<<blocks, threads, 0, stream>>>(
		xpu_ep, buf, len, desc, iters, scope, st);
	if (cudaGetLastError() != cudaSuccess) {
		cudaFree(st);
		return -1;
	}

	*run = st;
	return 0;
}

int ft_efa_xpu_finish(void *run, cudaStream_t stream)
{
	return ft_efa_xpu_end(__func__, (struct ft_efa_xpu_status *) run,
			      stream);
}

/*
 * The bandwidth kernel: post @iters operations in rounds, the block meeting
 * after each, while the host drains the CQ; the counter alone tells the kernel
 * of completions. It ends once the counter has counted every operation, so its
 * time is the transfer's.
 */
__global__ void FT_EFA_XPU_MAX_THREADS ft_efa_xpu_bw_kernel(
	struct fid_xpu_ep *xpu_ep, struct fid_xpu_cntr *cntr, int opcode,
	void *buf, size_t len, void *desc,
	void *dest_addr, size_t dest_addr_size,
	uint64_t remote_addr, uint64_t remote_key,
	int iters, int scope, struct ft_efa_xpu_status *st)
{
	int me = ft_efa_xpu_issuer(scope);
	struct fid_xpu_ep *my_ep = ft_efa_xpu_ep_of(xpu_ep, me, scope);
	int my_ops = ft_efa_xpu_issuer_share(iters, scope);
	void *my_buf = (char *) buf + (size_t) me * len;
	void *my_addr = (char *) dest_addr + (size_t) me * dest_addr_size;
	uint64_t my_remote = remote_addr + (uint64_t) me * len;
	int ret;

	for (int i = 0; i < my_ops; i++) {
		do {
			ret = ft_efa_xpu_post_one(opcode, my_ep, my_buf, len,
						  desc, my_addr, my_remote,
						  remote_key,
						  FT_EFA_XPU_CTX(me, i), scope);
		} while (ret == -FI_EAGAIN && !ft_efa_xpu_failed(st));
		if (ret && ret != -FI_EAGAIN) {
			printf("ft_efa_xpu_bw: post %d failed: %d\n", i, ret);
			ft_efa_xpu_fail(st);
		}
		if (__syncthreads_or(ft_efa_xpu_failed(st)))
			return;
	}

	if (ft_efa_xpu_cntr_wait(cntr, st->cntr_base + iters, st->err_base,
				 scope))
		ft_efa_xpu_fail(st);
}

int ft_efa_xpu_bw_launch(struct fid_xpu_ep *xpu_ep,
			    struct fid_xpu_cntr *cntr, int opcode,
			    void *buf, size_t len, void *desc,
			    void *dest_addr, size_t dest_addr_size,
			    uint64_t remote_addr, uint64_t remote_key,
			    int iters, int scope, int threads,
			    int blocks, cudaStream_t stream, void **run)
{
	struct ft_efa_xpu_status *st;

	if (ft_efa_xpu_begin(__func__, cntr, &st, stream))
		return -1;

	ft_efa_xpu_mark(false, stream);
	ft_efa_xpu_bw_kernel<<<blocks, threads, 0, stream>>>(
		xpu_ep, cntr, opcode, buf, len, desc, dest_addr,
		dest_addr_size, remote_addr, remote_key, iters, scope, st);
	ft_efa_xpu_mark(true, stream);
	if (cudaGetLastError() != cudaSuccess) {
		cudaFree(st);
		return -1;
	}

	*run = st;
	return 0;
}

/*
 * A value that is not a scope is refused before anything is posted, so an application gets an error rather
 * than a queue it has half committed to. Each entry point has to refuse on its
 * own, so each one is checked.
 */
__global__ void ft_efa_xpu_scope_reject_kernel(
	struct fid_xpu_ep *xpu_ep,
	void *buf, size_t len, void *desc,
	void *dest_addr, int scope, struct ft_efa_xpu_status *st)
{
	int fails = 0;
	int ret;

	ret = fi_xpu_send(xpu_ep, buf, len, desc, 0, dest_addr, NULL, 0, scope,
			  ft_efa_xpu_share);
	if (ret != -FI_EOPNOTSUPP) {
		printf("fi_xpu_send at scope %d: %d, expected %d\n", scope, ret,
		       -FI_EOPNOTSUPP);
		fails++;
	}

	ret = fi_xpu_recv(xpu_ep, buf, len, desc, NULL, NULL, 0, scope,
			  ft_efa_xpu_share);
	if (ret != -FI_EOPNOTSUPP) {
		printf("fi_xpu_recv at scope %d: %d, expected %d\n", scope, ret,
		       -FI_EOPNOTSUPP);
		fails++;
	}

	ret = fi_xpu_write(xpu_ep, buf, len, desc, 0, dest_addr, 0, 0, NULL, 0,
			   scope, ft_efa_xpu_share);
	if (ret != -FI_EOPNOTSUPP) {
		printf("fi_xpu_write at scope %d: %d, expected %d\n", scope, ret,
		       -FI_EOPNOTSUPP);
		fails++;
	}

	ret = fi_xpu_read(xpu_ep, buf, len, desc, dest_addr, 0, 0, NULL, 0,
			  scope, ft_efa_xpu_share);
	if (ret != -FI_EOPNOTSUPP) {
		printf("fi_xpu_read at scope %d: %d, expected %d\n", scope, ret,
		       -FI_EOPNOTSUPP);
		fails++;
	}

	st->failures = fails;
}

int ft_efa_xpu_run_scope_reject(struct fid_xpu_ep *xpu_ep,
			    void *buf, size_t len, void *desc,
			    void *dest_addr, int scope,
			    cudaStream_t stream)
{
	struct ft_efa_xpu_status *st;

	if (ft_efa_xpu_begin(__func__, NULL, &st, stream))
		return -1;

	/* One thread: a value that is not a scope is refused without any cooperation. */
	ft_efa_xpu_scope_reject_kernel<<<1, 1, 0, stream>>>(
		xpu_ep, buf, len, desc, dest_addr, scope, st);

	return ft_efa_xpu_end(__func__, st, stream);
}

/*
 * The threads converged at a call that name the same object are one group for
 * it: the lanes of a warp that post at the work item scope are batched per
 * endpoint. A host build has
 * one lane, so this is where the partition across lanes is checked: each lane
 * names one of three objects by its lane number, first with the whole warp
 * converged and then with only its even lanes, and checks the group it lands
 * in - the lanes naming its object, ranked densely, led by the lowest of them.
 * The objects are never dereferenced: forming a group reads only their
 * addresses.
 */
__device__ static int ft_efa_xpu_check_group(const struct efa_xpu_group *g,
					     unsigned int active, int pick)
{
	unsigned int lane = threadIdx.x % warpSize;
	unsigned int mine = 0;
	int rank = 0;

	for (unsigned int l = 0; l < 32; l++) {
		if (!(active & (1u << l)) || (int) (l % 3) != pick)
			continue;
		if (l < lane)
			rank++;
		mine |= 1u << l;
	}
	if ((unsigned int) g->mask != mine || g->size != __popc(mine) ||
	    g->rank != rank || g->leader != (rank == 0) ||
	    g->leader_lane != __ffs(mine) - 1) {
		printf("ft_efa_xpu_partition: lane %u pick %d: mask %#x size %d "
		       "rank %d, expected %#x %d %d\n", lane, pick,
		       (unsigned int) g->mask, g->size, g->rank, mine,
		       __popc(mine), rank);
		return 1;
	}
	return 0;
}

__global__ void ft_efa_xpu_partition_kernel(struct ft_efa_xpu_status *st)
{
	__shared__ uint64_t objs[3];
	unsigned int lane = threadIdx.x % warpSize;
	int pick = (int) (lane % 3);
	void *obj = &objs[pick];
	struct efa_xpu_group g;
	int fails = 0;

	/* The whole warp: three batches. */
	efa_xpu_group_coalesce(&g, obj);
	fails += ft_efa_xpu_check_group(&g, 0xffffffffu, pick);
	__syncwarp();

	/* Only the even lanes: the partition is of the lanes that are here. */
	if (!(lane & 1)) {
		efa_xpu_group_coalesce(&g, obj);
		fails += ft_efa_xpu_check_group(&g, 0x55555555u, pick);
	}
	__syncwarp();

	if (fails)
		atomicAdd(&st->failures, fails);
}

int ft_efa_xpu_run_partition(cudaStream_t stream)
{
	struct ft_efa_xpu_status *st;

	if (ft_efa_xpu_begin(__func__, NULL, &st, stream))
		return -1;

	ft_efa_xpu_partition_kernel<<<1, 32, 0, stream>>>(st);
	return ft_efa_xpu_end(__func__, st, stream);
}
