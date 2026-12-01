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
#include "efa_xpu_kernels.h"

/* What a run reports back: its device-side failures, each also printed. */
struct ft_efa_xpu_status {
	int failures;
};

/* How many endpoints the run posts on (--eps); see ft_efa_xpu_ep_of(). */
__device__ int ft_efa_xpu_eps = 1;

int ft_efa_xpu_set_eps(int eps)
{
	return cudaMemcpyToSymbol(ft_efa_xpu_eps, &eps, sizeof(eps)) ==
	       cudaSuccess ? 0 : -1;
}

/*
 * A call at a group scope is one operation for the group, so a call by the grid
 * makes one operation per issuer: per thread at the work item scope, per warp
 * at the subgroup scope, per block at the work group scope. The host counts
 * them the same way (xpu_issuers()).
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

__device__ static int ft_efa_xpu_issuers(int scope)
{
	return ft_efa_xpu_block_issuers(scope) * (int) gridDim.x;
}

/*
 * The endpoint issuer @me posts on, as the host maps it (xpu_ep_of()): block b
 * on endpoint b % eps with several blocks, else issuer me on me % eps, so the
 * lanes of a warp reach different QPs.
 */
__device__ static struct fid_xpu_ep *ft_efa_xpu_ep_of(struct fid_xpu_ep *ep,
							int me, int scope)
{
	if (gridDim.x > 1)
		return ep + (me / ft_efa_xpu_block_issuers(scope)) %
			    ft_efa_xpu_eps;
	return ep + me % ft_efa_xpu_eps;
}

/* This thread's issuer across the grid; the same in every thread of a group. */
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
 * The context every operation carries: its issuer and its sequence among that
 * issuer's operations, each plus one so none is NULL. The host checks every
 * completion hands back one of these exactly once (xpu_ctx_account()).
 */
#define FT_EFA_XPU_CTX(issuer, seq) \
	((void *) (uintptr_t) ((((uint64_t) (issuer) + 1) << 32) | \
			       ((uint64_t) (seq) + 1)))

__device__ static void ft_efa_xpu_fail(struct ft_efa_xpu_status *st)
{
	atomicAdd(&st->failures, 1);
}

__device__ static bool ft_efa_xpu_failed(struct ft_efa_xpu_status *st)
{
	return *(volatile int *) &st->failures != 0;
}

/*
 * The post kernel keeps registers to what a 1024-thread block has, or the
 * launch fails with "too many resources requested".
 */
#define FT_EFA_XPU_MAX_THREADS __launch_bounds__(1024)

static int ft_efa_xpu_begin(const char *who, struct ft_efa_xpu_status **st,
			    cudaStream_t stream)
{
	cudaError_t err;

	err = cudaMalloc((void **) st, sizeof(**st));
	if (err == cudaSuccess)
		err = cudaMemsetAsync(*st, 0, sizeof(**st), stream);
	if (err != cudaSuccess) {
		fprintf(stderr, "%s: %s\n", who, cudaGetErrorString(err));
		return -1;
	}
	return 0;
}

/* Wait for a run's kernel and report whether it failed on the device. */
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
 * Post @iters operations across the grid and read no completions: the host
 * drains the CQ meanwhile, so a post to a full queue is refused with
 * -FI_EAGAIN and made again.
 */
__global__ void FT_EFA_XPU_MAX_THREADS ft_efa_xpu_post_kernel(
	struct fid_xpu_ep *xpu_ep, int opcode,
	void *buf, size_t len, void *desc,
	void *dest_addr, size_t dest_addr_size,
	uint64_t remote_addr, uint64_t remote_key,
	int iters, int scope, struct ft_efa_xpu_status *st)
{
	int me = ft_efa_xpu_issuer(scope);
	struct fid_xpu_ep *my_ep = ft_efa_xpu_ep_of(xpu_ep, me, scope);
	int my_ops = iters / ft_efa_xpu_issuers(scope);
	void *my_buf = (char *) buf + (size_t) me * len;
	void *my_addr = (char *) dest_addr + (size_t) me * dest_addr_size;
	uint64_t my_remote = remote_addr + (uint64_t) me * len;
	int ret;

	for (int i = 0; i < my_ops; i++) {
		void *ctx = FT_EFA_XPU_CTX(me, i);

		switch (opcode) {
		case FT_EFA_XPU_OP_WRITE:
			ret = fi_xpu_write(my_ep, my_buf, len, desc, 0,
					   my_addr, my_remote, remote_key, ctx,
					   0, scope, FI_XPU_SHARE_SAFE);
			break;
		case FT_EFA_XPU_OP_WRITEDATA:
			ret = fi_xpu_write(my_ep, my_buf, len, desc,
					   0x12345678, my_addr, my_remote,
					   remote_key, ctx, FI_REMOTE_CQ_DATA,
					   scope, FI_XPU_SHARE_SAFE);
			break;
		case FT_EFA_XPU_OP_READ:
			ret = fi_xpu_read(my_ep, my_buf, len, desc, my_addr,
					  my_remote, remote_key, ctx, 0, scope,
					  FI_XPU_SHARE_SAFE);
			break;
		case FT_EFA_XPU_OP_RECV:
			ret = fi_xpu_recv(my_ep, my_buf, len, desc, NULL, ctx,
					  0, scope, FI_XPU_SHARE_SAFE);
			break;
		default:
			ret = fi_xpu_send(my_ep, my_buf, len, desc, 0,
					  my_addr, ctx, 0, scope,
					  FI_XPU_SHARE_SAFE);
			break;
		}
		if (ret == -FI_EAGAIN) {
			if (ft_efa_xpu_failed(st))
				return;
			i--;
			continue;
		}
		if (ret) {
			printf("ft_efa_xpu_post: post %d failed: %d\n", i, ret);
			ft_efa_xpu_fail(st);
			return;
		}
	}
}

int ft_efa_xpu_post_launch(struct fid_xpu_ep *xpu_ep, int opcode,
			   void *buf, size_t len, void *desc,
			   void *dest_addr, size_t dest_addr_size,
			   uint64_t remote_addr, uint64_t remote_key,
			   int iters, int scope, int threads, int blocks,
			   cudaStream_t stream, void **run)
{
	struct ft_efa_xpu_status *st;

	if (ft_efa_xpu_begin(__func__, &st, stream))
		return -1;

	ft_efa_xpu_post_kernel<<<blocks, threads, 0, stream>>>(
		xpu_ep, opcode, buf, len, desc, dest_addr, dest_addr_size,
		remote_addr, remote_key, iters, scope, st);
	if (cudaGetLastError() != cudaSuccess) {
		cudaFree(st);
		return -1;
	}

	*run = st;
	return 0;
}

int ft_efa_xpu_post_finish(void *run, cudaStream_t stream)
{
	return ft_efa_xpu_end(__func__, (struct ft_efa_xpu_status *) run,
			      stream);
}

/*
 * A value that is not a scope is refused before anything is posted. Each
 * entry point has to refuse on its own, so each one is checked.
 */
__global__ void ft_efa_xpu_scope_reject_kernel(struct fid_xpu_ep *xpu_ep,
					       void *buf, size_t len,
					       void *desc, void *dest_addr,
					       int scope,
					       struct ft_efa_xpu_status *st)
{
	int ret[4];
	const char *name[4] = { "fi_xpu_send", "fi_xpu_recv", "fi_xpu_write",
				"fi_xpu_read" };

	ret[0] = fi_xpu_send(xpu_ep, buf, len, desc, 0, dest_addr, NULL, 0,
			     scope, FI_XPU_SHARE_SAFE);
	ret[1] = fi_xpu_recv(xpu_ep, buf, len, desc, NULL, NULL, 0, scope,
			     FI_XPU_SHARE_SAFE);
	ret[2] = fi_xpu_write(xpu_ep, buf, len, desc, 0, dest_addr, 0, 0, NULL,
			      0, scope, FI_XPU_SHARE_SAFE);
	ret[3] = fi_xpu_read(xpu_ep, buf, len, desc, dest_addr, 0, 0, NULL, 0,
			     scope, FI_XPU_SHARE_SAFE);

	for (int i = 0; i < 4; i++) {
		if (ret[i] == -FI_EOPNOTSUPP)
			continue;
		printf("%s at scope %d: %d, expected %d\n", name[i], scope,
		       ret[i], -FI_EOPNOTSUPP);
		st->failures++;
	}
}

int ft_efa_xpu_run_scope_reject(struct fid_xpu_ep *xpu_ep, void *buf,
				size_t len, void *desc, void *dest_addr,
				int scope, cudaStream_t stream)
{
	struct ft_efa_xpu_status *st;

	if (ft_efa_xpu_begin(__func__, &st, stream))
		return -1;

	ft_efa_xpu_scope_reject_kernel<<<1, 1, 0, stream>>>(
		xpu_ep, buf, len, desc, dest_addr, scope, st);
	return ft_efa_xpu_end(__func__, st, stream);
}
