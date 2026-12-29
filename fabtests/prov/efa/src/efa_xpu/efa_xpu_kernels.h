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

#ifndef EFA_XPU_KERNELS_H
#define EFA_XPU_KERNELS_H

#include <stdint.h>
#include <stddef.h>
#include <cuda_runtime.h>
#include <rdma/fi_xpu.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * ft_efa_xpu_lat_write_launch - Launch a write latency test on GPU, one thread.
 *
 * A ping-pong of writes, each side spinning on the last byte of @recv_buf for
 * the peer's, or with @local_only the client's writes alone, each waited on
 * for its own completion. @seq is the sequence number the previous pass ended
 * at, so a pass never mistakes the last byte an earlier one left for its own.
 * The kernel waits on @cntr and the host must read the send CQ's completions
 * meanwhile.
 * Finish the run with ft_efa_xpu_finish(*@run).
 *
 * Returns 0 on success, negative on failure.
 */
int ft_efa_xpu_lat_write_launch(struct fid_xpu_ep *xpu_ep,
				void *dest_addr, void *recv_buf,
				void *send_buf, size_t len, void *desc,
				uint64_t remote_addr, uint64_t remote_key,
				uint32_t seq, int iters, int is_client,
				int local_only, struct fid_xpu_cntr *cntr,
				cudaStream_t stream, void **run);

/**
 * ft_efa_xpu_recv_launch - Start a kernel posting @iters receives.
 *
 * It posts as fast as the queue takes them and reads no completions, leaving
 * them to a host CQ read; issuer i receives @len bytes at offset i * @len of
 * @buf. It returns once the kernel is launched, so the caller can drain the CQ
 * while it runs; finish with ft_efa_xpu_finish(*@run).
 *
 * Returns 0 on success, negative on failure.
 */
int ft_efa_xpu_recv_launch(struct fid_xpu_ep *xpu_ep, void *buf, size_t len,
			   void *desc, int iters, int scope, int threads,
			   int blocks, cudaStream_t stream, void **run);

/**
 * ft_efa_xpu_finish - Wait for a kernel a launcher started.
 *
 * Returns 0 if it did everything, -1 on a device-side failure.
 */
int ft_efa_xpu_finish(void *run, cudaStream_t stream);

/**
 * ft_efa_xpu_run_scope_reject - Check that a value that is not a scope is
 * refused from the device.
 *
 * Every device entry point that takes a scope is called once and has to return
 * -FI_EOPNOTSUPP without posting anything, so a bad scope is an error
 * the caller sees rather than a kernel that never finishes.
 *
 * @xpu_ep:       Device-side XPU endpoint handle
 * @buf:          Any registered buffer (nothing is transferred)
 * @len:          Length of @buf
 * @desc:         MR descriptor for @buf (device-side)
 * @dest_addr:    Device-side AV address of remote peer
 * @scope:        The scope expected to be refused
 * @stream:       CUDA stream for kernel launch
 *
 * Returns 0 if every entry point refused the scope, -1 otherwise.
 */
/*
 * ft_efa_xpu_set_eps - Tell the kernels how many endpoints the run posts on.
 * The endpoint handle every launcher takes is then an array of that many, and
 * issuer i posts on entry i % eps. Returns 0 on success.
 */
int ft_efa_xpu_set_eps(int eps);

/* ft_efa_xpu_set_share - Set the sharing mode posts pass. Returns 0 on success. */
int ft_efa_xpu_set_share(int share);

/*
 * ft_efa_xpu_last_run_ns - Device time of the last run's main kernel, in ns,
 * or 0 if it was not timed; reading it clears it.
 */
uint64_t ft_efa_xpu_last_run_ns(void);

/*
 * ft_efa_xpu_bw_launch - Start posting @iters operations of @opcode (0=send,
 * 1=write, 2=writedata, 3=read) in rounds, bounded only by the send queue,
 * while the host drains the CQ and @cntr counts the completions. @buf,
 * @dest_addr and @remote_addr are bases of per-issuer chunks: issuer i moves
 * @len bytes at offset i * @len, to the peer address at entry i of @dest_addr.
 * Finish with ft_efa_xpu_finish(). Returns 0 on success.
 */
int ft_efa_xpu_bw_launch(struct fid_xpu_ep *xpu_ep,
			    struct fid_xpu_cntr *cntr, int opcode,
			    void *buf, size_t len, void *desc,
			    void *dest_addr, size_t dest_addr_size,
			    uint64_t remote_addr, uint64_t remote_key,
			    int iters, int scope, int threads,
			    int blocks, cudaStream_t stream, void **run);

/*
 * ft_efa_xpu_run_partition - Check, on the GPU, that the lanes of a warp are
 * grouped by the object they name: batched per endpoint for work item posts.
 * No traffic; returns 0 on pass.
 */
int ft_efa_xpu_run_partition(cudaStream_t stream);

int ft_efa_xpu_run_scope_reject(struct fid_xpu_ep *xpu_ep,
			    void *buf, size_t len, void *desc,
			    void *dest_addr, int scope,
			    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* EFA_XPU_KERNELS_H */
