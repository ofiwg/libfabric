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

/* The opcodes ft_efa_xpu_post_launch() takes. */
enum {
	FT_EFA_XPU_OP_SEND = 0,
	FT_EFA_XPU_OP_WRITE,
	FT_EFA_XPU_OP_WRITEDATA,
	FT_EFA_XPU_OP_READ,
	FT_EFA_XPU_OP_RECV,
};

/*
 * Set how many endpoints the run posts on: the endpoint handle the launchers
 * take is an array of that many, and issuer i posts on entry i % eps (block b
 * on entry b % eps with several blocks). Returns 0 on success.
 */
int ft_efa_xpu_set_eps(int eps);

/*
 * Start a kernel that posts @iters operations of @opcode across the grid, one
 * per issuer of each call at @scope, and reads no completions: the host drains
 * the CQ while it runs. @buf, @dest_addr and @remote_addr are bases of
 * per-issuer chunks. ft_efa_xpu_post_finish() waits for the kernel through
 * @run. Returns 0 on success.
 */
int ft_efa_xpu_post_launch(struct fid_xpu_ep *xpu_ep, int opcode,
			   void *buf, size_t len, void *desc,
			   void *dest_addr, size_t dest_addr_size,
			   uint64_t remote_addr, uint64_t remote_key,
			   int iters, int scope, int threads, int blocks,
			   cudaStream_t stream, void **run);

/* Returns 0 if the kernel posted everything, -1 on a device-side failure. */
int ft_efa_xpu_post_finish(void *run, cudaStream_t stream);

/*
 * Check that every device post call refuses @scope, a value that is not a
 * scope, with -FI_EOPNOTSUPP. Nothing is transferred. Returns 0 on pass.
 */
int ft_efa_xpu_run_scope_reject(struct fid_xpu_ep *xpu_ep, void *buf,
				size_t len, void *desc, void *dest_addr,
				int scope, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* EFA_XPU_KERNELS_H */
