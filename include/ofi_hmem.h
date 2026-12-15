/*
 * (C) Copyright 2020 Hewlett Packard Enterprise Development LP
 * (C) Copyright 2020-2021 Intel Corporation. All rights reserved.
 *
 * This software is available to you under a choice of one of two
 * licenses.  You may choose to be licensed under the terms of the GNU
 * General Public License (GPL) Version 2, available from the file
 * COPYING in the main directory of this source tree, or the
 * BSD license below:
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

#ifndef _OFI_HMEM_H_
#define _OFI_HMEM_H_

#if HAVE_CONFIG_H
#include <config.h>
#endif

#include <rdma/fi_domain.h>
#include <rdma/fi_xpu.h>
#include <stdbool.h>
#include "ofi_mr.h"

extern bool ofi_hmem_disable_p2p;

typedef void* ofi_hmem_async_event_t;

#define MAX_NUM_ASYNC_OP	4

#if HAVE_CUDA

#include <cuda.h>
#include <cuda_runtime.h>

/* Libfabric supported CUDA operations. */
cudaError_t ofi_cudaMemcpy(void* dst, const void* src, size_t count,
			   enum cudaMemcpyKind kind);
const char *ofi_cudaGetErrorName(cudaError_t error);
const char *ofi_cudaGetErrorString(cudaError_t error);
CUresult ofi_cuGetErrorName(CUresult error, const char** pStr);
CUresult ofi_cuGetErrorString(CUresult error, const char** pStr);
CUresult ofi_cuPointerGetAttribute(void *data, CUpointer_attribute attribute,
				   CUdeviceptr ptr);
CUresult ofi_cuPointerGetAttributes(unsigned int num_attributes,
				    CUpointer_attribute *attributes,
				    void **data, CUdeviceptr ptr);
CUresult ofi_cuDeviceCanAccessPeer(int *canAccessPeer, CUdevice srcDevice,
				   CUdevice dstDevice);
cudaError_t ofi_cudaHostRegister(void *ptr, size_t size, unsigned int flags);
cudaError_t ofi_cudaHostUnregister(void *ptr);
cudaError_t ofi_cudaMalloc(void **ptr, size_t size);
cudaError_t ofi_cudaFree(void *ptr);
CUresult ofi_cuDeviceGet(CUdevice *device, int ordinal);
CUresult ofi_cuCtxGetCurrent(CUcontext *pctx);
#if HAVE_CUDA_CTX_SYNC_MEMOPS
CUresult ofi_cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int *flags,
					int *active);
CUresult ofi_cuDevicePrimaryCtxSetFlags(CUdevice dev, unsigned int flags);
#endif
CUresult ofi_cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev);
CUresult ofi_cuCtxDestroy(CUcontext ctx);
CUresult ofi_cuMemAlloc(CUdeviceptr *dptr, size_t bytesize);
CUresult ofi_cuMemFree(CUdeviceptr dptr);
CUresult ofi_cuStreamCreate(CUstream *phStream, unsigned int flags);
CUresult ofi_cuStreamDestroy(CUstream hStream);
CUresult ofi_cuStreamSynchronize(CUstream hStream);
CUresult ofi_cuEventCreate(CUevent *phEvent, unsigned int flags);
CUresult ofi_cuEventDestroy(CUevent hEvent);
CUresult ofi_cuEventRecord(CUevent hEvent, CUstream hStream);
CUresult ofi_cuEventSynchronize(CUevent hEvent);
CUresult ofi_cuEventQuery(CUevent hEvent);
CUresult ofi_cuMemcpyDtoDAsync(CUdeviceptr dstDevice, CUdeviceptr srcDevice,
			       size_t byte_count, CUstream hStream);
cudaError_t ofi_cudaHostAlloc(void **pHost, size_t size, unsigned int flags);
cudaError_t ofi_cudaFreeHost(void *ptr);

#endif /* HAVE_CUDA */

#if HAVE_ROCR

#include <hsa/hsa_ext_amd.h>

/* Libfabric support ROCr operations. */

hsa_status_t ofi_hsa_amd_pointer_info(void *ptr, hsa_amd_pointer_info_t *info,
				      void *(*alloc)(size_t),
				      uint32_t *num_agents_accessible,
				      hsa_agent_t **accessible);
const char *ofi_hsa_status_to_string(hsa_status_t status);

hsa_status_t ofi_hsa_amd_dereg_dealloc_cb(void *ptr,
					  hsa_amd_deallocation_callback_t cb);
hsa_status_t ofi_hsa_amd_reg_dealloc_cb(void *ptr,
					hsa_amd_deallocation_callback_t cb,
					void *user_data);

#endif /* HAVE_ROCR */

struct ofi_hmem_ops {
	bool initialized;
	bool async_copy_enabled;
	int (*init)(void);
	int (*cleanup)(void);
	int (*create_async_copy_event)(uint64_t device,
				       ofi_hmem_async_event_t *event);
	int (*free_async_copy_event)(uint64_t device,
				     ofi_hmem_async_event_t event);
	int (*async_copy_to_hmem)(uint64_t device, void *dest, const void *src,
			    size_t size, ofi_hmem_async_event_t event);
	int (*async_copy_from_hmem)(uint64_t device, void *dest,
			const void *src, size_t size,
			ofi_hmem_async_event_t event);
	int (*async_copy_query)(ofi_hmem_async_event_t event);
	int (*copy_to_hmem)(uint64_t device, void *dest, const void *src,
			size_t size);
	int (*copy_from_hmem)(uint64_t device, void *dest, const void *src,
			size_t size);
	bool (*is_addr_valid)(const void *addr, uint64_t *device, uint64_t *flags);
	int (*get_handle)(void *base_addr, size_t base_length, void **handle);
	int (*open_handle)(void **handle, size_t base_length, uint64_t device,
			   void **mapped_addr);
	int (*close_handle)(void *mapped_addr, void **handle);
	int (*host_register)(void *addr, size_t size);
	int (*host_unregister)(void *addr);
	int (*get_base_addr)(const void *addr, size_t len, void **base_addr,
			     size_t *base_length);
	bool (*is_ipc_enabled)(void);
	int (*get_ipc_handle_size)(size_t *size);
	int (*dev_register)(const void *addr, size_t size, uint64_t *handle);
	int (*dev_unregister)(uint64_t handle);
	int (*dev_reg_copy_to_hmem)(uint64_t handle, void *dest,
				    const void *src, size_t size);
	int (*dev_reg_copy_from_hmem)(uint64_t handle, void *dest,
				      const void *src, size_t size);
	int (*get_dmabuf_fd)(const void *addr, uint64_t size, int *fd,
			     uint64_t *offset);
	int (*put_dmabuf_fd)(int fd);
	int (*dev_alloc)(uint64_t device, uint64_t size, uint64_t alignment,
			 uint64_t flags, void **addr, int *fd,
			 uint64_t *offset);
	int (*dev_import)(uint64_t device, void *host_addr, uint64_t size,
			  int fd, uint64_t flags, void **dev_addr);
	int (*dev_unimport)(uint64_t device, void *host_addr);
	void (*dev_free)(uint64_t device, void *addr);
};

extern struct ofi_hmem_ops hmem_ops[];

int rocr_copy_from_dev(uint64_t device, void *dest, const void *src,
		       size_t size);
int rocr_copy_to_dev(uint64_t device, void *dest, const void *src,
		     size_t size);
int rocr_hmem_init(void);
int rocr_hmem_cleanup(void);
bool rocr_is_addr_valid(const void *addr, uint64_t *device, uint64_t *flags);
int rocr_host_register(void *ptr, size_t size);
int rocr_host_unregister(void *ptr);
int rocr_get_ipc_handle_size(size_t *size);
int rocr_get_base_addr(const void *ptr, size_t len, void **base, size_t *size);
int rocr_get_handle(void *dev_buf, size_t size, void **handle);
int rocr_open_handle(void **handle, size_t size, uint64_t device,
		     void **ipc_ptr);
int rocr_close_handle(void *ipc_ptr, void **handle);
bool rocr_is_ipc_enabled(void);
int rocr_create_async_copy_event(uint64_t device,
				 ofi_hmem_async_event_t *event);
int rocr_free_async_copy_event(uint64_t device, ofi_hmem_async_event_t event);
int rocr_async_copy_to_dev(uint64_t device, void *dst, const void *src,
			  size_t size, ofi_hmem_async_event_t event);
int rocr_async_copy_from_dev(uint64_t device, void *dst, const void *src,
			    size_t size, ofi_hmem_async_event_t event);
int rocr_async_copy_query(ofi_hmem_async_event_t event);
int rocr_dev_register(const void *addr, size_t size, uint64_t *handle);
int rocr_dev_unregister(uint64_t handle);
int rocr_dev_reg_copy_to_hmem(uint64_t handle, void *dest, const void *src,
			      size_t size);
int rocr_dev_reg_copy_from_hmem(uint64_t handle, void *dest, const void *src,
				size_t size);
int rocr_hmem_get_dmabuf_fd(const void *addr, uint64_t size, int *dmabuf_fd,
			    uint64_t *offset);
int rocr_hmem_put_dmabuf_fd(int fd);
void *rocr_alloc(size_t size);
void rocr_free(void *ptr);
bool rocr_is_dmabuf_requested(void);

int cuda_copy_to_dev(uint64_t device, void *dev, const void *host, size_t size);
int cuda_copy_from_dev(uint64_t device, void *host, const void *dev, size_t size);
int cuda_create_async_copy_event(uint64_t device, ofi_hmem_async_event_t *event);
int cuda_free_async_copy_event(uint64_t device, ofi_hmem_async_event_t event);
int cuda_async_copy_to_dev(uint64_t device, void *dst, const void *src,
			   size_t size, ofi_hmem_async_event_t event);
int cuda_async_copy_from_dev(uint64_t device, void *dst, const void *src,
			     size_t size, ofi_hmem_async_event_t event);
int cuda_async_copy_query(ofi_hmem_async_event_t event);
int cuda_hmem_init(void);
int cuda_hmem_cleanup(void);
bool cuda_is_addr_valid(const void *addr, uint64_t *device, uint64_t *flags);
int cuda_host_register(void *ptr, size_t size);
int cuda_host_unregister(void *ptr);
int cuda_dev_register(const void *addr, size_t size, uint64_t *handle);
int cuda_dev_unregister(uint64_t handle);
int cuda_dev_reg_copy_to_hmem(uint64_t handle, void *dest, const void *src,
			      size_t size);
int cuda_dev_reg_copy_from_hmem(uint64_t handle, void *dest, const void *src,
				size_t size);
int cuda_get_handle(void *dev_buf, size_t size, void **handle);
int cuda_open_handle(void **handle, size_t size, uint64_t device,
		     void **ipc_ptr);
int cuda_close_handle(void *ipc_ptr, void **handle);
int cuda_get_base_addr(const void *ptr, size_t len, void **base, size_t *size);

bool cuda_is_ipc_enabled(void);
int cuda_get_ipc_handle_size(size_t *size);
bool cuda_is_gdrcopy_enabled(void);
int cuda_dev_alloc(uint64_t device, uint64_t size, uint64_t alignment,
		   uint64_t flags, void **addr, int *fd, uint64_t *offset);
int cuda_dev_import(uint64_t device, void *host_addr, uint64_t size, int fd,
		    uint64_t flags, void **dev_addr);
int cuda_dev_unimport(uint64_t device, void *host_addr);
void cuda_dev_free(uint64_t device, void *addr);
bool cuda_is_dmabuf_supported(void);
bool cuda_is_dmabuf_requested(void);
int cuda_get_dmabuf_fd(const void *addr, uint64_t size, int *fd,
		       uint64_t *offset);
int cuda_put_dmabuf_fd(int fd);

void cuda_gdrcopy_to_dev(uint64_t handle, void *dev,
			 const void *host, size_t size);
void cuda_gdrcopy_from_dev(uint64_t handle, void *host,
			   const void *dev, size_t size);
int cuda_gdrcopy_hmem_init(void);
int cuda_gdrcopy_hmem_cleanup(void);
int cuda_gdrcopy_dev_register(const void *buf, size_t len, uint64_t *handle);
int cuda_gdrcopy_dev_unregister(uint64_t handle);
int cuda_set_sync_memops(void *ptr);

int musa_copy_to_dev(uint64_t device, void *dev, const void *host, size_t size);
int musa_copy_from_dev(uint64_t device, void *host, const void *dev, size_t size);
int musa_hmem_init(void);
int musa_hmem_cleanup(void);
bool musa_is_addr_valid(const void *addr, uint64_t *device, uint64_t *flags);
int musa_host_register(void *ptr, size_t size);
int musa_host_unregister(void *ptr);
int musa_get_base_addr(const void *ptr, size_t len, void **base, size_t *size);
int musa_get_dmabuf_fd(const void *addr, uint64_t len, int *fd, uint64_t *offset);
int musa_put_dmabuf_fd(int fd);
#if HAVE_MUSA
bool musa_is_ipc_enabled(void);
int musa_get_ipc_handle_size(size_t *size);
int musa_get_handle(void *base, size_t len, void **handle);
int musa_open_handle(void **handle, size_t len, uint64_t device, void **mapped);
int musa_close_handle(void *mapped, void **handle);
ssize_t musa_ipc_copy(void *ptr, size_t len, struct iovec *iov, size_t count,
		      bool read, ofi_hmem_async_event_t event);

static inline int musa_ipc_map(struct ipc_info *info, size_t len, void **mapped)
{
	if (info->offset > info->base_length ||
	    len > info->base_length - info->offset)
		return -FI_EINVAL;
	return musa_open_handle((void **) info->ipc_handle, info->base_length,
				info->device, mapped);
}
#endif
int musa_dev_alloc(uint64_t device, uint64_t size, uint64_t alignment,
		   uint64_t flags, void **addr, int *fd, uint64_t *offset);
void musa_dev_free(uint64_t device, void *addr);

/*
 * ze handle is just an fd so we need a wrapper to contain extra fields for ipc
 * copies
 * get_fd 	fd from handle_get
 * open_fd	fd from pidfd_get_fd. Needed for closing extra fd and for
 * 		opening with open_handle
 * pid_fd	fd that references a pid used to open an fd across processes
 * alloc_id	unique id of the allocation the handle was taken from. The fd
 * 		can be reused for a new allocation at the same address, so the
 * 		id is what tells a cached handle apart from a stale one
 */
struct ze_pid_handle {
	int get_fd;
	int open_fd;
	int pid_fd;
	uint64_t alloc_id;
};

int ze_hmem_copy(uint64_t device, void *dst, const void *src, size_t size);
int ze_hmem_init(void);
int ze_hmem_cleanup(void);
bool ze_hmem_is_addr_valid(const void *addr, uint64_t *device, uint64_t *flags);
int ze_hmem_get_handle(void *dev_buf, size_t size, void **handle);
void ze_set_pid_fd(void **handle, int pid_fd);
int ze_hmem_open_handle(void **handle, size_t size, uint64_t device,
			void **ipc_ptr);
int ze_hmem_close_handle(void *ipc_ptr, void **handle);
bool ze_hmem_p2p_enabled(void);
int ze_hmem_get_ipc_handle_size(size_t *size);
int ze_hmem_get_base_addr(const void *ptr, size_t len, void **base,
			  size_t *size);
int ze_hmem_get_id(const void *ptr, uint64_t *id);
int ze_hmem_host_register(void *ptr, size_t size);
int ze_hmem_host_unregister(void *ptr);
int ze_dev_register(const void *addr, size_t size, uint64_t *handle);
int ze_dev_unregister(uint64_t handle);
int ze_dev_reg_copy_to_hmem(uint64_t handle, void *dest, const void *src,
			    size_t size);
int ze_dev_reg_copy_from_hmem(uint64_t handle, void *dest, const void *src,
			      size_t size);
int ze_hmem_get_dmabuf_fd(const void *addr, uint64_t size, int *fd,
			  uint64_t *offset);
bool ze_is_dmabuf_requested(void);
int ze_dev_alloc(uint64_t device, uint64_t size, uint64_t alignment,
		 uint64_t flags, void **addr, int *fd, uint64_t *offset);
int ze_dev_import(uint64_t device, void *host_addr, uint64_t size, int fd,
		  uint64_t flags, void **dev_addr);
int ze_dev_unimport(uint64_t device, void *host_addr);
void ze_dev_free(uint64_t device, void *addr);

enum NEURON_OP {
	NRT_TENSOR_ALLOCATE = 0,
	NRT_TENSOR_FREE,
	NRT_TENSOR_GET_VA,
	NRT_TENSOR_READ,
	NRT_TENSOR_WRITE,
	NRT_MEMCPY_TO_DEVICE,
	NRT_GET_DMABUF_FD,
	NRT_GET_TOTAL_NC_COUNT,
	NRT_INIT,
	NRT_NEURON_OP_NUMBER_MAX
};

int neuron_copy_to_dev(uint64_t device, void *dev, const void *host, size_t size);
int neuron_copy_from_dev(uint64_t device, void *host, const void *dev, size_t size);
int neuron_host_register(void *ptr, size_t size);
int neuron_host_unregister(void *ptr);
int neuron_hmem_init(void);
int neuron_hmem_cleanup(void);
void *neuron_alloc(void **handle, size_t size);
void neuron_free(void **handle);
int neuron_get_dmabuf_fd(const void *addr, uint64_t size, int *fd,
			 uint64_t *offset);
int neuron_put_dmabuf_fd(int fd);
bool neuron_is_dmabuf_requested(void);
int neuron_get_op_version(enum NEURON_OP op);

int synapseai_init(void);
int synapseai_cleanup(void);
int synapseai_copy_to_hmem(uint64_t device, void *dest, const void *src,
                           size_t size);
int synapseai_copy_from_hmem(uint64_t device, void *dest, const void *src,
                             size_t size);
int synapseai_get_dmabuf_fd(const void *addr, uint64_t size, int *fd,
			    uint64_t *offset);
bool synapseai_is_addr_valid(const void *addr, uint64_t *device,
                             uint64_t *flags);
int synapseai_host_register(void *ptr, size_t size);
int synapseai_host_unregister(void *ptr);
bool synapseai_is_dmabuf_requested(void);

static inline int ofi_memcpy(uint64_t device, void *dest, const void *src,
			     size_t size)
{
	memcpy(dest, src, size);
	return FI_SUCCESS;
}

static inline int ofi_no_create_async_copy_event(uint64_t device,
		ofi_hmem_async_event_t *event)
{
	return -FI_ENOSYS;
}

static inline int ofi_no_free_async_copy_event(uint64_t device,
		ofi_hmem_async_event_t event)
{
	return -FI_ENOSYS;
}

static inline int ofi_no_async_memcpy(uint64_t device, void *dest, const void *src,
			     size_t size, ofi_hmem_async_event_t event)
{
	return -FI_ENOSYS;
}

static inline int ofi_hmem_init_noop(void)
{
	return FI_SUCCESS;
}

static inline int ofi_hmem_cleanup_noop(void)
{
	return FI_SUCCESS;
}

static inline int ofi_no_async_copy_query(ofi_hmem_async_event_t event)
{
	return -FI_ENOSYS;
}

static inline int ofi_hmem_no_get_handle(void *base_addr, size_t size,
					 void **handle)
{
	return -FI_ENOSYS;
}

static inline int ofi_hmem_no_open_handle(void **handle, size_t size,
					  uint64_t device, void **mapped_addr)
{
	return -FI_ENOSYS;
}

static inline int ofi_hmem_no_close_handle(void *mapped_addr, void **handle)
{
	return -FI_ENOSYS;
}

static inline int ofi_hmem_no_get_ipc_handle_size(size_t *size)
{
	return -FI_ENOSYS;
}

static inline int ofi_hmem_host_register_noop(void *addr, size_t size)
{
	return FI_SUCCESS;
}

static inline int ofi_hmem_host_unregister_noop(void *addr)
{
	return FI_SUCCESS;
}

static inline int
ofi_hmem_no_base_addr(const void *addr, size_t len, void **base_addr,
		      size_t *base_length)
{
	return -FI_ENOSYS;
}

static inline bool ofi_hmem_no_is_ipc_enabled(void)
{
	return false;
}

static inline int ofi_hmem_no_dev_alloc(uint64_t device, uint64_t size,
					uint64_t alignment, uint64_t flags,
					void **addr, int *fd, uint64_t *offset)
{
	return -FI_ENOSYS;
}

static inline int ofi_hmem_no_dev_import(uint64_t device, void *host_addr,
					 uint64_t size, int fd, uint64_t flags,
					 void **dev_addr)
{
	return -FI_ENOSYS;
}

static inline int ofi_hmem_no_dev_unimport(uint64_t device, void *host_addr)
{
	return -FI_ENOSYS;
}

static inline void ofi_hmem_no_dev_free(uint64_t device, void *addr)
{
}

static inline int ofi_hmem_no_get_dmabuf_fd(const void *addr, uint64_t size,
					    int *fd, uint64_t *offset)
{
	return -FI_ENOSYS;
}

static inline int ofi_hmem_no_put_dmabuf_fd(int fd)
{
	return -FI_ENOSYS;
}

static inline bool ofi_hmem_p2p_disabled(void)
{
	return ofi_hmem_disable_p2p;
}

static inline bool ofi_hmem_async_copy_enabled(enum fi_hmem_iface iface)
{
	return hmem_ops[iface].async_copy_enabled;
}

void ofi_hmem_set_async_copy_enabled(void);

int ofi_create_async_copy_event(enum fi_hmem_iface iface, uint64_t device,
				ofi_hmem_async_event_t *event);

int ofi_free_async_copy_event(enum fi_hmem_iface iface, uint64_t device,
			      ofi_hmem_async_event_t event);

ssize_t ofi_async_copy_from_hmem_iov(void *dest, size_t size,
				enum fi_hmem_iface hmem_iface, uint64_t device,
				const struct iovec *hmem_iov,
				size_t hmem_iov_count, uint64_t hmem_iov_offset,
				ofi_hmem_async_event_t event);

ssize_t ofi_async_copy_to_hmem_iov(enum fi_hmem_iface hmem_iface, uint64_t device,
				const struct iovec *hmem_iov,
				size_t hmem_iov_count, uint64_t hmem_iov_offset,
				const void *src, size_t size,
				ofi_hmem_async_event_t event);

int ofi_async_copy_query(enum fi_hmem_iface iface,
			 ofi_hmem_async_event_t event);

ssize_t ofi_copy_from_hmem_iov(void *dest, size_t size,
			       enum fi_hmem_iface hmem_iface, uint64_t device,
			       const struct iovec *hmem_iov,
			       size_t hmem_iov_count, uint64_t hmem_iov_offset);

ssize_t ofi_copy_to_hmem_iov(enum fi_hmem_iface hmem_iface, uint64_t device,
			     const struct iovec *hmem_iov,
			     size_t hmem_iov_count, uint64_t hmem_iov_offset,
			     const void *src, size_t size);

ssize_t ofi_dev_reg_copy_from_hmem_iov(void *dest, size_t size,
				       enum fi_hmem_iface hmem_iface, uint64_t handle,
				       const struct iovec *hmem_iov,
				       size_t hmem_iov_count, uint64_t hmem_iov_offset);

ssize_t ofi_dev_reg_copy_to_hmem_iov(enum fi_hmem_iface hmem_iface, uint64_t handle,
				     const struct iovec *hmem_iov,
				     size_t hmem_iov_count, uint64_t hmem_iov_offset,
				     const void *src, size_t size);

static inline int ofi_copy_to_hmem(enum fi_hmem_iface iface, uint64_t device,
				   void *dest, const void *src, size_t size)
{
	return hmem_ops[iface].copy_to_hmem(device, dest, src, size);
}

static inline int ofi_copy_from_hmem(enum fi_hmem_iface iface, uint64_t device,
				     void *dest, const void *src, size_t size)
{
	return hmem_ops[iface].copy_from_hmem(device, dest, src, size);
}

ssize_t ofi_copy_from_mr_iov(void *dest, size_t size, struct ofi_mr **mr,
			     const struct iovec *iov, size_t iov_count,
			     uint64_t iov_offset);
ssize_t ofi_copy_to_mr_iov(struct ofi_mr **mr, const struct iovec *iov,
			   size_t iov_count, uint64_t iov_offset,
			   const void *src, size_t size);
ssize_t ofi_copy_mr_iov(struct ofi_mr **mr, const struct iovec *iov,
			size_t iov_count, size_t offset, void *buf,
			size_t size, int dir);

int ofi_hmem_get_handle(enum fi_hmem_iface iface, void *base_addr,
			size_t size, void **handle);
int ofi_hmem_open_handle(enum fi_hmem_iface iface, void **handle,
			 size_t size, uint64_t device, void **mapped_addr);
int ofi_hmem_close_handle(enum fi_hmem_iface iface, void *mapped_addr,
			  void **handle);
int ofi_hmem_get_base_addr(enum fi_hmem_iface iface, const void *addr,
			   size_t len, void **base_addr, size_t *base_length);
bool ofi_hmem_is_initialized(enum fi_hmem_iface iface);

void ofi_hmem_init(void);
void ofi_hmem_cleanup(void);
enum fi_hmem_iface ofi_get_hmem_iface(const void *addr, uint64_t *device,
				      uint64_t *flags);
int ofi_hmem_host_register(void *addr, size_t size);
int ofi_hmem_host_unregister(void *addr);
bool ofi_hmem_is_ipc_enabled(enum fi_hmem_iface iface);
size_t ofi_hmem_get_ipc_handle_size(enum fi_hmem_iface iface);
bool ofi_hmem_any_ipc_enabled(void);
int ofi_hmem_dev_register(enum fi_hmem_iface iface, const void *addr,
			  size_t size, uint64_t *handle);
int ofi_hmem_dev_unregister(enum fi_hmem_iface iface, uint64_t handle);
int ofi_hmem_dev_reg_copy_to_hmem(enum fi_hmem_iface iface, uint64_t handle,
				  void *dest, const void *src, size_t size);
int ofi_hmem_dev_reg_copy_from_hmem(enum fi_hmem_iface iface, uint64_t handle,
				    void *dest, const void *src, size_t size);
int ofi_hmem_get_dmabuf_fd(enum fi_hmem_iface, const void *addr, uint64_t size,
			   int *fd, uint64_t *offset);
int ofi_hmem_put_dmabuf_fd(enum fi_hmem_iface iface, int fd);
int ofi_hmem_dev_alloc(enum fi_hmem_iface iface, uint64_t device,
		       uint64_t size, uint64_t alignment, uint64_t flags,
		       void **addr, int *fd, uint64_t *offset);
int ofi_hmem_dev_import(enum fi_hmem_iface iface, uint64_t device,
			void *host_addr, uint64_t size, int fd, uint64_t flags,
			void **dev_addr);
int ofi_hmem_dev_unimport(enum fi_hmem_iface iface, uint64_t device,
			  void *host_addr);
void ofi_hmem_dev_free(enum fi_hmem_iface iface, uint64_t device, void *addr);
bool ofi_hmem_is_dmabuf_env_var_enabled(enum fi_hmem_iface iface);
#endif /* _OFI_HMEM_H_ */
