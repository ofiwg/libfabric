/*
 * Copyright (c) 2026 MThreads.
 *
 * This software is available to you under the BSD license below:
 *
 *     Redistribution and use in source and binary forms, with or without
 *     modification, are permitted provided that the following conditions are
 *     met:
 *
 *      - Redistributions of source code must retain the above copyright
 *        notice, this list of conditions and the following disclaimer.
 *
 *      - Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimer in the
 *        documentation and/or other materials provided with the distribution.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
 * THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#if HAVE_CONFIG_H
#include <config.h>
#endif

#include "ofi.h"
#include "ofi_hmem.h"
#include "ofi_mr.h"

struct ofi_mem_monitor *default_musa_monitor;

#if HAVE_MUSA

#include <dlfcn.h>
#include <stdio.h>
#include <musa.h>
#include <musa_runtime.h>

#ifndef MUSA_LIBDIR
#define MUSA_LIBDIR ""
#endif

struct musa_ops {
	musaError_t (*get_device_count)(int *count);
	musaError_t (*set_device)(int device);
	musaError_t (*pointer_get_attributes)(
		struct musaPointerAttributes *attr, const void *ptr);
	musaError_t (*memcpy)(void *dst, const void *src, size_t size,
			      enum musaMemcpyKind kind);
	musaError_t (*malloc)(void **ptr, size_t size);
	musaError_t (*free)(void *ptr);
	musaError_t (*malloc_host)(void **ptr, size_t size);
	musaError_t (*free_host)(void *ptr);
	musaError_t (*host_register)(void *ptr, size_t size, unsigned int flags);
	musaError_t (*host_unregister)(void *ptr);
	const char *(*get_error_string)(musaError_t error);
	MUresult (*mem_get_address_range)(MUdeviceptr *base, size_t *size,
					  MUdeviceptr ptr);
	__typeof__(&muPointerGetAttribute) pointer_attr;
	__typeof__(&musaIpcGetMemHandle) ipc_get;
	__typeof__(&musaIpcOpenMemHandle) ipc_open;
	__typeof__(&musaIpcCloseMemHandle) ipc_close;
	__typeof__(&musaGetDevice) get_device;
	__typeof__(&musaStreamCreateWithFlags) stream_create;
	__typeof__(&musaStreamDestroy) stream_destroy;
	__typeof__(&musaStreamQuery) stream_query;
	__typeof__(&musaStreamSynchronize) stream_sync;
	__typeof__(&musaMemcpyAsync) copy_async;
#if HAVE_DECL_MUMEMGETHANDLEFORADDRESSRANGE
	__typeof__(&muMemGetHandleForAddressRange) export_fd;
#endif
};

struct musa_state {
	bool initialized;
	bool ipc;
	int device_count;
#if ENABLE_MUSA_DLOPEN
	void *runtime_handle;
	void *driver_handle;
#endif
};

#if ENABLE_MUSA_DLOPEN
static struct musa_ops musa_ops;
#else
#pragma weak muPointerGetAttribute
#pragma weak musaIpcGetMemHandle
#pragma weak musaIpcOpenMemHandle
#pragma weak musaIpcCloseMemHandle
#pragma weak musaGetDevice
#pragma weak musaStreamCreateWithFlags
#pragma weak musaStreamDestroy
#pragma weak musaStreamQuery
#pragma weak musaStreamSynchronize
#pragma weak musaMemcpyAsync
#if HAVE_DECL_MUMEMGETHANDLEFORADDRESSRANGE
/* A newer SDK may be used with a driver that predates DMA-BUF export. */
#pragma weak muMemGetHandleForAddressRange
#endif
static struct musa_ops musa_ops = {
	.get_device_count = musaGetDeviceCount,
	.set_device = musaSetDevice,
	.pointer_get_attributes = musaPointerGetAttributes,
	.memcpy = musaMemcpy,
	.malloc = musaMalloc,
	.free = musaFree,
	.malloc_host = musaMallocHost,
	.free_host = musaFreeHost,
	.host_register = musaHostRegister,
	.host_unregister = musaHostUnregister,
	.get_error_string = musaGetErrorString,
	.mem_get_address_range = muMemGetAddressRange,
	.pointer_attr = muPointerGetAttribute,
	.ipc_get = musaIpcGetMemHandle,
	.ipc_open = musaIpcOpenMemHandle,
	.ipc_close = musaIpcCloseMemHandle,
	.get_device = musaGetDevice,
	.stream_create = musaStreamCreateWithFlags,
	.stream_destroy = musaStreamDestroy,
	.stream_query = musaStreamQuery,
	.stream_sync = musaStreamSynchronize,
	.copy_async = musaMemcpyAsync,
#if HAVE_DECL_MUMEMGETHANDLEFORADDRESSRANGE
	.export_fd = muMemGetHandleForAddressRange,
#endif
};
#endif

static struct musa_state musa_state;

static int musa_error_to_fi(musaError_t error)
{
	switch (error) {
	case musaSuccess:
		return FI_SUCCESS;
	case musaErrorMemoryAllocation:
		return -FI_ENOMEM;
	case musaErrorAlreadyMapped:
		return -FI_EALREADY;
	case musaErrorInvalidValue:
	case musaErrorInvalidDevice:
		return -FI_EINVAL;
	default:
		return -FI_EIO;
	}
}

static const char *musa_error_string(musaError_t error)
{
	if (musa_ops.get_error_string)
		return musa_ops.get_error_string(error);
	return "unknown MUSA error";
}

#if ENABLE_MUSA_DLOPEN
static int musa_load_symbol(void *handle, const char *name, void *symbol)
{
	void *value = dlsym(handle, name);

	if (!value) {
		FI_WARN(&core_prov, FI_LOG_CORE,
			"Failed to find MUSA symbol %s\n", name);
		return -FI_ENOSYS;
	}

	*(void **) symbol = value;
	return FI_SUCCESS;
}

static void *musa_open_library(const char *name)
{
	char path[4096];
	int path_len;
	void *handle;

	if (!MUSA_LIBDIR[0])
		return dlopen(name, RTLD_NOW | RTLD_LOCAL);

	path_len = snprintf(path, sizeof(path), "%s/%s", MUSA_LIBDIR, name);
	if (path_len < 0 || path_len >= (int) sizeof(path))
		return NULL;

	handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
	if (handle)
		return handle;

	/* The library may not live in the SDK directory. The driver library
	 * (libmusa.so.1) is typically installed in the system loader path
	 * while the SDK directory only ships runtime and stub libraries.
	 * Fall back to the default search path. */
	FI_INFO(&core_prov, FI_LOG_CORE,
		"Failed to dlopen %s, falling back to default search path\n",
		path);
	return dlopen(name, RTLD_NOW | RTLD_LOCAL);
}

static int musa_hmem_dl_init(void)
{
	int ret;

	musa_state.runtime_handle = musa_open_library("libmusart.so");
	if (!musa_state.runtime_handle)
		goto err;

	musa_state.driver_handle = musa_open_library("libmusa.so.1");
	if (!musa_state.driver_handle)
		goto err;

#define MUSA_RUNTIME_SYMBOL(field, name) \
	do { \
		ret = musa_load_symbol(musa_state.runtime_handle, #name, \
				       (void *) &musa_ops.field); \
		if (ret) \
			goto err; \
	} while (0)

	MUSA_RUNTIME_SYMBOL(get_device_count, musaGetDeviceCount);
	MUSA_RUNTIME_SYMBOL(set_device, musaSetDevice);
	MUSA_RUNTIME_SYMBOL(pointer_get_attributes, musaPointerGetAttributes);
	MUSA_RUNTIME_SYMBOL(memcpy, musaMemcpy);
	MUSA_RUNTIME_SYMBOL(malloc, musaMalloc);
	MUSA_RUNTIME_SYMBOL(free, musaFree);
	MUSA_RUNTIME_SYMBOL(malloc_host, musaMallocHost);
	MUSA_RUNTIME_SYMBOL(free_host, musaFreeHost);
	MUSA_RUNTIME_SYMBOL(host_register, musaHostRegister);
	MUSA_RUNTIME_SYMBOL(host_unregister, musaHostUnregister);
	MUSA_RUNTIME_SYMBOL(get_error_string, musaGetErrorString);

#undef MUSA_RUNTIME_SYMBOL

	musa_ops.ipc_get = dlsym(musa_state.runtime_handle, "musaIpcGetMemHandle");
	musa_ops.ipc_open = dlsym(musa_state.runtime_handle, "musaIpcOpenMemHandle");
	musa_ops.ipc_close = dlsym(musa_state.runtime_handle, "musaIpcCloseMemHandle");
	musa_ops.get_device = dlsym(musa_state.runtime_handle, "musaGetDevice");
	musa_ops.stream_create = dlsym(musa_state.runtime_handle, "musaStreamCreateWithFlags");
	musa_ops.stream_destroy = dlsym(musa_state.runtime_handle, "musaStreamDestroy");
	musa_ops.stream_query = dlsym(musa_state.runtime_handle, "musaStreamQuery");
	musa_ops.stream_sync = dlsym(musa_state.runtime_handle, "musaStreamSynchronize");
	musa_ops.copy_async = dlsym(musa_state.runtime_handle, "musaMemcpyAsync");

	ret = musa_load_symbol(musa_state.driver_handle,
			       "muMemGetAddressRange_v2",
			       (void *) &musa_ops.mem_get_address_range);
	if (ret)
		ret = musa_load_symbol(musa_state.driver_handle,
				       "muMemGetAddressRange",
				       (void *) &musa_ops.mem_get_address_range);
	if (ret)
		goto err;

	musa_ops.pointer_attr = dlsym(musa_state.driver_handle,
				      "muPointerGetAttribute");
#if HAVE_DECL_MUMEMGETHANDLEFORADDRESSRANGE
	/* Older drivers still support copies and peer memory. */
	musa_ops.export_fd = dlsym(musa_state.driver_handle,
				   "muMemGetHandleForAddressRange");
#endif
	return FI_SUCCESS;

err:
	if (musa_state.driver_handle)
		dlclose(musa_state.driver_handle);
	if (musa_state.runtime_handle)
		dlclose(musa_state.runtime_handle);
	musa_state.driver_handle = NULL;
	musa_state.runtime_handle = NULL;
	return -FI_ENOSYS;
}

static void musa_hmem_dl_cleanup(void)
{
	if (musa_state.driver_handle)
		dlclose(musa_state.driver_handle);
	if (musa_state.runtime_handle)
		dlclose(musa_state.runtime_handle);
	musa_state.driver_handle = NULL;
	musa_state.runtime_handle = NULL;
	memset(&musa_ops, 0, sizeof(musa_ops));
}
#else
static int musa_hmem_dl_init(void)
{
	return FI_SUCCESS;
}

static void musa_hmem_dl_cleanup(void)
{
}
#endif

static int musa_subscribe(struct ofi_mem_monitor *monitor, const void *addr,
			  size_t len, union ofi_mr_hmem_info *info)
{
	info->musa_id = 0;
	if (musa_ops.pointer_attr(&info->musa_id, MU_POINTER_ATTRIBUTE_BUFFER_ID,
				  (MUdeviceptr) addr) != MUSA_SUCCESS ||
	    !info->musa_id)
		return -FI_ENOSYS;
	return FI_SUCCESS;
}

static bool musa_valid(struct ofi_mem_monitor *monitor,
		       const struct ofi_mr_info *info, struct ofi_mr_entry *entry)
{
	union ofi_mr_hmem_info current;

	return entry->info.iface == FI_HMEM_MUSA &&
	       entry->info.device == info->device &&
	       !musa_subscribe(monitor, info->iov.iov_base, info->iov.iov_len,
			       &current) &&
	       current.musa_id == entry->hmem_info.musa_id;
}

static struct ofi_mem_monitor musa_monitor = {
	.iface = FI_HMEM_MUSA,
	.name = "musa",
	.start = ofi_monitor_start_no_op,
	.stop = ofi_monitor_stop_no_op,
	.subscribe = musa_subscribe,
	.unsubscribe = ofi_monitor_unsubscribe_no_op,
	.valid = musa_valid,
};

/* One stream per outstanding copy, including all its IOV segments. */
static struct musa_event {
	musaStream_t stream;
	int device;
	bool busy;
	bool pending;
} musa_events[16];
static pthread_mutex_t musa_event_lock = PTHREAD_MUTEX_INITIALIZER;

struct musa_ipc_mapping {
	void *base;
	size_t size;
	struct musa_ipc_mapping *next;
};

static struct musa_ipc_mapping *musa_ipc_mappings;
static pthread_mutex_t musa_ipc_mapping_lock = PTHREAD_MUTEX_INITIALIZER;

static bool musa_ipc_mapping_contains(const void *addr, size_t len)
{
	struct musa_ipc_mapping *mapping;
	uintptr_t addr_value = (uintptr_t) addr;
	bool found = false;

	pthread_mutex_lock(&musa_ipc_mapping_lock);
	for (mapping = musa_ipc_mappings; mapping; mapping = mapping->next) {
		uintptr_t base_value = (uintptr_t) mapping->base;
		size_t offset;

		if (addr_value < base_value)
			continue;
		offset = addr_value - base_value;
		if (offset <= mapping->size &&
		    len <= mapping->size - offset) {
			found = true;
			break;
		}
	}
	pthread_mutex_unlock(&musa_ipc_mapping_lock);
	return found;
}

static int musa_ipc_mapping_add(void *base, size_t size)
{
	struct musa_ipc_mapping *mapping;

	mapping = calloc(1, sizeof(*mapping));
	if (!mapping)
		return -FI_ENOMEM;
	mapping->base = base;
	mapping->size = size;
	pthread_mutex_lock(&musa_ipc_mapping_lock);
	mapping->next = musa_ipc_mappings;
	musa_ipc_mappings = mapping;
	pthread_mutex_unlock(&musa_ipc_mapping_lock);
	return FI_SUCCESS;
}

static void musa_ipc_mapping_remove(void *base)
{
	struct musa_ipc_mapping **prev;
	struct musa_ipc_mapping *mapping;

	pthread_mutex_lock(&musa_ipc_mapping_lock);
	for (prev = &musa_ipc_mappings; *prev; prev = &(*prev)->next) {
		if ((*prev)->base != base)
			continue;
		mapping = *prev;
		*prev = mapping->next;
		free(mapping);
		break;
	}
	pthread_mutex_unlock(&musa_ipc_mapping_lock);
}

static int musa_event_create(uint64_t device, ofi_hmem_async_event_t *event)
{
	struct musa_event *slot;
	int local, ret = -FI_EAGAIN;
	size_t i;

	/* IPC device numbers are relative to the exporting process. */
	if (musa_ops.get_device(&local) != musaSuccess)
		return -FI_EIO;
	pthread_mutex_lock(&musa_event_lock);
	for (i = 0; i < ARRAY_SIZE(musa_events); i++) {
		slot = &musa_events[i];
		if (slot->busy || (slot->stream && slot->device != local))
			continue;
		if (!slot->stream &&
		    musa_ops.stream_create(&slot->stream, musaStreamNonBlocking)
			    != musaSuccess)
			break;
		slot->device = local;
		slot->busy = true;
		*event = slot;
		ret = FI_SUCCESS;
		break;
	}
	pthread_mutex_unlock(&musa_event_lock);
	return ret;
}

static int musa_async_copy(uint64_t device, void *dst, const void *src,
			   size_t size, ofi_hmem_async_event_t event)
{
	struct musa_event *slot = event;
	musaError_t error;

	error = musa_ops.copy_async(dst, src, size, musaMemcpyDefault, slot->stream);
	if (error == musaSuccess)
		slot->pending = true;
	return musa_error_to_fi(error);
}

static int musa_event_query(ofi_hmem_async_event_t event)
{
	struct musa_event *slot = event;
	musaError_t error = musa_ops.stream_query(slot->stream);

	if (error == musaErrorNotReady)
		return -FI_EBUSY;
	if (error == musaSuccess)
		slot->pending = false;
	return musa_error_to_fi(error);
}

static int musa_event_free(uint64_t device, ofi_hmem_async_event_t event)
{
	struct musa_event *slot = event;
	musaError_t error = musaSuccess;

	/* A later IOV may have failed after earlier segments were queued. */
	if (slot->pending) {
		error = musa_ops.stream_sync(slot->stream);
		slot->pending = false;
	}
	pthread_mutex_lock(&musa_event_lock);
	slot->busy = false;
	pthread_mutex_unlock(&musa_event_lock);
	return musa_error_to_fi(error);
}

int musa_hmem_init(void)
{
	musaError_t error;
	struct ofi_hmem_ops *ops = &hmem_ops[FI_HMEM_MUSA];
	int cache = 0, ipc = 0, async = 0;
	int device_count;
	int ret;

	if (musa_state.initialized)
		return FI_SUCCESS;

	ret = musa_hmem_dl_init();
	if (ret)
		return ret;

	error = musa_ops.get_device_count(&device_count);
	if (error != musaSuccess) {
		FI_INFO(&core_prov, FI_LOG_CORE,
			"MUSA runtime is unavailable: %s\n",
			musa_error_string(error));
		musa_hmem_dl_cleanup();
		return musa_error_to_fi(error);
	}

	if (device_count <= 0) {
		musa_hmem_dl_cleanup();
		return -FI_ENODEV;
	}

	musa_state.device_count = device_count;
	musa_state.initialized = true;
	fi_param_define(NULL, "hmem_musa_enable_ipc", FI_PARAM_BOOL,
			"Enable MUSA IPC for SHM and SM2 (default: no)");
	fi_param_get_bool(NULL, "hmem_musa_enable_ipc", &ipc);
	musa_state.ipc = ipc && musa_ops.ipc_get && musa_ops.ipc_open &&
			 musa_ops.ipc_close;
	fi_param_define(NULL, "hmem_musa_enable_async_copy", FI_PARAM_BOOL,
			"Enable asynchronous MUSA IPC copies in shm (default: no)");
	fi_param_get_bool(NULL, "hmem_musa_enable_async_copy", &async);
	if (async && musa_state.ipc && musa_ops.get_device &&
	    musa_ops.stream_create && musa_ops.stream_destroy &&
	    musa_ops.stream_query && musa_ops.stream_sync && musa_ops.copy_async) {
		ops->create_async_copy_event = musa_event_create;
		ops->free_async_copy_event = musa_event_free;
		ops->async_copy_to_hmem = musa_async_copy;
		ops->async_copy_from_hmem = musa_async_copy;
		ops->async_copy_query = musa_event_query;
		ops->async_copy_enabled = true;
	}
	/* A buffer ID detects reuse on lookup, not revocation at free time. */
	fi_param_define(NULL, "mr_musa_cache_monitor_enabled", FI_PARAM_BOOL,
			"Cache local-only MUSA registrations using allocation IDs (default: no)");
	fi_param_get_bool(NULL, "mr_musa_cache_monitor_enabled", &cache);
	if (cache && musa_ops.pointer_attr) {
		ofi_monitor_init(&musa_monitor);
		default_musa_monitor = &musa_monitor;
	}
	return FI_SUCCESS;
}

int musa_hmem_cleanup(void)
{
	size_t i;
	struct musa_ipc_mapping *mapping;

	hmem_ops[FI_HMEM_MUSA].async_copy_enabled = false;
	for (i = 0; i < ARRAY_SIZE(musa_events); i++) {
		if (musa_events[i].stream)
			musa_ops.stream_destroy(musa_events[i].stream);
	}
	memset(musa_events, 0, sizeof(musa_events));
	while (musa_ipc_mappings) {
		mapping = musa_ipc_mappings;
		musa_ipc_mappings = mapping->next;
		free(mapping);
	}
	if (default_musa_monitor) {
		ofi_monitor_cleanup(default_musa_monitor);
		default_musa_monitor = NULL;
	}
	musa_state.initialized = false;
	musa_state.ipc = false;
	musa_state.device_count = 0;
	musa_hmem_dl_cleanup();
	return FI_SUCCESS;
}

bool musa_is_addr_valid(const void *addr, uint64_t *device, uint64_t *flags)
{
	struct musaPointerAttributes attr;
	musaError_t error;

	if (!musa_state.initialized || !addr)
		return false;

	error = musa_ops.pointer_get_attributes(&attr, addr);
	if (error != musaSuccess)
		return false;

	if (attr.type != musaMemoryTypeDevice &&
	    attr.type != musaMemoryTypeManaged)
		return false;

	if (attr.device < 0 || attr.device >= musa_state.device_count)
		return false;

	if (device)
		*device = (uint64_t) attr.device;
	if (flags)
		*flags = attr.type == musaMemoryTypeDevice ?
			FI_HMEM_DEVICE_ONLY : 0;

	return true;
}

static int musa_validate_device_pointer(const void *addr, uint64_t *device)
{
	if (musa_is_addr_valid(addr, device, NULL))
		return FI_SUCCESS;
	return -FI_EFAULT;
}

static int musa_query_base_addr(const void *ptr, void **base, size_t *size)
{
	MUdeviceptr musa_base;
	MUresult result;

	if (!musa_state.initialized)
		return -FI_ENOSYS;
	if (!base || !size)
		return -FI_EINVAL;
	if (musa_validate_device_pointer(ptr, NULL))
		return -FI_EFAULT;

	result = musa_ops.mem_get_address_range(&musa_base, size,
						(MUdeviceptr) ptr);
	if (result == MUSA_SUCCESS) {
		*base = (void *) (uintptr_t) musa_base;
		return FI_SUCCESS;
	}

	if (result == MUSA_ERROR_INVALID_VALUE)
		return -FI_EFAULT;
	return -FI_EIO;
}

static int musa_validate_device_range(const void *addr, size_t len,
				      uint64_t *device)
{
	void *base;
	size_t allocation_size;
	uintptr_t addr_value;
	uintptr_t base_value;
	size_t offset;
	int ret;

	ret = musa_validate_device_pointer(addr, device);
	if (ret || !len)
		return ret;

	ret = musa_query_base_addr(addr, &base, &allocation_size);
	if (ret)
		return ret;

	addr_value = (uintptr_t) addr;
	base_value = (uintptr_t) base;
	if (addr_value < base_value)
		return -FI_EFAULT;
	offset = addr_value - base_value;
	if (offset > allocation_size || len > allocation_size - offset)
		return -FI_EFAULT;

	return FI_SUCCESS;
}

int musa_copy_to_dev(uint64_t device, void *dev, const void *host, size_t size)
{
	musaError_t error;
	uint64_t detected_device;
	int ret;

	ret = musa_validate_device_range(dev, size, &detected_device);
	if (ret)
		return ret;
	if (device != detected_device &&
	    !musa_ipc_mapping_contains(dev, size))
		return -FI_EINVAL;
	error = musa_ops.memcpy(dev, host, size, musaMemcpyHostToDevice);
	if (error == musaSuccess)
		return FI_SUCCESS;

	FI_WARN(&core_prov, FI_LOG_CORE,
		"Failed to perform musaMemcpy H2D: %s\n",
		musa_error_string(error));
	return musa_error_to_fi(error);
}

int musa_copy_from_dev(uint64_t device, void *host, const void *dev, size_t size)
{
	musaError_t error;
	uint64_t detected_device;
	int ret;

	ret = musa_validate_device_range(dev, size, &detected_device);
	if (ret)
		return ret;
	if (device != detected_device &&
	    !musa_ipc_mapping_contains(dev, size))
		return -FI_EINVAL;
	error = musa_ops.memcpy(host, dev, size, musaMemcpyDeviceToHost);
	if (error == musaSuccess)
		return FI_SUCCESS;

	FI_WARN(&core_prov, FI_LOG_CORE,
		"Failed to perform musaMemcpy D2H: %s\n",
		musa_error_string(error));
	return musa_error_to_fi(error);
}

int musa_host_register(void *ptr, size_t size)
{
	musaError_t error;

	if (!musa_state.initialized)
		return -FI_ENOSYS;

	error = musa_ops.host_register(ptr, size, 0);
	if (error == musaSuccess)
		return FI_SUCCESS;

	FI_WARN(&core_prov, FI_LOG_CORE,
		"Failed to perform musaHostRegister: %s\n",
		musa_error_string(error));
	return musa_error_to_fi(error);
}

int musa_host_unregister(void *ptr)
{
	musaError_t error;

	if (!musa_state.initialized)
		return -FI_ENOSYS;

	error = musa_ops.host_unregister(ptr);
	if (error == musaSuccess)
		return FI_SUCCESS;

	FI_WARN(&core_prov, FI_LOG_CORE,
		"Failed to perform musaHostUnregister: %s\n",
		musa_error_string(error));
	return musa_error_to_fi(error);
}

int musa_get_base_addr(const void *ptr, size_t len, void **base, size_t *size)
{
	void *allocation_base;
	size_t allocation_size;
	uintptr_t ptr_value;
	uintptr_t base_value;
	size_t offset;
	int ret;

	if (!base || !size)
		return -FI_EINVAL;

	ret = musa_query_base_addr(ptr, &allocation_base, &allocation_size);
	if (ret)
		return ret;

	ptr_value = (uintptr_t) ptr;
	base_value = (uintptr_t) allocation_base;
	if (ptr_value < base_value)
		return -FI_EFAULT;
	offset = ptr_value - base_value;
	if (offset > allocation_size || len > allocation_size - offset)
		return -FI_EFAULT;

	*base = allocation_base;
	*size = allocation_size;
	return FI_SUCCESS;
}

bool musa_is_ipc_enabled(void)
{
	return musa_state.ipc && !ofi_hmem_disable_p2p;
}

int musa_get_ipc_handle_size(size_t *size)
{
	_Static_assert(sizeof(musaIpcMemHandle_t) <= MAX_MR_HANDLE_SIZE,
		       "MUSA IPC handle too large");
	*size = sizeof(musaIpcMemHandle_t);
	return FI_SUCCESS;
}

int musa_get_handle(void *base, size_t len, void **handle)
{
	if (!musa_is_ipc_enabled())
		return -FI_EOPNOTSUPP;
	return musa_error_to_fi(musa_ops.ipc_get((musaIpcMemHandle_t *) handle,
						 base));
}

int musa_open_handle(void **handle, size_t len, uint64_t device, void **mapped)
{
	musaIpcMemHandle_t ipc;
	musaError_t error;
	MUdeviceptr base;
	size_t size;
	int ret;

	if (!musa_is_ipc_enabled())
		return -FI_EOPNOTSUPP;
	memcpy(&ipc, handle, sizeof(ipc));
	error = musa_ops.ipc_open(mapped, ipc, musaIpcMemLazyEnablePeerAccess);
	if (error != musaSuccess)
		return musa_error_to_fi(error);

	if (musa_ops.mem_get_address_range(&base, &size, (MUdeviceptr) *mapped) !=
	    MUSA_SUCCESS || base != (MUdeviceptr) *mapped || len > size) {
		musa_ops.ipc_close(*mapped);
		return -FI_EFAULT;
	}
	ret = musa_ipc_mapping_add(*mapped, size);
	if (ret) {
		musa_ops.ipc_close(*mapped);
		return ret;
	}
	return FI_SUCCESS;
}

int musa_close_handle(void *mapped, void **handle)
{
	int ret;

	ret = musa_error_to_fi(musa_ops.ipc_close(mapped));
	musa_ipc_mapping_remove(mapped);
	return ret;
}

int musa_dev_alloc(uint64_t device, uint64_t size, uint64_t alignment,
		   uint64_t flags, void **addr, int *fd, uint64_t *offset)
{
	musaError_t error;

	(void) alignment;
	if (!addr)
		return -FI_EINVAL;
	if (!musa_state.initialized)
		return -FI_ENOSYS;
	if (device >= (uint64_t) musa_state.device_count)
		return -FI_EINVAL;
	if (flags & FI_XPU_ALLOC_DMABUF)
		return -FI_EOPNOTSUPP;

	if (fd)
		*fd = -1;
	if (offset)
		*offset = 0;

	error = musa_ops.set_device((int) device);
	if (error != musaSuccess)
		return musa_error_to_fi(error);

	error = musa_ops.malloc(addr, size);
	if (error == musaSuccess)
		return FI_SUCCESS;

	FI_WARN(&core_prov, FI_LOG_CORE,
		"musaMalloc failed: %s\n", musa_error_string(error));
	return musa_error_to_fi(error);
}

void musa_dev_free(uint64_t device, void *addr)
{
	(void) device;
	if (musa_state.initialized && addr)
		(void) musa_ops.free(addr);
}

int musa_get_dmabuf_fd(const void *addr, uint64_t len, int *fd, uint64_t *offset)
{
#if HAVE_DECL_MUMEMGETHANDLEFORADDRESSRANGE
	size_t size;
	void *base;
	MUresult result;
	int ret;

	if (!fd || !offset || !len || len > SIZE_MAX)
		return -FI_EINVAL;
	if (!musa_ops.export_fd)
		return -FI_ENOSYS;

	ret = musa_get_base_addr(addr, len, &base, &size);
	if (ret)
		return ret;

	result = musa_ops.export_fd(fd, (MUdeviceptr) base, size,
				    MU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
	if (result == MUSA_ERROR_INVALID_VALUE)
		return -FI_EINVAL;
	if (result != MUSA_SUCCESS)
		return result == MUSA_ERROR_NOT_SUPPORTED ? -FI_EOPNOTSUPP : -FI_EIO;

	*offset = (uintptr_t) addr - (uintptr_t) base;
	return FI_SUCCESS;
#else
	(void) addr;
	(void) len;
	(void) fd;
	(void) offset;
	return -FI_ENOSYS;
#endif
}

int musa_put_dmabuf_fd(int fd)
{
#if HAVE_DECL_MUMEMGETHANDLEFORADDRESSRANGE
	return close(fd) ? -errno : FI_SUCCESS;
#else
	(void) fd;
	return -FI_ENOSYS;
#endif
}

#else /* HAVE_MUSA */

int musa_copy_to_dev(uint64_t device, void *dev, const void *host, size_t size)
{
	(void) device;
	(void) dev;
	(void) host;
	(void) size;
	return -FI_ENOSYS;
}

int musa_copy_from_dev(uint64_t device, void *host, const void *dev, size_t size)
{
	(void) device;
	(void) host;
	(void) dev;
	(void) size;
	return -FI_ENOSYS;
}

int musa_hmem_init(void)
{
	return -FI_ENOSYS;
}

int musa_hmem_cleanup(void)
{
	return FI_SUCCESS;
}

bool musa_is_addr_valid(const void *addr, uint64_t *device, uint64_t *flags)
{
	(void) addr;
	(void) device;
	(void) flags;
	return false;
}

int musa_host_register(void *ptr, size_t size)
{
	(void) ptr;
	(void) size;
	return -FI_ENOSYS;
}

int musa_host_unregister(void *ptr)
{
	(void) ptr;
	return -FI_ENOSYS;
}

int musa_get_base_addr(const void *ptr, size_t len, void **base, size_t *size)
{
	(void) ptr;
	(void) len;
	(void) base;
	(void) size;
	return -FI_ENOSYS;
}

bool musa_is_ipc_enabled(void)
{
	return false;
}

int musa_get_ipc_handle_size(size_t *size)
{
	(void) size;
	return -FI_ENOSYS;
}

int musa_get_handle(void *base, size_t len, void **handle)
{
	(void) base;
	(void) len;
	(void) handle;
	return -FI_ENOSYS;
}

int musa_open_handle(void **handle, size_t len, uint64_t device, void **mapped)
{
	(void) handle;
	(void) len;
	(void) device;
	(void) mapped;
	return -FI_ENOSYS;
}

int musa_close_handle(void *mapped, void **handle)
{
	(void) mapped;
	(void) handle;
	return -FI_ENOSYS;
}

int musa_dev_alloc(uint64_t device, uint64_t size, uint64_t alignment,
		   uint64_t flags, void **addr, int *fd, uint64_t *offset)
{
	(void) device;
	(void) size;
	(void) alignment;
	(void) flags;
	(void) addr;
	(void) fd;
	(void) offset;
	return -FI_ENOSYS;
}

void musa_dev_free(uint64_t device, void *addr)
{
	(void) device;
	(void) addr;
}

int musa_get_dmabuf_fd(const void *addr, uint64_t len, int *fd, uint64_t *offset)
{
	(void) addr;
	(void) len;
	(void) fd;
	(void) offset;
	return -FI_ENOSYS;
}

int musa_put_dmabuf_fd(int fd)
{
	(void) fd;
	return -FI_ENOSYS;
}

#endif /* HAVE_MUSA */
