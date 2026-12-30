/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "config.h"
#include <ofi_util.h>
#include "efa.h"
#include "proto/efa_proto_mr.h"
#include "proto/efa_proto_ep.h"
#include "proto/efa_proto_ope.h"
#if HAVE_CUDA
#include <cuda.h>
#endif

/*
 * Reset every field of an efa_proto_mr instance to its initial state,
 * EXCEPT for gen. The gen counter must be preserved across
 * bufpool slot reuse so in-flight ops that captured a stale desc
 * pointer can detect invalidation via a generation mismatch.
 *
 * When adding a new field to struct efa_proto_mr extend this function
 * to initialize it here.
 */
static inline void efa_proto_mr_reset(struct efa_proto_mr *efa_proto_mr)
{
	memset(&efa_proto_mr->efa_mr, 0, sizeof(struct efa_mr));

	efa_proto_mr->inserted_to_mr_map = false;
	efa_proto_mr->needs_sync         = false;
	efa_proto_mr->has_remote_read    = false;
	efa_proto_mr->hmem_data          = NULL;
	efa_proto_mr->flags              = 0;
	efa_proto_mr->device             = 0;
	efa_proto_mr->entry              = NULL;
	efa_proto_mr->shm_mr             = NULL;

	/* gen: intentionally not reset */
}

static inline struct efa_proto_mr *efa_proto_mr_alloc(struct efa_domain *efa_domain)
{
	struct efa_proto_mr *efa_proto_mr;

	ofi_genlock_lock(&efa_domain->util_domain.lock);
	efa_proto_mr = ofi_buf_alloc(efa_domain->mr_pool);
	if (efa_proto_mr)
		ofi_atomic_inc32(&efa_domain->util_domain.ref);
	ofi_genlock_unlock(&efa_domain->util_domain.lock);
	return efa_proto_mr;

}

static inline void efa_proto_mr_free(struct efa_proto_mr *efa_proto_mr)
{
	struct efa_domain *efa_domain = efa_proto_mr->efa_mr.domain;

	ofi_genlock_lock(&efa_domain->util_domain.lock);
	ofi_atomic_dec32(&efa_domain->util_domain.ref);
	ofi_buf_free(efa_proto_mr);
	ofi_genlock_unlock(&efa_domain->util_domain.lock);
}

/*
 * Disable MR cache by default under ASAN. The memhooks monitor is
 * incompatible with ASAN, and userfaultfd may not be available on
 * all systems.
 * Can be overridden at runtime with FI_EFA_MR_CACHE_ENABLE=1.
 */
#ifdef ENABLE_ASAN
int efa_mr_cache_enable	= 0;
#else
int efa_mr_cache_enable	= 1;
#endif
size_t efa_mr_max_cached_count;
size_t efa_mr_max_cached_size;

/**
 * @brief Choose and start the memory monitor for system memory
 *
 * Without FI_MR_CACHE_MONITOR, if the default monitor cannot start, try
 * memhooks and then uffd. For example, kdreg2 cannot start if its kernel
 * module is not loaded, and memhooks cannot install if an upper layer
 * patched the memory functions without exporting a monitor, as Open MPI
 * 4.1.0 and 4.1.1 do. If no monitor starts, the domain has no MR cache, as
 * with FI_EFA_MR_CACHE_ENABLE=0.
 *
 * With FI_MR_CACHE_MONITOR, use only the default monitor, which is the one
 * it names, and fail if that monitor cannot start, so that the setting is
 * never silently ignored. FI_MR_CACHE_MONITOR=disabled means no MR cache.
 *
 * A monitor that an upper layer imported is used as is.
 *
 * kdreg2 sizes its region table from cache_params.max_cnt when it starts,
 * so set cache_params.max_cnt before calling this function. Starting a
 * monitor that is already running has no effect, so ofi_mr_cache_init()
 * can start the chosen monitor again.
 *
 * @param[out] monitor	The monitor to use, or NULL for no MR cache
 * @return 0 on success, -FI_EINVAL for an unknown FI_MR_CACHE_MONITOR value,
 *	   or -FI_ENOSYS if the named monitor is unavailable or cannot start
 */
static int efa_proto_mr_cache_select_monitor(struct ofi_mem_monitor **monitor)
{
	struct ofi_mem_monitor *candidates[] = {
		default_monitor,
		memhooks_monitor,
		uffd_monitor,
	};
	struct ofi_mem_monitor *requested = NULL;
	size_t i;
	int err = 0;

	*monitor = NULL;

	if (cache_params.monitor) {
		err = ofi_parse_mr_cache_monitor(cache_params.monitor, &requested);
		if (err == -FI_EINVAL) {
			EFA_WARN(FI_LOG_DOMAIN, "Unknown FI_MR_CACHE_MONITOR value '%s'\n",
				 cache_params.monitor);
			return err;
		}
	}

	if (!default_monitor) {
		if (err || requested) {
			EFA_WARN(FI_LOG_DOMAIN,
				 "FI_MR_CACHE_MONITOR=%s, but that memory monitor is not available\n",
				 cache_params.monitor);
			return -FI_ENOSYS;
		}
		EFA_INFO(FI_LOG_DOMAIN,
			 "No memory monitor for system memory. MR cache disabled.\n");
		return 0;
	}

	if (default_monitor != kdreg2_monitor &&
	    default_monitor != memhooks_monitor &&
	    default_monitor != uffd_monitor) {
		*monitor = default_monitor;
		return 0;
	}

	/* The util code starts and stops monitors with mm_state_lock held */
	pthread_mutex_lock(&mm_state_lock);
	for (i = 0; i < ARRAY_SIZE(candidates); i++) {
		if (i > 0 && candidates[i] == default_monitor)
			continue;

		err = candidates[i]->start(candidates[i]);
		if (!err) {
			*monitor = candidates[i];
			break;
		}

		EFA_INFO(FI_LOG_DOMAIN, "Memory monitor %s failed to start: %s\n",
			 candidates[i]->name, fi_strerror(-err));

		if (cache_params.monitor)
			break;
	}
	pthread_mutex_unlock(&mm_state_lock);

	if (*monitor == default_monitor) {
		EFA_INFO(FI_LOG_DOMAIN, "MR cache uses memory monitor %s\n",
			 default_monitor->name);
		return 0;
	}

	if (cache_params.monitor) {
		EFA_WARN(FI_LOG_DOMAIN,
			 "FI_MR_CACHE_MONITOR=%s, but memory monitor %s failed to start: %s\n",
			 cache_params.monitor, default_monitor->name,
			 fi_strerror(-err));
		return -FI_ENOSYS;
	}

	if (*monitor)
		EFA_WARN(FI_LOG_DOMAIN,
			 "Default memory monitor %s failed to start. MR cache uses memory monitor %s.\n",
			 default_monitor->name, (*monitor)->name);
	else
		EFA_WARN(FI_LOG_DOMAIN,
			 "No memory monitor could be started. MR cache disabled.\n");
	return 0;
}

/* @brief Setup the MR cache.
 *
 * This function enables the MR cache using the util MR cache code.
 *
 * @param cache		The ofi_mr_cache that is to be set up. Set to NULL
 *			if no memory monitor can be started for system
 *			memory; see efa_proto_mr_cache_select_monitor().
 * @param domain	The EFA domain where cache will be used.
 * @return 0 on success, fi_errno on failure.
 */
int efa_proto_mr_cache_open(struct ofi_mr_cache **cache, struct efa_domain *domain)
{
	struct ofi_mem_monitor *memory_monitors[OFI_HMEM_MAX] = {
		[FI_HMEM_CUDA] = cuda_monitor,
		[FI_HMEM_ROCR] = rocr_monitor,
	};
	int err;

	*cache = NULL;

	if (!efa_mr_max_cached_count)
		efa_mr_max_cached_count = domain->device->ibv_attr.max_mr *
					  EFA_MR_CACHE_LIMIT_MULT;
	if (!efa_mr_max_cached_size)
		efa_mr_max_cached_size = domain->device->ibv_attr.max_mr_size *
					 EFA_MR_CACHE_LIMIT_MULT;
	/*
	 * TODO: we're modifying a global in the util mr cache? do we need an
	 * API here instead?
	 */
	cache_params.max_cnt = efa_mr_max_cached_count;
	cache_params.max_size = efa_mr_max_cached_size;

	/*
	 * Check the limits that ofi_mr_cache_init() rejects, and allocate the
	 * cache, before starting a monitor, since nothing stops a monitor that
	 * starts here if this function fails before ofi_mr_cache_init() adds
	 * the cache to it.
	 */
	if (!cache_params.max_cnt || !cache_params.max_size) {
		EFA_WARN(FI_LOG_DOMAIN,
			 "MR cache limits must not be 0 (max_cnt: %zu max_size: %zu)\n",
			 cache_params.max_cnt, cache_params.max_size);
		return -FI_ENOSPC;
	}

	*cache = (struct ofi_mr_cache *)calloc(1, sizeof(struct ofi_mr_cache));
	if (!*cache)
		return -FI_ENOMEM;

	err = efa_proto_mr_cache_select_monitor(&memory_monitors[FI_HMEM_SYSTEM]);
	if (err || !memory_monitors[FI_HMEM_SYSTEM])
		goto free_cache;

	(*cache)->entry_data_size = sizeof(struct efa_proto_mr);
	(*cache)->add_region = efa_proto_mr_cache_entry_reg;
	(*cache)->delete_region = efa_proto_mr_cache_entry_dereg;
	err = ofi_mr_cache_init(&domain->util_domain, memory_monitors,
				*cache);
	if (err) {
		EFA_WARN_FI_ERRNO(FI_LOG_DOMAIN, "EFA MR cache init failed",
		         -err);
		goto free_cache;
	}

	EFA_INFO(FI_LOG_DOMAIN, "EFA MR cache enabled, max_cnt: %zu max_size: %zu\n",
		 cache_params.max_cnt, cache_params.max_size);
	return 0;

free_cache:
	free(*cache);
	*cache = NULL;
	return err;
}

static int efa_proto_mr_cache_close(fid_t fid)
{
	struct efa_mr *efa_mr = container_of(fid, struct efa_mr,
					       mr_fid.fid);

	/* Safe cast: efa_mr is first member of efa_proto_mr, verified by static assertion */
	ofi_mr_cache_delete(((struct efa_proto_domain *) efa_mr->domain)->cache, ((struct efa_proto_mr *) efa_mr)->entry);

	return 0;
}

static struct fi_ops efa_proto_mr_cache_ops = {
	.size = sizeof(struct fi_ops),
	.close = efa_proto_mr_cache_close,
	.bind = fi_no_bind,
	.control = fi_no_control,
	.ops_open = fi_no_ops_open,
};

#define EFA_PROTO_MR_NON_P2P_KEYGEN_MAX_RETRY (8)

/*
 * Since ibv_reg_mr() will fail for accelerator buffers when p2p is unavailable
 * (and thus isn't called), generate a proprietary internal key for
 * efa_mr->mr_fid.key. The key must be larger than UINT32_MAX to avoid potential
 * collisions with keys returned by ibv_reg_mr() for standard MR registrations.
 */
static int efa_proto_mr_non_p2p_keygen(struct efa_domain *domain, uint64_t *key)
{
	uint64_t val;

	if (efa_device_read_random(domain->device, &val, sizeof(val))) {
		EFA_WARN(FI_LOG_MR, "Failed to generate a random MR key\n");
		return -FI_EIO;
	}

	*key = (val & ~BIT_ULL(63)) | BIT_ULL(32);
	return 0;
}

static int efa_proto_mr_map_insert(struct efa_mr *efa_mr, struct fi_mr_attr *mr_attr,
				 uint64_t flags, bool gen_key)
{
	struct efa_domain *domain = efa_mr->domain;
	int i, max_tries, err;

	max_tries = gen_key ? EFA_PROTO_MR_NON_P2P_KEYGEN_MAX_RETRY : 1;
	for (i = 0; i < max_tries; i++) {
		if (gen_key) {
			err = efa_proto_mr_non_p2p_keygen(domain,
							&efa_mr->mr_fid.key);
			if (err)
				return err;
		}

		mr_attr->requested_key = efa_mr->mr_fid.key;
		ofi_genlock_lock(&domain->util_domain.lock);
		err = ofi_mr_map_insert(&domain->util_domain.mr_map, mr_attr,
					&efa_mr->mr_fid.key, &efa_mr->mr_fid,
					flags);
		ofi_genlock_unlock(&domain->util_domain.lock);
		if (err != -FI_ENOKEY)
			break;
	}

	return err;
}

#if HAVE_CUDA
static inline
int efa_proto_mr_is_cuda_memory_freed(struct efa_proto_mr *efa_proto_mr, bool *freed)
{
	int err;
	uint64_t buffer_id;

	err = ofi_cuPointerGetAttribute(&buffer_id, CU_POINTER_ATTRIBUTE_BUFFER_ID,
					(CUdeviceptr)efa_proto_mr->efa_mr.ibv_mr->addr);

	if (err == CUDA_ERROR_INVALID_VALUE) {
		/* According to CUDA document, the return code of ofi_cuPointerGetAttribute() being CUDA_ERROR_INVALID_VALUE
		 * means the efa_mr's pointer is NOT allocated by, mapped by or registered with CUDA.
		 * Because the address was registered, the only possiblity is that the memory has been freed.
		 */
		*freed = true;
		return 0;
	}

	if (!err) {
		/* Buffer ID mismatch means the original buffer was freed, and a new buffer has been
		 * allocated with the same address
		 */
		*freed = (buffer_id != efa_proto_mr->entry->hmem_info.cuda_id);
		return 0;
	}

	EFA_WARN(FI_LOG_DOMAIN, "cuPointerGetAttribute() failed with error code: %d, error message: %s\n",
		 err, ofi_cudaGetErrorString(err));
	return -FI_EINVAL;
}

/**
 * @brief update the mr_map inside util_domain with a new memory registration.
 *
 * The mr_map is in util domain is a map between MR key and MR, and has all
 * the active MR in it. This function add the information of a new MR into
 * the mr_map.
 *
 * @param	efa_proto_mr	the pointer to the efa_proto_mr object
 * @param	mr_attr		the pointer to an fi_mr_attr object.
 * @param	gen_key		whether the MR key is generated by the provider
 * @return	0 on success.
 * 		negative libfabric error code on failure.
 */
static
int efa_proto_mr_update_domain_mr_map(struct efa_proto_mr *efa_proto_mr, struct fi_mr_attr *mr_attr,
				     uint64_t flags, bool gen_key)
{
	struct fid_mr *existing_mr_fid;
	struct efa_mr *existing_mr;
	bool cuda_memory_freed;
	int err;
	struct efa_mr *efa_mr = &efa_proto_mr->efa_mr;

	err = efa_proto_mr_map_insert(efa_mr, mr_attr, flags, gen_key);
	if (!err)
		return 0;

	/* There is a special error that we can recover from, which is:
	 * 1. error code is FI_ENOKEY, which means there is already a MR in mr_map with the same key
	 * 2. that MR is for a CUDA memory region
	 * 3. that CUDA memory region has been freed.
	 *
	 * This situation can happen because the combination of the following 3 things:
	 * 1. cuda memory uses memory cache.
	 * 2. cuda memory cache's monitor is not monitoring call to cudaFree().
	 * 3. kernel released the kernel space of memory registration when cudaFree() is called on a registered cuda memory.
	 *
	 * Therefore, when application call cudaFree() on a registered CUDA memory region, the EFA kernel module
	 * device released the kernel space memory region, made the key available for reuse.
	 * However, libfabric is not aware of the incident, and kept the user space memory registration in its
	 * MR cache and MR map.
	 *
	 * After we implement cuda memhook monitor (which monitors call to cudaFree() and remove dead region from MR cache),
	 * we should NOT encounter this special situation any more. At that time, this function should be removed.
	 */
	if (err != -FI_ENOKEY) {
		/* no way we can recover from this error, return error code */
		EFA_WARN(FI_LOG_MR,
			"Unable to add MR to map. errno: %d errmsg: (%s) key: %ld buff: %p hmem_iface: %s len: %zu\n",
			err,
			fi_strerror(-err),
			efa_mr->mr_fid.key,
			mr_attr->mr_iov->iov_base,
			fi_tostr(&mr_attr->iface, FI_TYPE_HMEM_IFACE),
			mr_attr->mr_iov->iov_len);
		return err;
	}

	if (gen_key) {
		EFA_WARN(FI_LOG_MR,
			"Failed to find an unused MR key in %d retries\n",
			EFA_PROTO_MR_NON_P2P_KEYGEN_MAX_RETRY);
		return err;
	}

	existing_mr_fid = ofi_mr_map_get(&efa_mr->domain->util_domain.mr_map, efa_mr->mr_fid.key);
	assert(existing_mr_fid);
	existing_mr = container_of(existing_mr_fid, struct efa_mr, mr_fid);

	if (existing_mr->iface != FI_HMEM_CUDA) {
		/* no way we can recover from this situation, return error code */
		EFA_WARN(FI_LOG_DOMAIN, "key %ld already assigned to buffer: %p hmem_iface: %s length: %ld\n",
			 existing_mr->mr_fid.key,
			 existing_mr->ibv_mr->addr,
			 fi_tostr(&existing_mr->iface, FI_TYPE_HMEM_IFACE),
			 existing_mr->ibv_mr->length);
		return -FI_ENOKEY;
	}

	err = efa_proto_mr_is_cuda_memory_freed((struct efa_proto_mr *)existing_mr, &cuda_memory_freed);
	if (err)
		return err;

	if (!cuda_memory_freed) {
		/* The same key was assigned to two valid cuda memory region,
		 * there is no way we can recover from this situation, return error code */
		EFA_WARN(FI_LOG_DOMAIN, "key %ld has already assigned to another cuda buffer: %p length: %ld\n",
			 existing_mr->mr_fid.key,
			 existing_mr->ibv_mr->addr,
			 existing_mr->ibv_mr->length);
		return -FI_ENOKEY;
	}

	EFA_INFO(FI_LOG_DOMAIN, "key %ld has been assigned to cuda buffer: %p length: %ld, which has since been freed\n",
		 existing_mr->mr_fid.key,
		 existing_mr->ibv_mr->addr,
		 existing_mr->ibv_mr->length);

	/* this can only happen when MR cache is enabled, hence the assertion */
	{
	struct efa_proto_domain *proto_domain = (struct efa_proto_domain *) efa_mr->domain;
	assert(proto_domain->cache);
	pthread_mutex_lock(&mm_lock);
	ofi_mr_cache_notify(proto_domain->cache, existing_mr->ibv_mr->addr, existing_mr->ibv_mr->length);
	pthread_mutex_unlock(&mm_lock);

	/* due to MR cache's deferred de-registration, ofi_mr_cache_notify() only move the region to dead_region_list
	 * ofi_mr_cache_flush() will actually remove the region from cache.
	 * lru is a list of regions that are still active, so we set flush_lru to false.
	 */
	ofi_mr_cache_flush(proto_domain->cache, false /*flush_lru */);
	}

	/*
	 * When MR cache removes a MR, it will call its delete_region() call back. delete_region() calls efa_mr_dereg_impl(),
	 * which should remove the staled entry from MR map. So insert again here.
	 */
	err = efa_proto_mr_map_insert(efa_mr, mr_attr, flags, false);
	if (err) {
		EFA_WARN(FI_LOG_MR,
			"Unable to add MR to map, even though we already tried to evict staled memory registration."
			"errno: %d errmsg: (%s) key: %ld buff: %p hmem_iface: %s len: %zu\n",
			err,
			fi_strerror(-err),
			efa_mr->mr_fid.key,
			mr_attr->mr_iov->iov_base,
			fi_tostr(&mr_attr->iface, FI_TYPE_HMEM_IFACE),
			mr_attr->mr_iov->iov_len);
		return err;
	}

	return 0;
}
#else /* HAVE_CUDA */
static
int efa_proto_mr_update_domain_mr_map(struct efa_proto_mr *efa_proto_mr, struct fi_mr_attr *mr_attr,
				     uint64_t flags, bool gen_key)
{
	int err;
	struct efa_mr *efa_mr = &efa_proto_mr->efa_mr;

	err = efa_proto_mr_map_insert(efa_mr, mr_attr, flags, gen_key);
	if (err) {
		EFA_WARN(FI_LOG_MR,
			"Unable to add MR to map. errno: %d errmsg: (%s) key: %ld buff: %p hmem_iface: %s len: %zu\n",
			err,
			fi_strerror(-err),
			efa_mr->mr_fid.key,
			mr_attr->mr_iov->iov_base,
			fi_tostr(&mr_attr->iface, FI_TYPE_HMEM_IFACE),
			mr_attr->mr_iov->iov_len);
		return err;
	}

	return 0;
}

#endif /* HAVE_CUDA */

/* RDM MR deregistration implementation */
static int efa_proto_mr_dereg_impl(struct efa_proto_mr *efa_proto_mr)
{
	struct efa_domain *efa_domain;
	int ret = 0;
	int err;

	if (efa_proto_mr->shm_mr) {
		err = fi_close(&efa_proto_mr->shm_mr->fid);
		if (err) {
			EFA_WARN_FI_ERRNO(FI_LOG_MR,
				"Unable to close shm MR", -err);
			ret = err;
		}
		efa_proto_mr->shm_mr = NULL;
	}

	if (efa_proto_mr->inserted_to_mr_map) {
		efa_domain = efa_proto_mr->efa_mr.domain;
		ofi_genlock_lock(&efa_domain->util_domain.lock);
		err = ofi_mr_map_remove(&efa_domain->util_domain.mr_map,
					efa_proto_mr->efa_mr.mr_fid.key);
		ofi_genlock_unlock(&efa_domain->util_domain.lock);

		if (err) {
			EFA_WARN_FI_ERRNO(FI_LOG_MR,
				"Unable to remove MR entry from util map",
				-err);
			ret = err;
		}
		efa_proto_mr->inserted_to_mr_map = false;
	}

	/* RDM-specific: GDRCopy cleanup */
	if (efa_proto_mr->efa_mr.iface == FI_HMEM_CUDA &&
	    (efa_proto_mr->flags & OFI_HMEM_DATA_DEV_REG_HANDLE)) {
		assert(efa_proto_mr->hmem_data);
		int err = ofi_hmem_dev_unregister(FI_HMEM_CUDA, (uint64_t)efa_proto_mr->hmem_data);
		if (err) {
			EFA_WARN_FI_ERRNO(FI_LOG_MR, "Unable to de-register cuda handle", -err);
			ret = err;
		}
		efa_proto_mr->hmem_data = NULL;
	}

	/*
	 * Bump gen before dereg to narrow the window in which a queued operation could
	 * be reposted with a stale lkey (the data path uses the cached efa_mr->lkey
	 * rather than dereferencing ibv_mr, so a concurrent reader cannot fault).
	 * Bumping beforehand better serves the user's fi_close intent immediately,
	 * regardless of the deregistration's progress.
	 */
	efa_proto_mr_gen_bump(efa_proto_mr);

	err = efa_mr_dereg_impl(&efa_proto_mr->efa_mr);
	if (err) {
		EFA_WARN_FI_ERRNO(FI_LOG_MR, "Unable to de-register efa_mr", -err);
		ret = err;
	}

	return ret;
}

/**
 * @brief Populate efa_proto_mr struct's hmem fields
 *
 * Update the efa_proto_mr structure based on the attributes requested by the user.
 *
 * @param[in]	efa_proto_mr	efa_proto_mr structure to be updated
 * @param[in]	attr	a copy of fi_mr_attr updated from the user's registration call
 * @param[in]	flags   MR flags
 *
 */
static void efa_proto_mr_hmem_setup(struct efa_proto_mr *efa_proto_mr,
                             const struct fi_mr_attr *attr,
							 uint64_t flags)
{
	efa_proto_mr->needs_sync = false;
	efa_proto_mr->hmem_data = NULL;
	efa_proto_mr->flags = flags & ~OFI_HMEM_DATA_DEV_REG_HANDLE;
	efa_proto_mr->device = 0;

	/* RDM-specific: GDRCopy registration for CUDA */
	if (attr->iface == FI_HMEM_CUDA) {
		efa_proto_mr->device = attr->device.cuda;
		efa_proto_mr->needs_sync = true;

		if (!(flags & FI_MR_DMABUF) && cuda_is_gdrcopy_enabled()) {
			struct iovec mr_iov = *attr->mr_iov;
			int err = ofi_hmem_dev_register(FI_HMEM_CUDA, mr_iov.iov_base, mr_iov.iov_len,
							(uint64_t *)&efa_proto_mr->hmem_data);
			efa_proto_mr->flags |= OFI_HMEM_DATA_DEV_REG_HANDLE;
			if (err) {
				EFA_WARN(FI_LOG_MR,
					 "Unable to register handle for GPU memory. err: %d buf: %p len: %zu\n",
					 err, mr_iov.iov_base, mr_iov.iov_len);
				/* When gdrcopy pin buf failed, fallback to cudaMemcpy */
				efa_proto_mr->hmem_data = NULL;
				efa_proto_mr->flags &= ~OFI_HMEM_DATA_DEV_REG_HANDLE;
			}
		}
	} else if (attr->iface == FI_HMEM_ROCR) {
		efa_proto_mr->device = attr->device.rocr;
	} else if (attr->iface == FI_HMEM_NEURON) {
		efa_proto_mr->device = attr->device.neuron;
	} else if (attr->iface == FI_HMEM_SYNAPSEAI) {
		efa_proto_mr->device = attr->device.synapseai;
	}
}

/* RDM MR registration implementation - wraps core EFA MR registration */
static int efa_proto_mr_reg_impl(struct efa_proto_mr *efa_proto_mr, uint64_t flags,
			       const struct fi_mr_attr *mr_attr)
{
	struct fi_mr_attr reg_attr = *mr_attr;
	int ret, err;
	bool gen_key = false;

	/* RDM-specific: MR cache flush */
	{
	struct efa_proto_domain *proto_domain = (struct efa_proto_domain *) efa_proto_mr->efa_mr.domain;
	if (proto_domain->cache)
		ofi_mr_cache_flush(proto_domain->cache, false);
	}

	/*
	 * For cuda and rocr iface when p2p is unavailable, skip ibv_reg_mr() and
	 * generate proprietary mr_fid key.
	 */
	if ((mr_attr->iface == FI_HMEM_CUDA || mr_attr->iface == FI_HMEM_ROCR)
		&& !g_efa_hmem_info[mr_attr->iface].p2p_supported_by_device) {
		ret = efa_mr_hmem_setup(&efa_proto_mr->efa_mr, mr_attr, flags);
		if (ret)
			return ret;
		gen_key = true;
		efa_proto_mr->efa_mr.mr_fid.mem_desc = &efa_proto_mr->efa_mr;
	} else {
		/* LongRead write pulls from the initiator's source MR. */
		if (reg_attr.access & FI_WRITE)
			reg_attr.access |= FI_REMOTE_READ;

		/* base mr registration (ibv mr), must be called the first before RDM specific fields are setup */
		ret = efa_mr_reg_impl(&efa_proto_mr->efa_mr, flags, &reg_attr);
		if (ret)
			return ret;
	}

	/* Initialize RDM-specific fields */
	efa_proto_mr->inserted_to_mr_map = false;
	efa_proto_mr->shm_mr = NULL;
	efa_proto_mr->entry = NULL;

	/* Generated keys have no verbs MR. */
	if (gen_key) {
		efa_proto_mr->has_remote_read = false;
	} else {
		bool dev_rd = efa_proto_mr->efa_mr.domain->device->device_caps &
			      EFADV_DEVICE_ATTR_CAPS_RDMA_READ;
		bool dev_wr = false;
#if HAVE_CAPS_RDMA_WRITE
		dev_wr = efa_proto_mr->efa_mr.domain->device->device_caps &
			 EFADV_DEVICE_ATTR_CAPS_RDMA_WRITE;
#endif
		efa_proto_mr->has_remote_read =
			!!(efa_mr_ofi_to_ibv_access(reg_attr.access, dev_rd,
						    dev_wr, flags) &
			   IBV_ACCESS_REMOTE_READ);
	}

	/* RDM specific mr hmem setup */
	efa_proto_mr_hmem_setup(efa_proto_mr, mr_attr, flags);
	/* RDM-specific: Update domain MR map */
	assert(gen_key || efa_proto_mr->efa_mr.mr_fid.key != FI_KEY_NOTAVAIL);
	ret = efa_proto_mr_update_domain_mr_map(efa_proto_mr, (struct fi_mr_attr *)mr_attr, flags, gen_key);
	if (ret) {
		err = efa_proto_mr_dereg_impl(efa_proto_mr);
		if (err)
			EFA_WARN_FI_ERRNO(FI_LOG_MR,
					"MR registration failed, then deregistering "
					"the partially created MR failed with", -err);
		return ret;
	}

	efa_proto_mr->inserted_to_mr_map = true;

	return 0;
}

/**
 * @brief Check all in-flight operations for references to a closing EFA proto MR
 *
 * Iterates across all endpoints in the domain and warns about any
 * in-flight operations that still reference the MR being closed.
 *
 * @param[in] efa_mr	The MR being closed
 */
static void efa_proto_mr_close_check_inflight_ope(struct efa_mr *efa_mr)
{
	struct efa_domain *efa_domain = efa_mr->domain;
	struct efa_base_ep *base_ep;
	struct efa_proto_ope *ope;
	struct dlist_entry *tmp;

	ofi_genlock_lock(&efa_domain->util_domain.lock);
	dlist_foreach_container(&efa_domain->base_ep_list, struct efa_base_ep,
				base_ep, base_ep_entry) {
		dlist_foreach_container_safe (
			&base_ep->ope_list, struct efa_proto_ope,
			ope, ep_entry, tmp) {
			efa_mr_close_warn_inflight_ope(ope->desc, ope->iov_count, &ope->cq_entry, efa_mr, base_ep);
		}
	}
	ofi_genlock_unlock(&efa_domain->util_domain.lock);
}

/* RDM MR close operation */
static int efa_proto_mr_close(fid_t fid)
{
	struct efa_proto_mr *efa_proto_mr;
	int ret = 0;

	efa_proto_mr = container_of(fid, struct efa_proto_mr, efa_mr.mr_fid.fid);
	if (efa_env.track_mr)
		efa_proto_mr_close_check_inflight_ope(&efa_proto_mr->efa_mr);

	ret = efa_proto_mr_dereg_impl(efa_proto_mr);
	if (ret)
		EFA_WARN_FI_ERRNO(FI_LOG_MR, "Unable to close efa_proto_mr", -ret);

	efa_proto_mr_free(efa_proto_mr);

	return ret;
}

static struct fi_ops efa_proto_mr_ops = {
	.size = sizeof(struct fi_ops),
	.close = efa_proto_mr_close,
	.bind = fi_no_bind,
	.control = fi_no_control,
	.ops_open = fi_no_ops_open,
};

int efa_proto_mr_cache_entry_reg(struct ofi_mr_cache *cache,
			       struct ofi_mr_entry *entry)
{
	int ret = 0;
	/*
	 * The MR cache does not pass the requested access to this function, so
	 * register with every access an internal registration can need.
	 * Exclude FI_REMOTE_WRITE: the read based protocols send the key of a
	 * cached MR to the peer, which must only be able to read with it.
	 * TODO: use the requested access once the MR cache passes it.
	 * Issue: https://github.com/ofiwg/libfabric/issues/5677
	 */
	uint64_t access = EFA_MR_SUPPORTED_PERMISSIONS & ~FI_REMOTE_WRITE;
	struct fi_mr_attr attr = {0};
	struct efa_mr *efa_mr = (struct efa_mr *)entry->data;

	efa_mr->domain = container_of(cache->domain, struct efa_domain,
				      util_domain);
	efa_mr->mr_fid.fid.ops = &efa_proto_mr_cache_ops;
	efa_mr->mr_fid.fid.fclass = FI_CLASS_MR;
	efa_mr->mr_fid.fid.context = NULL;

	attr.mr_iov = &entry->info.iov;
	/* ofi_mr_info only stores one iov */
	attr.iov_count = 1;
	attr.access = access;
	attr.offset = 0;
	attr.requested_key = 0;
	attr.context = NULL;
	attr.iface = entry->info.iface;

	/**
	 * EFA provider requires FI_MR_HMEM so all non-system memory must be registered
	 * before it can be passed to any local operations.
	 * Historically, this function support non-system ifaces when EFA provider
	 * put explicit hmem memory registration into cache (and Libfabric has hmem
	 * (e.g. cuda) monitors to intercept invalidated hmem memories). Such explicit mr caching
	 * behavior has been removed (because it violates security rules) and EFA
	 * provider today only cache implicit memory registration which is always system
	 * memory. If in the future EFA provider can cache non-system memory, this assertion
	 * should be removed and the attr.device should be populated as entry->info.device.
	 */
	assert(attr.iface == FI_HMEM_SYSTEM);
	/* Safe cast: MR cache allocates full efa_proto_mr structure (entry_data_size) */
	ret = efa_proto_mr_reg_impl((struct efa_proto_mr *)efa_mr, 0, &attr);
	return ret;
}

void efa_proto_mr_cache_entry_dereg(struct ofi_mr_cache *cache,
				   struct ofi_mr_entry *entry)
{
	struct efa_mr *efa_mr = (struct efa_mr *)entry->data;
	int ret;

	/* Safe cast: MR cache allocates full efa_proto_mr structure (entry_data_size) */
	ret = efa_proto_mr_dereg_impl((struct efa_proto_mr *)efa_mr);
	if (ret)
		EFA_WARN_FI_ERRNO(FI_LOG_MR, "Unable to dereg efa_proto_mr", -ret);
}

int efa_proto_mr_cache_regv(struct fid_domain *domain_fid, const struct iovec *iov,
			  size_t count, uint64_t access, uint64_t offset,
			  uint64_t requested_key, uint64_t flags,
			  struct fid_mr **mr, void *context)
{
	struct fi_mr_attr attr = EFA_MR_ATTR_INIT_SYSTEM(iov, count, access, offset, requested_key, context);
	struct efa_domain *domain;
	struct efa_proto_domain *proto_domain;
	struct efa_proto_mr *efa_proto_mr;
	struct ofi_mr_entry *entry;
	struct ofi_mr_info info = {0};
	int ret;

	domain = container_of(domain_fid, struct efa_domain, util_domain.domain_fid);
	proto_domain = (struct efa_proto_domain *) domain;

	/* If cache is available, use it */
	if (proto_domain->cache) {
		ofi_mr_info_get_iov_from_mr_attr(&info, &attr, flags);
		info.iface = attr.iface;
		info.device = attr.device.reserved;
		ret = ofi_mr_cache_search(proto_domain->cache, &info, &entry);
		if (OFI_UNLIKELY(ret))
			return ret;

		/* Safe cast: MR cache allocates full efa_proto_mr structure (entry_data_size) */
		efa_proto_mr = (struct efa_proto_mr *)entry->data;
		efa_proto_mr->entry = entry;

		*mr = &efa_proto_mr->efa_mr.mr_fid;
		return 0;
	}

	/* No cache available - inline internal registration */
	*mr = NULL;

	efa_proto_mr = efa_proto_mr_alloc(domain);
	if (!efa_proto_mr) {
		EFA_WARN(FI_LOG_MR, "Unable to initialize MR\n");
		return -FI_ENOMEM;
	}
	efa_proto_mr_reset(efa_proto_mr);

	efa_proto_mr->efa_mr.domain = domain;
	efa_proto_mr->efa_mr.mr_fid.fid.fclass = FI_CLASS_MR;
	efa_proto_mr->efa_mr.mr_fid.fid.context = attr.context;
	efa_proto_mr->efa_mr.mr_fid.fid.ops = &efa_proto_mr_ops;

	ret = efa_proto_mr_reg_impl(efa_proto_mr, flags, &attr);
	if (ret) {
		EFA_WARN_FI_ERRNO(FI_LOG_MR, "Unable to register efa_proto_mr",
			-ret);
		efa_proto_mr_free(efa_proto_mr);
		return ret;
	}
	*mr = &efa_proto_mr->efa_mr.mr_fid;
	return 0;
}


/**
 * @brief Derive the flags to use for the shm MR registration from the flags
 * stored on the efa_proto_mr.
 *
 * The shm provider does not understand EFA-device-specific hints, so any such
 * hint (e.g. FI_EFA_MR_RELAXED_ORDERING) is stripped here, along with
 * FI_MR_RELAXED_ORDERING, which only applies to EFA device writes. Device
 * memory is marked with FI_HMEM_DEVICE_ONLY so shm can handle it correctly.
 *
 * This is factored out (rather than inlined in efa_proto_mr_regattr) so the flag
 * derivation can be unit tested directly. In particular it guards against a
 * regression where stripping an EFA-specific bit would also clear an unrelated
 * internal bit such as OFI_HMEM_DATA_DEV_REG_HANDLE (the gdrcopy handle flag)
 * if the two ever shared a bit position.
 *
 * @param[in] mr_flags	the flags stored on efa_proto_mr->flags
 * @param[in] iface	the memory interface of the region
 * @return the flags to pass to fi_mr_regattr for the shm MR
 */
uint64_t efa_proto_mr_shm_flags(uint64_t mr_flags, enum fi_hmem_iface iface)
{
	uint64_t shm_flags = mr_flags;

	if (iface != FI_HMEM_SYSTEM)
		shm_flags |= FI_HMEM_DEVICE_ONLY;

	/*
	 * Relaxed ordering applies to EFA device writes only; the shm provider
	 * does not understand FI_EFA_MR_RELAXED_ORDERING, so strip both
	 * relaxed ordering flags from the shm MR registration.
	 */
	shm_flags &= ~(FI_MR_RELAXED_ORDERING | FI_EFA_MR_RELAXED_ORDERING);

	return shm_flags;
}

/* RDM MR registration - handles SHM integration and advanced features */
static int efa_proto_mr_regattr(struct fid *fid, const struct fi_mr_attr *attr,
			      uint64_t flags, struct fid_mr **mr_fid)
{
	struct efa_domain *domain;
	struct efa_proto_domain *proto_domain;
	struct efa_proto_mr *efa_proto_mr;
	int ret;
	struct fi_mr_attr mr_attr = {0};

	ret = efa_mr_regattr_validate(fid, attr, flags);
	if (ret)
		return ret;

	domain = container_of(fid, struct efa_domain, util_domain.domain_fid.fid);
	proto_domain = (struct efa_proto_domain *) domain;

	efa_proto_mr = efa_proto_mr_alloc(domain);
	if (!efa_proto_mr) {
		EFA_WARN(FI_LOG_MR, "Unable to initialize MR\n");
		return -FI_ENOMEM;
	}
	efa_proto_mr_reset(efa_proto_mr);

	efa_proto_mr->efa_mr.domain = domain;
	efa_proto_mr->efa_mr.mr_fid.fid.fclass = FI_CLASS_MR;
	efa_proto_mr->efa_mr.mr_fid.fid.context = attr->context;
	efa_proto_mr->efa_mr.mr_fid.fid.ops = &efa_proto_mr_ops;

	/* Update attr for ABI compatibility */
	ofi_mr_update_attr(domain->util_domain.fabric->fabric_fid.api_version,
			    domain->util_domain.info_domain_caps,
			    attr, &mr_attr, flags);

	ret = efa_proto_mr_reg_impl(efa_proto_mr, flags, &mr_attr);
	if (ret) {
		EFA_WARN_FI_ERRNO(FI_LOG_MR, "Unable to register efa_proto_mr",
			-ret);
		efa_proto_mr_free(efa_proto_mr);
		return ret;
	}

	/* RDM-specific: SHM MR registration */
	if (proto_domain->shm_domain) {
		uint64_t shm_flags = efa_proto_mr_shm_flags(efa_proto_mr->flags,
							  mr_attr.iface);
		struct fi_mr_attr shm_attr = mr_attr;

		shm_attr.hmem_data = efa_proto_mr->hmem_data;
		ret = fi_mr_regattr(proto_domain->shm_domain,
				    &shm_attr, shm_flags,
				    &efa_proto_mr->shm_mr);
		if (ret) {
			EFA_WARN(FI_LOG_MR,
				 "Unable to register shm MR. errno: %d "
				 "err_msg: (%s) key: %ld buf: %p len: %zu "
				 "flags %ld\n",
				 ret, fi_strerror(-ret), efa_proto_mr->efa_mr.mr_fid.key,
				 mr_attr.mr_iov ? mr_attr.mr_iov->iov_base :
						  NULL,
				 mr_attr.mr_iov ? mr_attr.mr_iov->iov_len : 0,
				 flags);
			efa_proto_mr_dereg_impl(efa_proto_mr);
			efa_proto_mr_free(efa_proto_mr);
			return ret;
		}
	}

	*mr_fid = &efa_proto_mr->efa_mr.mr_fid;
	return 0;
}

static int efa_proto_mr_regv(struct fid *fid, const struct iovec *iov,
			   size_t count, uint64_t access, uint64_t offset,
			   uint64_t requested_key, uint64_t flags,
			   struct fid_mr **mr_fid, void *context)
{
	struct fi_mr_attr attr = EFA_MR_ATTR_INIT_SYSTEM(iov, count, access,
							  offset,
							  requested_key,
							  context);

	return efa_proto_mr_regattr(fid, &attr, flags, mr_fid);
}

static int efa_proto_mr_reg(struct fid *fid, const void *buf, size_t len,
			  uint64_t access, uint64_t offset,
			  uint64_t requested_key, uint64_t flags,
			  struct fid_mr **mr_fid, void *context)
{
	struct iovec iov = {.iov_base = (void *)buf, .iov_len = len};
	struct fi_mr_attr attr = EFA_MR_ATTR_INIT_SYSTEM(&iov, 1, access,
							  offset,
							  requested_key,
							  context);

	return efa_proto_mr_regattr(fid, &attr, flags, mr_fid);
}

struct fi_ops_mr efa_proto_domain_mr_ops = {
	.size = sizeof(struct fi_ops_mr),
	.reg = efa_proto_mr_reg,
	.regv = efa_proto_mr_regv,
	.regattr = efa_proto_mr_regattr,
};
