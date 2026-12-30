/*
 * Copyright (c) 2026 MThreads. All rights reserved.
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
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
 * DAMAGE.
 */

#include "ofi_mr.h"

#if HAVE_MUSA

#include "ofi_hmem.h"

static bool musa_ipc_monitor_valid(struct ofi_mem_monitor *monitor,
				   const struct ofi_mr_info *info,
				   struct ofi_mr_entry *entry)
{
	size_t handle_size = ofi_hmem_get_ipc_handle_size(FI_HMEM_MUSA);

	return memcmp((void **) &info->handle, (void **) &entry->info.handle,
		      handle_size) == 0;
}

#else

static bool musa_ipc_monitor_valid(struct ofi_mem_monitor *monitor,
				   const struct ofi_mr_info *info,
				   struct ofi_mr_entry *entry)
{
	return false;
}

#endif /* HAVE_MUSA */

static struct ofi_mem_monitor musa_ipc_monitor_ = {
	.iface = FI_HMEM_MUSA,
	.init = ofi_monitor_init,
	.cleanup = ofi_monitor_cleanup,
	.start = ofi_monitor_start_no_op,
	.stop = ofi_monitor_stop_no_op,
	.subscribe = ofi_monitor_subscribe_no_op,
	.unsubscribe = ofi_monitor_unsubscribe_no_op,
	.valid = musa_ipc_monitor_valid,
	.name = "musa_ipc",
};

struct ofi_mem_monitor *musa_ipc_monitor = &musa_ipc_monitor_;
