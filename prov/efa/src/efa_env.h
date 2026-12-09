/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef _EFA_ENV_H
#define _EFA_ENV_H

#include "efa_prov.h"
#include "efa_cacheline.h"

enum efa_env_huge_page_setting
{
	EFA_ENV_HUGE_PAGE_UNSPEC, /**< user did not set FI_EFA_USE_HUGE_PAGE, provider will decide whether to use huge page*/
	EFA_ENV_HUGE_PAGE_ENABLED, /**< user explicitly set FI_EFA_USE_HUGE_PAGE to 1/true/on */
	EFA_ENV_HUGE_PAGE_DISABLED, /**< user explicitly set FI_EFA_USE_HUGE_PAGE to 0/false/off */
};

struct efa_env {
	size_t efa_cq_read_size;
	size_t efa_max_gdrcopy_from_hmem_size;
	size_t efa_read_segment_size;
	size_t efa_write_segment_size;
	/**
	 * The threshold that EFA provider will refill the internal rx pkt pool.
	 * When the number of internal rx pkts to post is lower than this threshold,
	 * the refill will be skipped.
	 */
	size_t internal_rx_refill_threshold;
	size_t max_queued_copy;
	/**
	 * Enable tracking of memory registrations to detect if any outstanding
	 * operations still reference an MR when it is closed.
	 */
	int track_mr;
	int tx_min_credits;
	int rx_copy_unexp;
	int rx_copy_ooo;
	/* --- cacheline 1 boundary (64 bytes) --- */
	int recvwin_size;
	/* Members above are used on the hot path. Put new hot path members
	 * above this line and setup-only members below it. */
	int tx_queue_size;
	int use_zcpy_rx;
	int enable_shm_transfer;
	int shm_av_size;
	int ooo_pool_chunk_size;
	int unexp_pool_chunk_size;
	int readcopy_pool_size;
	int atomrsp_pool_size;
	int cq_size;
	int rnr_backoff_wait_time_cap; /* unit is us */
	int rnr_backoff_initial_wait_time; /* unit is us */
	int use_sm2;
	enum efa_env_huge_page_setting huge_page_setting;
	int use_unsolicited_write_recv;
	int use_data_path_direct;
	/* --- cacheline 2 boundary (128 bytes) --- */
	int strict_mode;
	int use_hw_cntr;
	int use_sq_req_id_64_bit;
	/**
	 * Enable completion actions (FI_EFA_ENABLE_COMP_ACTION, default 0).
	 * Left off while the rdma-core and firmware interfaces are still
	 * changing; when 0 the provider reports no completion action support.
	 */
	int enable_comp_action;
	char *iface;
	size_t max_memcpy_size;
	size_t tx_size;
	size_t rx_size;
	size_t shm_cq_read_size;
	/**
	 * The absolute path to a file that contains an EC2 instance id-like string.
	 * If host_id_file is provided, the program will attempt to read the
	 * 16 hex characters starting at the 4th character and convert it to an 8-byte
	 * integer as the host id.
	 *
	 * 	Accept example:
	 *		i-0f7c826e5f3bd8685	->	0xf7c826e5f3bd8685 is a valid hex string
	 *
	 * 	Illegal examples,
	 *		quickfoxbrownfence	->	Not a hex string
	 *		789e1cab			->	String is too short
	 *
	 * Host id parsing is best-effort. If the file does not exist, or the file
	 * is malformatted, the program should proceed with a default host id, e.g. 0.
	 */
	char *host_id_file;
	/* --- cacheline 3 boundary (192 bytes) --- */
	/**
	 * The absolute path to a file that contains the EC2 instance type,
	 * e.g. "p5.48xlarge".
	 */
	char *instance_type_file;
	/* Cap on the efa-proto txe pool, see FI_EFA_RDM_TXE_POOL_SIZE. */
	size_t rdm_txe_pool_size;
	/**
	 * The maximum size of the implicit AV used to store AV entries of peers
	 * that were not explicitly inserted into the AV by the application.
	 * Value of 0 means there is no limit on the size.
	 */
	size_t implicit_av_size;
	/**
	 * Name of the RDM send protocol to try first, as set by
	 * FI_EFA_RDM_FORCE_SEND_PROTO, or NULL for normal selection.
	 */
	char *rdm_force_send_proto;
} __attribute__((aligned(EFA_CACHELINE_SIZE)));

EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_env, efa_cq_read_size, 0);
EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_env, efa_max_gdrcopy_from_hmem_size, 0);
EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_env, efa_read_segment_size, 0);
EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_env, efa_write_segment_size, 0);
EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_env, internal_rx_refill_threshold, 0);
EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_env, max_queued_copy, 0);
EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_env, track_mr, 0);
EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_env, tx_min_credits, 0);
EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_env, rx_copy_unexp, 0);
EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_env, rx_copy_ooo, 0);
EFA_ASSERT_FIELD_IN_CACHELINE(struct efa_env, recvwin_size, 1);

extern struct efa_env efa_env;

/**
 * @brief Return true if the environment variable FI_EFA_USE_DEVICE_RDMA is present
 *
 * @return true  - FI_EFA_USE_DEVICE_RDMA is defined in the environment
 * @return false - otherwise.
 * @related efa_proto_get_use_device_rdma
 */
static inline bool efa_env_has_use_device_rdma() {
	int ret, param_val;
	ret = fi_param_get_bool(&efa_prov, "use_device_rdma", &param_val);
	return (ret != -FI_ENODATA);
}

/**
 * @brief Return true if the NIC is allowed by FI_EFA_IFACE variable
 *
 * @param[in]	name	NIC name string
 * @return	true if the NIC is allowed, otherwise false
 */
static inline bool efa_env_allows_nic(const char *name) {
	char *match = efa_env.iface;
	char *end = efa_env.iface + strlen(efa_env.iface);

	if (name == NULL || strlen(name) < 1)
		return false;

	if (!strncmp("all", efa_env.iface, 3))
		return true;

	while (match < end) {
		match = strstr(match, name);
		if (!match)
			return false;

		if ((match > efa_env.iface && *(match - 1) != ',') ||
		    ((match + strlen(name)) < end && *(match + strlen(name)) != ',')) {
			/* Skip partial match */
			match += strlen(name);
			continue;
		}
		return true;
	}

	return false;
}

void efa_env_initialize();

#endif
