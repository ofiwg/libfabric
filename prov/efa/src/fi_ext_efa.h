/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _FI_EXT_EFA_H_
#define _FI_EXT_EFA_H_

#include <stdbool.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>
#include <rdma/fi_rma.h>
#include <rdma/fi_trigger.h>

#define FI_EFA_DOMAIN_OPS "efa domain ops"
#define FI_EFA_GDA_OPS "efa gda ops"
#define FI_EFA_COMP_ACTION_OPS "efa comp action ops"
#define FI_EFA_FEATURE_OPS "efa feature ops"
#define FI_EFA_MODIFY_EP_OPS "efa modify ep ops"

struct fi_efa_mr_attr {
    uint16_t ic_id_validity;
    uint16_t recv_ic_id;
    uint16_t rdma_read_ic_id;
    uint16_t rdma_recv_ic_id;
};

enum {
    FI_EFA_MR_ATTR_RECV_IC_ID = 1 << 0,
    FI_EFA_MR_ATTR_RDMA_READ_IC_ID = 1 << 1,
    FI_EFA_MR_ATTR_RDMA_RECV_IC_ID = 1 << 2,
};

enum {
    FI_EFA_CQ_INIT_FLAGS_EXT_MEM_DMABUF = 1 << 0,
};

enum fi_efa_wq_caps {
    FI_EFA_WQ_CAPS_64_BIT_REQ_ID = 1 << 0,
};

enum fi_efa_wqe_blocks {
    FI_EFA_WQE_BLOCK_COMP_ACTION_WITH_DATA = 1 << 0,
};

struct fi_efa_wq_attr {
    uint8_t *buffer;
    uint32_t entry_size;
    uint32_t num_entries;
    uint32_t *doorbell;
    uint32_t max_batch;
    uint16_t caps;
    uint16_t wqe_blocks;
    uint16_t comp_action_with_data_block_offset;
};

struct fi_efa_cq_attr {
    uint8_t *buffer;
    uint32_t entry_size;
    uint32_t num_entries;
};

struct fi_efa_cq_init_attr {
	uint64_t flags;
	struct {
		uint8_t  *buffer;
		uint64_t length;
		uint64_t offset;
		uint32_t fd;
	} ext_mem_dmabuf;
};

/* mirror efadv_memory_location_type */
enum fi_efa_memory_location_type {
	FI_EFA_MEMORY_LOCATION_VA,
	FI_EFA_MEMORY_LOCATION_DMABUF,
};

/* mirror efadv_memory_location */
struct fi_efa_memory_location {
	uint8_t *ptr;
	struct {
		uint64_t offset;
		int32_t fd;
		uint32_t reserved;
	} dmabuf;
	uint8_t type; /* Use fi_efa_memory_location_type */
	uint8_t reserved[7];
};

enum {
	FI_EFA_COMP_CNTR_INIT_WITH_COMP_EXTERNAL_MEM = 1 << 0,
	FI_EFA_COMP_CNTR_INIT_WITH_ERR_EXTERNAL_MEM = 1 << 1,
};

/* mirror efadv_comp_cntr_init_attr */
struct fi_efa_comp_cntr_init_attr {
	uint64_t comp_mask;
	uint32_t flags;
	uint32_t reserved;
	struct fi_efa_memory_location comp_cntr_ext_mem;
	struct fi_efa_memory_location err_cntr_ext_mem;
};

struct fid_efa_comp_action {
	struct fid fid;
	uint32_t action_id;
};

static inline uint32_t
fid_efa_comp_action_get_id(struct fid_efa_comp_action *action)
{
	return action->action_id;
}

enum fi_efa_mem_modify_type {
	FI_EFA_MEM_COMP_ACTION_SET_INITIATOR_VAL = 0,
};

struct fi_efa_mem_comp_action_attr {
	uint64_t comp_mask;
	uint32_t flags;
	uint32_t mem_modify_size;
	uint64_t mem_size;
	struct fi_efa_memory_location location;
	enum fi_efa_mem_modify_type mem_modify_type;
	uint8_t reserved[4];
};

struct fi_efa_ops_domain {
	int (*query_mr)(struct fid_mr *mr, struct fi_efa_mr_attr *mr_attr);
};

struct fi_efa_ops_gda {
	int (*query_addr)(struct fid_ep *ep_fid, fi_addr_t addr, uint16_t *ahn,
			  uint16_t *remote_qpn, uint32_t *remote_qkey);
	int (*query_qp_wqs)(struct fid_ep *ep_fid,
			    struct fi_efa_wq_attr *sq_attr,
			    struct fi_efa_wq_attr *rq_attr);
	int (*query_cq)(struct fid_cq *cq_fid, struct fi_efa_cq_attr *cq_attr);
	int (*cq_open_ext)(struct fid_domain *domain_fid,
			   struct fi_cq_attr *attr,
			   struct fi_efa_cq_init_attr *efa_cq_init_attr,
			   struct fid_cq **cq_fid, void *context);
	uint64_t (*get_mr_lkey)(struct fid_mr *mr);
	int (*cntr_open_ext)(struct fid_domain *domain,
			     struct fi_cntr_attr *attr,
			     struct fid_cntr **cntr,
			     void *context,
			     struct fi_efa_comp_cntr_init_attr *efa_attr);
};

enum {
	FI_EFA_COMP_ACTION_OP_WRITE = 1 << 0,
	FI_EFA_COMP_ACTION_OP_REMOTE_WRITE = 1 << 1,
	FI_EFA_COMP_ACTION_OP_REMOTE_WRITE_CQ_DATA = 1 << 2,
};

struct fi_efa_ops_comp_action {
	int (*create_mem_comp_action)(struct fid_domain *domain,
				      struct fi_efa_mem_comp_action_attr *attr,
				      struct fid_efa_comp_action **action);
	int (*query_max_comp_actions)(struct fid_domain *domain,
				      uint32_t *max_comp_actions);
	int (*query_comp_action_supp_ops)(struct fid_domain *domain,
					  uint64_t *supp_ops);
};

/*
 * EFA feature flags
 *
 * Features are runtime-discoverable flags advertised by the provider,
 * letting consumers detect the presence of a given behavior or bug fix
 * independently of the libfabric API version (which cannot encode
 * patch releases).
 *
 * Currently defined feature strings:
 *
 *   "mixed_hmem_iov" - the provider correctly inspects every descriptor
 *                      in a multi-iov request for HMEM/iface, rather
 *                      than only the first descriptor.
 */
struct fi_efa_feature_ops {
	bool (*query)(const char *feature);
};


/**
 * EFA provider specific op flags (60 - 63 bits)
 * See rdma/fabric.h for 0-59 bit that apply to all providers
 */

 /*
 * Hint the device to optimize for higher message rate for rdma operations.
 * This flag can be passed in the 'flags' argument of data transfer calls
 * such as fi_writemsg().
 */
#define FI_EFA_WR_HIGH_PPS (1ULL << 60)

/*
 * Request relaxed ordering for a memory region. This flag can be passed in the
 * 'flags' argument of fi_mr_reg*().
 *
 * By default, the EFA device issues all data transactions to a memory region
 * (RDMA reads, RDMA writes, and receives) with strict ordering, so the TX
 * completion of an operation guarantees that subsequent operations to the same
 * endpoint appear at the target after it. When FI_EFA_MR_RELAXED_ORDERING is
 * set, that ordering guarantee is lost.
 *
 * This flag is equivalent to the generic FI_MR_RELAXED_ORDERING flag, which
 * new applications should use. It is kept for compatibility.
 */
#define FI_EFA_MR_RELAXED_ORDERING (1ULL << 61)

/*
 * Read the descriptor passed to fi_writemsg() as a struct fi_efa_msg_rma.
 * This flag can be passed in the 'flags' argument of fi_writemsg().
 */
#define FI_EFA_EXTENDED_MSG (1ULL << 62)

#define FI_EFA_WR_SUPPORTED_FLAGS \
	(FI_REMOTE_CQ_DATA | FI_INJECT | FI_COMPLETION | \
	 FI_TRANSMIT_COMPLETE | FI_DELIVERY_COMPLETE | FI_EFA_WR_HIGH_PPS | \
	 FI_EFA_EXTENDED_MSG)

enum {
	FI_EFA_LOCAL_ACTION_ID     = 1 << 0,
	FI_EFA_REMOTE_ACTION_ID    = 1 << 1,
	FI_EFA_LOCAL_ACTION_VALUE  = 1 << 2,
	FI_EFA_REMOTE_ACTION_VALUE = 1 << 3,
};

struct fi_efa_msg_rma {
	struct fi_msg_rma msg;
	uint64_t feature_bits;
	uint32_t local_id;
	uint32_t remote_id;
	uint64_t local_value;
	uint64_t remote_value;
};

struct fi_efa_op_rma {
	struct fi_op_rma op;
	uint64_t feature_bits;
	uint32_t local_id;
	uint32_t remote_id;
	uint64_t local_value;
	uint64_t remote_value;
};

enum {
	FI_EFA_EP_ATTR_QKEY = 1 << 0,
};

#define FI_EFA_EP_ATTR_SUPPORTED_FLAGS (FI_EFA_EP_ATTR_QKEY)

struct fi_efa_ep_attr {
	uint32_t qkey;
};

struct fi_efa_ops_modify_ep {
	int (*modify_ep)(struct fid_ep *ep, struct fi_efa_ep_attr *ep_attr,
			 uint64_t attr_mask);
};

#endif /* _FI_EXT_EFA_H_ */
