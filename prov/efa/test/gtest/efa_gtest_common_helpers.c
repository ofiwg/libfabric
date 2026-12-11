/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#include "efa.h"
#include "efa_av.h"
#include "efa_cq.h"
#include "efa_mr.h"
#include "efa_device.h"
#include "proto/efa_proto_ep.h"
#include "proto/efa_proto_mr.h"
#include "proto/efa_proto_rma.h"
#include "proto/protocols/efa_proto_proto_longcts.h"
#include "proto/protocols/efa_proto_proto_medium.h"
#include "proto/protocols/efa_proto_proto_runtread.h"
#include "ofi_mr.h"
#include "efa_gtest_common_helpers.h"

void efa_test_fabricate_addr(struct fid_ep *ep, struct efa_ep_addr *addr)
{
	size_t addr_len = sizeof(*addr);
	static uint8_t gid_suffix = 1;

	memset(addr, 0, addr_len);
	// Get ep's actual address
	fi_getname(&ep->fid, addr, &addr_len);
	// Flip the first bit
	addr->raw[0] ^= 0xFF;
	addr->raw[15] = gid_suffix++;
	addr->qpn = 1;
	addr->qkey = 0x5678;
}

int efa_test_av_insert_fake_gid(struct fid_ep *ep, struct fid_av *av,
				fi_addr_t *addr)
{
	struct efa_ep_addr raw_addr;

	efa_test_fabricate_addr(ep, &raw_addr);
	return fi_av_insert(av, &raw_addr, 1, addr, 0, NULL);
}

int efa_test_av_insert_self(struct fid_ep *ep, struct fid_av *av,
			    fi_addr_t *addr)
{
	struct efa_ep_addr raw_addr = {0};
	size_t raw_addr_len = sizeof(raw_addr);
	int ret;

	ret = fi_getname(&ep->fid, &raw_addr, &raw_addr_len);
	if (ret)
		return ret;
	raw_addr.qpn = 0;
	raw_addr.qkey = 0x1234;

	return fi_av_insert(av, &raw_addr, 1, addr, 0, NULL);
}

fi_addr_t efa_test_av_insert_new_ah(struct fid_ep *ep, struct fid_av *av)
{
	struct efa_av *efa_av;
	struct efa_ep_addr raw_addr;
	fi_addr_t fi_addr = FI_ADDR_NOTAVAIL;
	int err;

	efa_av = container_of(av, struct efa_av, util_av.av_fid);

	efa_test_fabricate_addr(ep, &raw_addr);

	ofi_genlock_lock(&efa_av->domain->util_domain.lock);
	ofi_genlock_lock(&((struct efa_proto_av *) efa_av)->util_av_implicit.lock);
	err = efa_proto_av_insert_one_implicit(efa_av, &raw_addr, &fi_addr, 0, NULL);
	ofi_genlock_unlock(&((struct efa_proto_av *) efa_av)->util_av_implicit.lock);
	ofi_genlock_unlock(&efa_av->domain->util_domain.lock);

	if (err)
		return FI_ADDR_NOTAVAIL;

	return fi_addr;
}

struct efa_context *efa_test_alloc_context(uint64_t completion_flags,
					   fi_addr_t addr)
{
	struct efa_context *ctx = calloc(1, sizeof(*ctx));

	if (!ctx)
		return NULL;
	ctx->completion_flags = completion_flags;
	ctx->addr = addr;
	return ctx;
}

struct efa_ibv_cq *efa_test_get_ibv_cq(struct fid_cq *cq_fid)
{
	struct efa_cq *efa_cq;

	efa_cq = container_of(cq_fid, struct efa_cq, util_cq.cq_fid);
	return &efa_cq->ibv_cq;
}

char *efa_test_get_cq_err_buf(struct fid_cq *cq_fid)
{
	struct efa_cq *efa_cq;

	efa_cq = container_of(cq_fid, struct efa_cq, util_cq.cq_fid);
	return efa_cq->err_buf;
}

const size_t efa_test_cq_err_buf_len = EFA_ERROR_MSG_BUFFER_LENGTH;

uint32_t efa_test_get_qp_num(struct fid_ep *ep)
{
	struct efa_base_ep *base_ep;

	base_ep = container_of(ep, struct efa_base_ep, util_ep.ep_fid);
	return base_ep->qp->qp_num;
}

void efa_test_set_ibv_cq_ex(struct efa_ibv_cq *ibv_cq, int status,
			    uint64_t wr_id)
{
	ibv_cq->ibv_cq_ex->status = status;
	ibv_cq->ibv_cq_ex->wr_id = wr_id;
}

int efa_test_set_track_mr(int value)
{
	int prev = efa_env.track_mr;

	efa_env.track_mr = value;
	return prev;
}

int efa_test_set_enable_comp_action(int value)
{
	int prev = efa_env.enable_comp_action;

	efa_env.enable_comp_action = value;
	return prev;
}

int efa_test_device_supports_rma(void)
{
	if (g_efa_selected_device_cnt <= 0)
		return 0;

	return efa_device_support_rdma_read() &&
	       efa_device_support_rdma_write();
}

int efa_test_device_supports_fi_wr(void)
{
	if (g_efa_selected_device_cnt <= 0)
		return 0;

	return efa_device_support_data_path_direct(&g_efa_selected_device_list[0]);
}

int efa_test_device_supports_rdma_read(void)
{
	if (g_efa_selected_device_cnt <= 0)
		return 0;

	return efa_device_support_rdma_read();
}

size_t efa_test_ope_list_count(struct fid_ep *ep)
{
	struct efa_base_ep *base_ep =
		container_of(ep, struct efa_base_ep, util_ep.ep_fid);
	struct dlist_entry *item;
	size_t count = 0;

	dlist_foreach(&base_ep->ope_list, item)
		count++;

	return count;
}

void efa_test_get_zero_byte_bounce_buf(struct fid_ep *ep, uint64_t *addr,
				       uint32_t *lkey)
{
	struct efa_base_ep *base_ep =
		container_of(ep, struct efa_base_ep, util_ep.ep_fid);
	struct efa_domain *domain = base_ep->domain;

	*addr = (uint64_t) domain->zero_byte_bounce_buf;
	*lkey = domain->zero_byte_bounce_buf_mr->lkey;
}

ssize_t efa_test_cq_read_staged_data_entry(struct fid_cq *cq_fid,
					   struct fi_cq_data_entry *entry)
{
	struct efa_cq *efa_cq =
		container_of(cq_fid, struct efa_cq, util_cq.cq_fid);

	return ofi_cq_read_entries(&efa_cq->util_cq, entry, 1, NULL);
}

struct ibv_ah *efa_test_implicit_addr_to_ibv_ah(struct fid_av *av,
						fi_addr_t fi_addr)
{
	struct efa_av *efa_av =
		container_of(av, struct efa_av, util_av.av_fid);
	struct efa_proto_av_entry *av_entry = efa_proto_av_addr_to_entry_implicit(efa_av, fi_addr);

	return av_entry ? av_entry->efa_av_entry.ah->ibv_ah : NULL;
}

static struct efa_proto_domain *efa_test_proto_domain(struct fid_domain *domain)
{
	struct efa_domain *efa_domain = container_of(
		domain, struct efa_domain, util_domain.domain_fid);

	return container_of(efa_domain, struct efa_proto_domain, efa_domain);
}

struct fid_domain *efa_test_get_shm_domain(struct fid_domain *domain)
{
	return efa_test_proto_domain(domain)->shm_domain;
}

void efa_test_set_shm_domain(struct fid_domain *domain,
			     struct fid_domain *shm_domain)
{
	efa_test_proto_domain(domain)->shm_domain = shm_domain;
}

int efa_test_get_util_domain_ref(struct fid_domain *domain)
{
	struct efa_domain *efa_domain = container_of(
		domain, struct efa_domain, util_domain.domain_fid);

	return ofi_atomic_get32(&efa_domain->util_domain.ref);
}

int efa_test_util_domain_trylock(struct fid_domain *domain)
{
	struct efa_domain *efa_domain = container_of(
		domain, struct efa_domain, util_domain.domain_fid);
	int ret;

	ret = ofi_mutex_trylock(&efa_domain->util_domain.lock.base.mutex);
	if (!ret)
		ofi_mutex_unlock(&efa_domain->util_domain.lock.base.mutex);
	return ret;
}

void efa_test_util_domain_unlock(struct fid_domain *domain)
{
	struct efa_domain *efa_domain = container_of(
		domain, struct efa_domain, util_domain.domain_fid);

	ofi_genlock_unlock(&efa_domain->util_domain.lock);
}

/*
 * The gdrcopy device-registration handle bit (OFI_HMEM_DATA_DEV_REG_HANDLE) is
 * defined in ofi_mr.h, which cannot be included from C++ (it transitively pulls
 * in _Complex types). Expose it to the C++ tests via this C helper.
 */
uint64_t efa_test_ofi_hmem_data_dev_reg_handle(void)
{
	return OFI_HMEM_DATA_DEV_REG_HANDLE;
}

uint64_t efa_test_proto_mr_shm_flags(uint64_t mr_flags, enum fi_hmem_iface iface)
{
	return efa_proto_mr_shm_flags(mr_flags, iface);
}

uint64_t efa_test_get_info_domain_caps(struct fid_domain *domain)
{
	struct efa_domain *efa_domain = container_of(
		domain, struct efa_domain, util_domain.domain_fid);

	return efa_domain->util_domain.info_domain_caps;
}

void efa_test_set_info_domain_caps(struct fid_domain *domain, uint64_t caps)
{
	struct efa_domain *efa_domain = container_of(
		domain, struct efa_domain, util_domain.domain_fid);

	efa_domain->util_domain.info_domain_caps = caps;
}

bool efa_test_set_hmem_initialized(enum fi_hmem_iface iface, bool value)
{
	bool prev = g_efa_hmem_info[iface].initialized;

	g_efa_hmem_info[iface].initialized = value;
	return prev;
}

bool efa_test_set_hmem_p2p_supported(enum fi_hmem_iface iface, bool value)
{
	bool prev = g_efa_hmem_info[iface].p2p_supported_by_device;

	g_efa_hmem_info[iface].p2p_supported_by_device = value;
	return prev;
}

int efa_test_proto_rma_verified_copy_iov(struct fid_ep *ep_fid, uint64_t addr,
				       size_t len, uint64_t key, uint32_t flags,
				       struct iovec *iov, void **desc)
{
	struct efa_proto_ep *ep = container_of(ep_fid, struct efa_proto_ep,
					     base_ep.util_ep.ep_fid);
	struct efa_rma_iov rma = {.addr = addr, .len = len, .key = key};

	return efa_proto_rma_verified_copy_iov(ep, &rma, 1, flags, iov, desc);
}

int efa_test_device_probe(void)
{
	struct fi_info *info = NULL;
	int ret;

	ret = fi_getinfo(FI_VERSION(2, 0), NULL, NULL, 0ULL, NULL, &info);
	if (ret)
		return ret;

	fi_freeinfo(info);
	return g_efa_selected_device_cnt > 0 ? 0 : -FI_ENODEV;
}

size_t efa_test_device_max_tx_size(void)
{
	return g_efa_selected_device_list[0].rdm_info->tx_attr->size;
}

size_t efa_test_device_max_rx_size(void)
{
	return g_efa_selected_device_list[0].rdm_info->rx_attr->size;
}

size_t efa_test_proto_ep_min_rx_size(void)
{
	return efa_proto_ep_get_min_rx_size();
}

int efa_test_device_supports_wide_wqe(void)
{
	if (g_efa_selected_device_cnt <= 0)
		return 0;

	return efa_device_support_wide_wqe();
}

size_t efa_test_device_inline_buf_size(void)
{
	return g_efa_selected_device_list[0].efa_attr.inline_buf_size;
}

ssize_t efa_test_device_max_inline_data(int with_comp_action)
{
	uint32_t flags = 0;

	if (g_efa_selected_device_cnt <= 0)
		return -FI_ENODEV;

	if (with_comp_action) {
#if HAVE_EFADV_COMP_ACTION
		flags = EFADV_INLINE_DATA_ATTR_COMP_ACTION_WITH_DATA;
#else
		return -FI_ENOSYS;
#endif
	}

	return efa_query_max_inline_data(
		g_efa_selected_device_list[0].ibv_ctx, flags);
}

ssize_t efa_test_device_max_wide_wqe_sq_depth(size_t inject_size)
{
#if HAVE_INLINE_BUF_SIZE_EX
	return efa_query_max_sq_depth(g_efa_selected_device_list[0].ibv_ctx,
				      EFADV_SQ_DEPTH_ATTR_INLINE_WRITE,
				      (uint32_t) inject_size);
#else
	return -FI_ENOSYS;
#endif
}

ssize_t efa_test_device_max_comp_action_sq_depth(size_t max_inline_data,
						 int inline_write)
{
#if HAVE_INLINE_BUF_SIZE_EX && HAVE_EFADV_COMP_ACTION
	uint32_t flags = EFADV_SQ_DEPTH_ATTR_COMP_ACTION_WITH_DATA;

	if (inline_write)
		flags |= EFADV_SQ_DEPTH_ATTR_INLINE_WRITE;

	return efa_query_max_sq_depth(g_efa_selected_device_list[0].ibv_ctx,
				      flags, (uint32_t) max_inline_data);
#else
	return -FI_ENOSYS;
#endif
}

void efa_test_ep_qp_cap(struct fid_ep *ep_fid, size_t *max_send_wr,
			size_t *max_recv_wr, size_t *max_inline_data)
{
	struct efa_base_ep *base_ep;
	struct ibv_qp_init_attr_ex attr_ex = {0};

	base_ep = container_of(ep_fid, struct efa_base_ep, util_ep.ep_fid);
	efa_base_ep_construct_ibv_qp_init_attr_ex(base_ep, &attr_ex, NULL, NULL);

	if (max_send_wr)
		*max_send_wr = attr_ex.cap.max_send_wr;
	if (max_recv_wr)
		*max_recv_wr = attr_ex.cap.max_recv_wr;
	if (max_inline_data)
		*max_inline_data = attr_ex.cap.max_inline_data;
}

void efa_test_ep_qp_inline_limits(struct fid_ep *ep_fid,
				  size_t *max_inline_send,
				  size_t *max_inline_write)
{
	struct efa_base_ep *base_ep;

	base_ep = container_of(ep_fid, struct efa_base_ep, util_ep.ep_fid);

	if (max_inline_send)
		*max_inline_send = base_ep->qp->max_inline_send;
	if (max_inline_write)
		*max_inline_write = base_ep->qp->max_inline_write;
}

int efa_test_device_supports_rdma_write(void)
{
	if (g_efa_selected_device_cnt <= 0)
		return 0;

	return efa_device_support_rdma_write();
}

void efa_test_txe_construct(struct efa_proto_ope *txe, struct efa_proto_ep *ep,
			    struct efa_proto_peer *peer,
			    const struct fi_msg *msg, uint32_t op,
			    struct efa_proto_protocol *proto, uint64_t fi_flags,
			    uint32_t internal_flags)
{
	memset((char *) txe + sizeof(struct efa_proto_ope), 0,
	       sizeof(union efa_proto_txe_slot) - sizeof(struct efa_proto_ope));
	efa_proto_txe_construct(txe, ep, peer, msg, op, proto, fi_flags,
				internal_flags);
}

struct efa_proto_ope_ctsdata_sender *
efa_test_longcts_sender(struct efa_proto_ope *txe)
{
	assert(txe->proto == &efa_proto_protocol_longcts);
	return &((struct efa_proto_txe_longcts_msg *) txe)->sender;
}

struct efa_proto_ope_runt_sender *
efa_test_runt_sender(struct efa_proto_ope *txe)
{
	assert(txe->proto == &efa_proto_protocol_runtread);
	return &((struct efa_proto_txe_runtread_msg *) txe)->runt;
}

uint64_t *efa_test_medium_bytes_acked(struct efa_proto_ope *txe)
{
	assert(txe->proto == &efa_proto_protocol_medium);
	return &((struct efa_proto_txe_medium_msg *) txe)->bytes_acked;
}
