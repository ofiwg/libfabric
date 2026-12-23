/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef _EFA_CQ_H
#define _EFA_CQ_H

#include "efa.h"

#include "efa_data_path_direct_structs.h"
enum ibv_cq_ex_type {
	IBV_CQ,
	EFADV_CQ
};

/*
 * An efa_ibv_cq is the first member of efa_cq, which is allocated 64-byte
 * aligned, so the first member of this struct starts a cache line.
 */
struct efa_ibv_cq {
	/* cache line 1 start */
	/* cq fast path fields */
	struct ibv_cq_ex *ibv_cq_ex;
	int poll_err;
	bool data_path_direct_enabled;
	bool poll_active;
	bool unsolicited_write_recv_enabled;
	/*
	 * XPU queues publish their completions through this CQ
	 * (efa_cq_xpu_note_cqe()): set exactly when efa_cq_xpu::publishers is
	 * not 0. The flag duplicates the count only for the cache: it is on
	 * the line every read touches, while the count is at the end of
	 * efa_cq, so a CQ without XPU queues checks it for free.
	 */
	bool need_xpu_publish;
#if HAVE_EFA_DATA_PATH_DIRECT
	struct efa_data_path_direct_cq data_path_direct;
#endif
	enum context_mode context_mode;
	/* slow path fields */
	enum ibv_cq_ex_type ibv_cq_ex_type;
	struct ibv_comp_channel	*channel;
};

struct efa_ibv_cq_poll_list_entry {
	struct dlist_entry	entry;
	struct efa_ibv_cq	*cq;
};

/*
 * XPU state of a CQ, kept together in one struct at the end of efa_cq, away
 * from the lines a host read uses, so that more XPU CQ state can join it.
 */
struct efa_cq_xpu {
	/* Queues publishing through the CQ. Changed under ep_list_lock. */
	int publishers;
};

struct efa_cq {
	/* cache line 1 start */
	/* cache line 2 starts inside following struct */
	/* cq fast path fields */
	struct efa_ibv_cq		ibv_cq;
	int	(*poll_ibv_cq)(ssize_t cqe_to_progress, struct efa_ibv_cq *ibv_cq);
	/* Only used by efa-direct cq on util cq bypass path */
	void (*read_entry)(struct efa_ibv_cq *ibv_cq, void *buf, int opcode);
	size_t					entry_size;
	/* cache line 3-7 starts inside following struct */
	/* shared fast path fields */
	struct util_cq			util_cq;
	/* slow path fields */
	char *err_buf;
	/* cache line 8 starts inside following struct */
	struct fd_signal		signal;
	ofi_atomic32_t			nevents;
	enum fi_wait_obj		wait_obj;
	enum fi_cq_wait_cond	wait_cond;
	/* XPU queues publishing done cursors through this CQ */
	struct efa_cq_xpu		xpu;
};

extern struct fi_ops_cq efa_cq_ops;
extern struct fi_ops_cq efa_cq_bypass_util_cq_ops;

extern struct fi_ops efa_cq_fi_ops;

void efa_cq_xpu_note_cqe_impl(struct efa_cq *cq, struct efa_ibv_cq *ibv_cq,
			      struct slist *flush)
	OFI_TSA_REQUIRES(efa_cq_ep_list_lock_sym);
void efa_cq_xpu_flush_done_impl(struct slist *flush)
	OFI_TSA_REQUIRES(efa_cq_ep_list_lock_sym);

/*
 * A CQ read keeps @flush, its own list of the XPU queues whose done cursor
 * it advanced, linked through efa_xpu_ep_state::done_entry. The read starts
 * it empty and publishes it before letting go of the CQ, so a closing
 * endpoint is never on one.
 */

/*
 * Publish the done cursors this read advanced, once per queue rather than
 * per CQE. Called before the read lets go of the CQ, so waiting posters see
 * them promptly.
 */
static inline void efa_cq_xpu_flush_done(struct slist *flush)
	OFI_TSA_REQUIRES(efa_cq_ep_list_lock_sym)
{
	if (!slist_empty(flush))
		efa_cq_xpu_flush_done_impl(flush);
}

/*
 * Count the current CQE against the XPU endpoint queue it frees a slot in.
 * Every consumed CQE counts, reported or not. Any other CQ pays one predictable
 * branch on a flag in a cache line the read already touches.
 */
static inline void efa_cq_xpu_note_cqe(struct efa_cq *cq,
				       struct efa_ibv_cq *ibv_cq,
				       struct slist *flush)
	OFI_TSA_REQUIRES(efa_cq_ep_list_lock_sym)
{
	if (cq->ibv_cq.need_xpu_publish)
		efa_cq_xpu_note_cqe_impl(cq, ibv_cq, flush);
}

static inline void efa_cq_lock_ep_list(struct efa_base_ep *base_ep)
	OFI_TSA_ACQUIRE(efa_cq_ep_list_lock_sym) 
	OFI_TSA_NO_ANALYSIS // clang cannot reason about conditional locking
{
	struct efa_cq *tx_cq, *rx_cq;

	tx_cq = efa_base_ep_get_tx_cq(base_ep);
	rx_cq = efa_base_ep_get_rx_cq(base_ep);

	if (rx_cq)
		ofi_genlock_lock(&rx_cq->util_cq.ep_list_lock);
	if (tx_cq && tx_cq != rx_cq)
		ofi_genlock_lock(&tx_cq->util_cq.ep_list_lock);
}

static inline void efa_cq_unlock_ep_list(struct efa_base_ep *base_ep)
	OFI_TSA_RELEASE(efa_cq_ep_list_lock_sym)
	OFI_TSA_NO_ANALYSIS // clang cannot reason about conditional locking
{
	struct efa_cq *tx_cq, *rx_cq;

	tx_cq = efa_base_ep_get_tx_cq(base_ep);
	rx_cq = efa_base_ep_get_rx_cq(base_ep);

	if (tx_cq && tx_cq != rx_cq)
		ofi_genlock_unlock(&tx_cq->util_cq.ep_list_lock);
	if (rx_cq)
		ofi_genlock_unlock(&rx_cq->util_cq.ep_list_lock);
}

/*
 * Control header with completion data. CQ data length is static.
 */
#define EFA_CQ_DATA_SIZE (4)

static inline
int efa_ibv_cq_poll_list_match(struct dlist_entry *entry, const void *cq)
{
	struct efa_ibv_cq_poll_list_entry *item;
	item = container_of(entry, struct efa_ibv_cq_poll_list_entry, entry);
	return (item->cq == cq);
}


static inline
int efa_ibv_cq_poll_list_insert(struct dlist_entry *poll_list, struct ofi_genlock *lock, struct efa_ibv_cq *cq)
	OFI_TSA_EXCLUDES(efa_ibv_cq_poll_list_lock_sym)
{
	int ret = 0;
	struct dlist_entry *entry;
	struct efa_ibv_cq_poll_list_entry *item;

	EFA_GENLOCK_LOCK(lock, efa_ibv_cq_poll_list_lock_sym);
	entry = dlist_find_first_match(poll_list, efa_ibv_cq_poll_list_match, cq);
	if (entry) {
		ret = -FI_EALREADY;
		goto out;
	}

	item = calloc(1, sizeof(*item));
	if (!item) {
		ret = -FI_ENOMEM;
		goto out;
	}

	item->cq = cq;
	dlist_insert_tail(&item->entry, poll_list);

out:
	EFA_GENLOCK_UNLOCK(lock, efa_ibv_cq_poll_list_lock_sym);
	return (!ret || (ret == -FI_EALREADY)) ? 0 : ret;
}

/* Caller must hold the lock that guards poll_list. */
static inline
void efa_ibv_cq_poll_list_remove_unsafe(struct dlist_entry *poll_list, struct efa_ibv_cq *cq)
	OFI_TSA_REQUIRES(efa_ibv_cq_poll_list_lock_sym)
{
	struct dlist_entry *entry;

	entry = dlist_remove_first_match(poll_list, efa_ibv_cq_poll_list_match, cq);
	if (entry)
		free(container_of(entry, struct efa_ibv_cq_poll_list_entry, entry));
}

static inline
void efa_ibv_cq_poll_list_remove(struct dlist_entry *poll_list, struct ofi_genlock *lock,
		      struct efa_ibv_cq *cq)
	OFI_TSA_EXCLUDES(efa_ibv_cq_poll_list_lock_sym)
{
	EFA_GENLOCK_LOCK(lock, efa_ibv_cq_poll_list_lock_sym);
	efa_ibv_cq_poll_list_remove_unsafe(poll_list, cq);
	EFA_GENLOCK_UNLOCK(lock, efa_ibv_cq_poll_list_lock_sym);
}

/**
 * @brief Create completion channel for efa_ibv_cq
 *
 * @param[in,out] ibv_cq Pointer to efa_ibv_cq
 * @param[in] ibv_ctx Pointer to ibv_context
 * @return Return 0 on success, error code otherwise
 */
#if HAVE_EFA_CQ_NOTIFICATION
static inline int efa_cq_create_comp_channel(struct efa_ibv_cq *ibv_cq,
					     struct ibv_context *ibv_ctx)
{
	int ret;

	if (ibv_ctx->num_comp_vectors <= 1) {
		ibv_cq->channel = NULL;
		EFA_WARN(FI_LOG_CQ, "EFA device does not support CQ interrupts\n");
		return -FI_ENOSYS;
	}

	ibv_cq->channel = ibv_create_comp_channel(ibv_ctx);
	if (!ibv_cq->channel) {
		ret = -errno;
		EFA_WARN(FI_LOG_CQ, "Failed to create completion channel: %s\n",
				 fi_strerror(ret));
		return ret;
	}

	ret = fi_fd_nonblock(ibv_cq->channel->fd);
	if (ret) {
		EFA_WARN(FI_LOG_CQ, "Failed to set non-blocking mode: %s\n",
				 fi_strerror(-ret));
		ibv_destroy_comp_channel(ibv_cq->channel);
		ibv_cq->channel = NULL;
		return ret;
	}

	return FI_SUCCESS;
}
#else
static inline int efa_cq_create_comp_channel(struct efa_ibv_cq *ibv_cq,
					     struct ibv_context *ibv_ctx)
{
	return -FI_ENOSYS;
}
#endif

/**
 * @brief Create ibv_cq_ex by calling ibv_create_cq_ex
 *
 * @param[in] ibv_cq_init_attr_ex Pointer to ibv_cq_init_attr_ex
 * @param[in] ibv_ctx Pointer to ibv_context
 * @param[in,out] ibv_cq_ex Pointer to newly created ibv_cq_ex
 * @param[in,out] ibv_cq_ex_type enum indicating if efadv_create_cq or ibv_create_cq_ex was used
 * @return Return 0 on success, error code otherwise
 */
static inline int efa_cq_open_ibv_cq_with_ibv_create_cq_ex(
	struct ibv_cq_init_attr_ex *ibv_cq_init_attr_ex,
	struct ibv_context *ibv_ctx, struct ibv_cq_ex **ibv_cq_ex,
	enum ibv_cq_ex_type *ibv_cq_ex_type)
{
	*ibv_cq_ex = ibv_create_cq_ex(ibv_ctx, ibv_cq_init_attr_ex);

	if (!*ibv_cq_ex) {
		EFA_WARN(FI_LOG_CQ, "Unable to create extended CQ: %s\n", strerror(errno));
		return -FI_EINVAL;
	}

	*ibv_cq_ex_type = IBV_CQ;
	return 0;
}

int efa_cq_open_ibv_cq(struct fi_cq_attr *attr,
			struct ibv_context *ibv_ctx,
			struct efa_ibv_cq *ibv_cq,
			struct fi_efa_cq_init_attr *efa_cq_init_attr);

int efa_cq_open(struct fid_domain *domain_fid, struct fi_cq_attr *attr,
		struct fid_cq **cq_fid, void *context);

void efa_cq_progress(struct util_cq *cq);
int efa_cq_close(fid_t fid);

const char *efa_cq_strerror(struct fid_cq *cq_fid, int prov_errno,
			    const void *err_data, char *buf, size_t len);

/**
 * @brief Write the error message and return its byte length
 * @param[in]    ep          EFA base endpoint
 * @param[in]    addr        Remote peer fi_addr_t
 * @param[in]    prov_errno  EFA provider * error code(must be positive)
 * @param[out]   err_msg     Pointer to the address of error message written by
 * this function
 * @param[in,out] buflen     On input, the capacity of err_msg in bytes. On
 * output, the byte length of the message written.
 * The message could be truncated to fit the input capacity.
 * @return       A status code. 0 if the error data was written successfully,
 * otherwise a negative FI error code.
 */
static inline int efa_write_error_msg(struct efa_base_ep *ep, fi_addr_t addr,
				      int prov_errno, char *err_msg,
				      size_t *buflen)
{
	char ep_addr_str[OFI_ADDRSTRLEN] = {0}, peer_addr_str[OFI_ADDRSTRLEN] = {0};
	char peer_host_id_str[EFA_HOST_ID_STRING_LENGTH + 1] = {0};
	char local_host_id_str[EFA_HOST_ID_STRING_LENGTH + 1] = {0};
	const char *base_msg = efa_strerror(prov_errno);

	size_t len = 0;
	uint64_t local_host_id;

	size_t buflen_in = *buflen;

	len = sizeof(ep_addr_str);
	efa_base_ep_raw_addr_str(ep, ep_addr_str, &len);
	len = sizeof(peer_addr_str);
	efa_base_ep_get_peer_raw_addr_str(ep, addr, peer_addr_str, &len);

	local_host_id = efa_get_host_id(efa_env.host_id_file);
	if (!local_host_id ||
	    EFA_HOST_ID_STRING_LENGTH != snprintf(local_host_id_str,
						  EFA_HOST_ID_STRING_LENGTH + 1,
						  "i-%017lx", local_host_id)) {
		strcpy(local_host_id_str, "N/A");
	}

	/* efa-raw cannot get peer host id without a handshake */
	strcpy(peer_host_id_str, "N/A");

	int ret = snprintf(err_msg, buflen_in,
			   "%s My EFA addr: %s My host id: %s Peer EFA addr: "
			   "%s Peer host id: %s",
			   base_msg, ep_addr_str, local_host_id_str,
			   peer_addr_str, peer_host_id_str);

	if (ret < 0) {
		return -FI_EINVAL;
	}
	*buflen = MIN((size_t) ret + 1, buflen_in);

	return 0;
}

int efa_cq_poll_ibv_cq(ssize_t cqe_to_process, struct efa_ibv_cq *ibv_cq);
int efa_cq_trywait(struct efa_cq *cq);
int efa_cq_signal(struct fid_cq *cq_fid);
int efa_poll_events(struct efa_cq *cq, int timeout);
int efa_cq_control(struct fid *cq, int command, void *arg);
int efa_cq_signal_init(struct efa_cq *cq);
void efa_cq_signal_fini(struct efa_cq *cq);
void efa_cq_ack_events(struct efa_cq *cq);
int efa_cq_destroy_comp_channel(struct efa_cq *cq);

/**
 * @brief Invalidate stale cur_wq pointer on a CQ if it references the given QP
 *
 * When a QP is about to be destroyed, any CQ that has cur_wq pointing into
 * that QP's work queue must be invalidated to prevent use-after-free during
 * the subsequent CQ drain.
 */
static inline void efa_cq_invalidate_cur_wq(struct efa_cq *cq, struct efa_qp *qp)
{
#if HAVE_EFA_DATA_PATH_DIRECT
	if (cq && cq->ibv_cq.data_path_direct_enabled &&
	    cq->ibv_cq.data_path_direct.cur_wq &&
	    cq->ibv_cq.data_path_direct.cur_qp == qp)
		cq->ibv_cq.data_path_direct.cur_wq = NULL;
#endif
}

#endif /* end of _EFA_CQ_H*/
