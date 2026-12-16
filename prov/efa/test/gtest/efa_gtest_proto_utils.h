/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All
 * rights reserved. */

/* C-linkage bridge for the rdm protocol interface tests.
 * See efa_gtest_common_helpers.h for why this exists. */

#ifndef EFA_GTEST_PROTO_UTILS_H
#define EFA_GTEST_PROTO_UTILS_H

#include <rdma/fabric.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EFA_TEST_PROTO_MAX_PKES 16

/* A message needing more than one REQ packet but still fitting inside them. */
#define EFA_TEST_PROTO_MEDIUM_LEN 16384

struct efa_test_proto_rx_callback_result {
	ssize_t after_robuf_ret;
	ssize_t unexpected_match_ret;
};

void efa_test_proto_callbacks_preserve_return_values(
	struct efa_test_proto_rx_callback_result *out);

/** @brief Whether @p len is above one eager packet and within the medium
 * threshold on the selected device. */
int efa_test_proto_medium_len_in_band(struct fid_ep *ep, size_t len);

struct efa_test_proto_plan_result {
	ssize_t ret;
	size_t pkt_entry_cnt;
	size_t data_sizes[EFA_TEST_PROTO_MAX_PKES];
};

/**
 * @brief Drive efa_proto_medium_plan_tx_pkes() on a mock txe.
 *
 * A mock txe is what makes the interface and the message length free
 * variables, including an interface this host has no memory for.
 *
 * @param[in]	iface		interface the source descriptor reports
 * @param[in]	align128	request 128 byte send/recv alignment on the ep
 * @param[in]	leave_one_tx_pkt  exhaust the ep's TX ops down to one
 * @return	0 if @p out was filled, negative on setup failure
 */
int efa_test_proto_medium_plan(struct fid_ep *ep, struct fid_av *av,
			       enum fi_hmem_iface iface, int align128,
			       size_t total_len, int leave_one_tx_pkt,
			       struct efa_test_proto_plan_result *out);

struct efa_test_proto_construct_result {
	ssize_t ret;
	int selected_medium;
	int txe_filled;
	int req_pkt_type;
	size_t total_len;
	size_t pke_cnt;
	size_t callbacks_set;
	size_t ope_backrefs_set;
	uint64_t msg_lengths[EFA_TEST_PROTO_MAX_PKES];
	uint64_t seg_offsets[EFA_TEST_PROTO_MAX_PKES];
	size_t payload_sizes[EFA_TEST_PROTO_MAX_PKES];
};

/**
 * @brief Run selection, txe fill and construct_tx_pkes() the way
 * efa_proto_msg_generic_send() does, and report the packets built.
 */
int efa_test_proto_medium_construct(struct fid_ep *ep, struct fid_av *av,
				    struct fid_domain *domain,
				    struct efa_test_proto_construct_result *out);

/**
 * @brief Construct twice on one txe, as the pre-handshake repost does.
 */
int efa_test_proto_medium_construct_repost(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	struct efa_test_proto_construct_result *first,
	struct efa_test_proto_construct_result *second);

struct efa_test_proto_completion_result {
	size_t pke_cnt;
	uint64_t total_len;
	size_t ope_list_after_send;
	size_t payload_sizes[EFA_TEST_PROTO_MAX_PKES];
	uint64_t bytes_acked_after[EFA_TEST_PROTO_MAX_PKES];
	size_t ope_list_after[EFA_TEST_PROTO_MAX_PKES];
};

/**
 * @brief fi_send a medium message, then drive each packet's send completion
 * callback in turn. The caller must arm efa_qp_post_send.
 */
int efa_test_proto_medium_completion(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	struct efa_test_proto_completion_result *out);

struct efa_test_proto_zero_copy_result {
	size_t pke_cnt;
	size_t ope_list_after_send;
	int send_to_user_recv_qp;
	int has_no_base_hdr;
	size_t pkt_size;
	size_t payload_size;
	int handler_set;
	int req_pkt_type;
	int expected_req_pkt_type;
	size_t ope_list_after_completion;
	ssize_t cq_readerr_after_completion;
};

int efa_test_zero_copy_send_end_to_end(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain, struct efa_test_proto_zero_copy_result *out);

struct efa_test_proto_peer_abort_result {
	size_t pke_cnt;
	int req_pkt_type_is_rtm;
	int abort_pending_after_error;
	int emitted_after_error;
	ssize_t readerr_after_error;
	int emitted_after[EFA_TEST_PROTO_MAX_PKES];
	ssize_t readerr_after[EFA_TEST_PROTO_MAX_PKES];
	size_t ope_list_after_data;
	ssize_t readerr_after_data;
	size_t ope_list_final;
	ssize_t readerr_final;
	int final_err;
	int final_prov_errno;
};

/**
 * @brief fi_send a medium message, cancel its source MR, then complete every
 * data WR successfully and finally the PEER_ERROR_PKT. The caller must arm
 * efa_qp_post_send.
 */
int efa_test_proto_medium_peer_abort(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain,
	struct efa_test_proto_peer_abort_result *out);

/** @brief prov_errno a peer/MR abort reports. */
int efa_test_proto_peer_abort_prov_errno(void);

/** @brief EFA_PROTO_MEDIUM_MSGRTM_PKT, whose enum is not includable from C++. */
int efa_test_proto_medium_msgrtm_pkt_type(void);

#define EFA_TEST_PROTO_LARGE_LEN 131072
#define EFA_TEST_PROTO_RUNT_SIZE 32768

/** @brief Whether EFA_TEST_PROTO_LARGE_LEN is too large for eager and medium. */
int efa_test_proto_large_len_beyond_medium(struct fid_ep *ep);

/** @brief Whether the selected device can do RDMA read. */
int efa_test_proto_device_supports_rdma_read(void);

/**
 * @brief Save the host hmem settings and device generation that the protocol
 * tests override.
 */
void efa_test_proto_save_globals(void);

/** @brief Restore what efa_test_proto_save_globals() saved. */
void efa_test_proto_restore_globals(void);

struct efa_test_proto_select_result {
	ssize_t ret;
	/** Name of the protocol selection picked, empty when it picked none. */
	char proto_name[32];
	/** Whether selection asked the peer for its handshake. */
	int handshake_requested;
};

/**
 * @brief Select a send protocol for an EFA_TEST_PROTO_LARGE_LEN byte host
 * message.
 *
 * @param[in]	read_peer	peer advertises RDMA read on a matching device
 * @param[in]	runt_size	host runt size, used when @p read_peer is set
 * @param[in]	with_desc	pass the registered descriptor; without it the
 *				MR cache is disabled for the selection
 * @param[in]	flags		send flags
 * @return	0 if @p out was filled, negative on setup failure
 */
int efa_test_proto_select(struct fid_ep *ep, struct fid_av *av,
			  struct fid_domain *domain, int read_peer,
			  size_t runt_size, int with_desc, uint64_t flags,
			  struct efa_test_proto_select_result *out);

/**
 * @brief Run efa_proto_ep_use_p2p_for_iovs() on a host iov followed by a
 * CUDA iov.
 *
 * @param[in]	cuda_p2p	whether the device supports p2p for CUDA
 * @param[in]	p2p_opt		the endpoint's FI_OPT_FI_HMEM_P2P setting
 */
int efa_test_proto_use_p2p_for_host_and_cuda(struct fid_ep *ep, bool cuda_p2p,
					     int p2p_opt);

enum efa_test_proto_op {
	EFA_TEST_PROTO_OP_SEND,
	EFA_TEST_PROTO_OP_WRITE,	/* emulated or device write */
	EFA_TEST_PROTO_OP_READ,		/* emulated or device read */
};

/**
 * @brief Run protocol selection for a transfer of @len bytes from two iovs,
 * one of which may stand in for device memory. A device write or read selects
 * no protocol, so proto_name is empty for it.
 *
 * @param[in]	dev_iface	memory interface of the device iov
 * @param[in]	dev_iov		index of the device iov, or -1 for two host iovs
 * @param[in]	dev_p2p		whether the device supports p2p for @dev_iface
 * @param[in]	len		transfer length, at most EFA_TEST_PROTO_LARGE_LEN
 */
int efa_test_proto_select_multi_iov(struct fid_ep *ep, struct fid_av *av,
				    struct fid_domain *domain, int read_peer,
				    enum efa_test_proto_op op,
				    enum fi_hmem_iface dev_iface, int dev_iov,
				    bool dev_p2p, uint64_t flags, size_t len,
				    struct efa_test_proto_select_result *out);

/**
 * @brief efa_test_proto_select_multi_iov() for a 128 byte send with device
 * p2p, before the peer's handshake.
 */
int efa_test_proto_select_multi_iov_before_handshake(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	enum fi_hmem_iface dev_iface, int dev_iov,
	struct efa_test_proto_select_result *out);

int efa_test_proto_force_select_send(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	const char *forced, struct efa_test_proto_select_result *out);

#define EFA_TEST_PROTO_BOUNDS_LEN 64

/* Host bounds set up for an EFA_TEST_PROTO_BOUNDS_LEN byte transfer */
enum efa_test_proto_bounds_case {
	EFA_TEST_PROTO_BOUNDS_OVERLAP,		/* eager and medium both take it */
	EFA_TEST_PROTO_BOUNDS_MEDIUM_MIN,	/* eager.MAX below it, medium.MIN at it */
	EFA_TEST_PROTO_BOUNDS_GAP,		/* no send protocol takes it */
	EFA_TEST_PROTO_BOUNDS_INJECT,		/* FI_INJECT, eager.MAX below it */
	EFA_TEST_PROTO_BOUNDS_WRITE_GAP,	/* eager_write.MAX below a one-packet write */
	EFA_TEST_PROTO_BOUNDS_WRITE_INJECT,	/* FI_INJECT emulated write, eager_write.MAX below it */
};

/**
 * @brief Select a protocol for @p test_case. The caller restores the bounds
 * with efa_test_proto_restore_globals().
 */
int efa_test_proto_bounds_select(struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain, enum efa_test_proto_bounds_case test_case, struct efa_test_proto_select_result *out);

/**
 * @brief Run protocol selection for a large send before the peer's handshake.
 *
 * @param[in]	forced	name of the protocol to force, or NULL for none
 */
int efa_test_proto_select_before_handshake(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	int homogeneous_peers, const char *forced,
	struct efa_test_proto_select_result *out);

struct efa_test_proto_longread_construct_result {
	ssize_t ret;
	int selected;
	size_t pke_cnt;
	int req_pkt_type;
	int expected_req_pkt_type;
	int handler_set;
	int ope_set;
	size_t payload_size;
	uint64_t msg_length;
	uint64_t total_len;
	uint32_t send_id;
	uint32_t tx_id;
	uint32_t read_iov_count;
	size_t iov_count;
	uint64_t read_iov_addr;
	uint64_t buf_addr;
	uint64_t read_iov_len;
	uint64_t buf_len;
	uint64_t read_iov_key;
	uint64_t mr_key;
	size_t pkt_size;
	size_t expected_pkt_size;
};

/** @brief Select long read, fill the txe and construct its REQ. */
int efa_test_longread_construct_builds_one_pke(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	struct efa_test_proto_longread_construct_result *out);

struct efa_test_proto_repeat_result {
	ssize_t first_ret;
	ssize_t second_ret;
	int selected;
	size_t first_pke_cnt;
	size_t second_pke_cnt;
	int first_req_pkt_type;
	int second_req_pkt_type;
	uint64_t total_len;
	uint64_t second_msg_length;
	size_t first_payload_size;
	size_t second_payload_size;
	uint64_t first_seg_offsets[EFA_TEST_PROTO_MAX_PKES];
	uint64_t second_seg_offsets[EFA_TEST_PROTO_MAX_PKES];
	uint64_t first_bytes_runt;
	uint64_t second_bytes_runt;
	uint64_t bytes_sent_after_first_hook;
	uint64_t bytes_sent_after_second_hook;
	int read_msg_counted_after_first_hook;
	int64_t read_msg_in_flight_after_first_hook;
	int64_t read_msg_in_flight_after_second_hook;
	/** Protocol a second send picks while the first one is in flight. */
	char next_proto_name[32];
};

/**
 * @brief Construct the long read REQ twice on one txe, running the post-send
 * hook after each attempt.
 */
int efa_test_longread_construct_is_repeatable(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	struct efa_test_proto_repeat_result *out);

/**
 * @brief Construct the runt read REQs twice on one txe, running the post-send
 * hook after each attempt, then select a protocol for a second send.
 */
int efa_test_runtread_construct_is_repeatable(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	struct efa_test_proto_repeat_result *out);

struct efa_test_proto_longcts_construct_result {
	ssize_t ret;
	int selected;
	size_t pke_cnt;
	int req_pkt_type;
	int expected_req_pkt_type;
	int handler_set;
	int ope_set;
	size_t payload_size;
	uint64_t msg_length;
	uint64_t total_len;
	uint32_t send_id;
	uint32_t tx_id;
	uint32_t credit_request;
	uint32_t expected_credit_request;
};

/** @brief Select long CTS, fill the txe and construct its REQ. */
int efa_test_longcts_construct_builds_one_pke(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	struct efa_test_proto_longcts_construct_result *out);

/**
 * @brief Construct the long CTS REQ twice on one txe, running the post-send
 * hook after each attempt.
 */
int efa_test_longcts_construct_is_repeatable(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	struct efa_test_proto_repeat_result *out);

struct efa_test_proto_longcts_peer_abort_result {
	size_t pke_cnt;
	int handler_set;
	int req_pkt_type;
	int expected_req_pkt_type;
	size_t payload_size;
	uint64_t total_len;
	int abort_pending_after_error;
	int emitted_after_error;
	ssize_t readerr_after_error;
	int emitted_after_req;
	size_t ope_list_after_req;
	ssize_t readerr_after_req;
	ssize_t readerr_final;
	int final_err;
	int final_prov_errno;
	ssize_t readerr_after_final;
	size_t ope_list_final;
};

/**
 * @brief fi_send a long CTS message, cancel its source MR, complete the REQ
 * successfully and then the PEER_ERROR_PKT. The caller must arm
 * efa_qp_post_send.
 */
int efa_test_longcts_peer_abort_completes_txe_once(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain,
	struct efa_test_proto_longcts_peer_abort_result *out);

struct efa_test_proto_read_nack_result {
	size_t runt_pke_cnt;
	int runt_req_pkt_type;
	int expected_runt_req_pkt_type;
	int read_msg_counted_before;
	uint64_t bytes_sent_before;
	uint64_t bytes_runt;
	uint64_t total_len;
	int switched_on_nack;
	uint32_t old_tx_id;
	int old_tx_id_live;
	int new_tx_id_live;
	int read_nack_flag;
	int proto_is_longcts;
	int req_pkt_type;
	int expected_req_pkt_type;
	int read_msg_counted_after;
	int64_t read_msg_in_flight_after;
	size_t req_pke_cnt;
	int req_handler_set;
	int req_ope_set;
	size_t req_payload_size;
	uint64_t bytes_sent_after;
	uint64_t bytes_acked_after;
	int hdr_type;
	int hdr_read_nack_flag;
	uint32_t hdr_msg_id;
	uint32_t msg_id;
	uint64_t hdr_msg_length;
	uint32_t hdr_send_id;
	uint32_t tx_id;
	size_t ope_list_after_completions;
	ssize_t cq_read_after_completions;
};

/**
 * @brief fi_send a runt read message, or a long read message when runt_size
 * is 0, deliver a READ_NACK for it before or after its REQ packets complete,
 * and drain every send completion. The caller must arm efa_qp_post_send.
 */
int efa_test_longcts_read_nack_continues_in_api_path(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain, size_t runt_size,
	bool nack_after_runt_completions,
	struct efa_test_proto_read_nack_result *out);

struct efa_test_proto_read_nack_write_result {
	size_t rtw_pke_cnt;
	int rtw_req_pkt_type;
	int expected_rtw_req_pkt_type;
	int proto_was_longread_write;
	int switched_on_nack;
	uint32_t old_tx_id;
	int old_tx_id_live;
	int new_tx_id_live;
	int read_nack_flag;
	int proto_is_longcts_write;
	int req_pkt_type;
	int expected_req_pkt_type;
	size_t req_pke_cnt;
	int req_handler_set;
	int req_ope_set;
	int hdr_type;
	uint64_t hdr_msg_length;
	uint32_t hdr_send_id;
	uint32_t hdr_rma_iov_count;
	uint64_t hdr_rma_iov_addr;
	uint64_t hdr_rma_iov_len;
	uint64_t hdr_rma_iov_key;
	uint64_t total_len;
	uint64_t rma_addr;
	uint64_t rma_key;
	uint32_t tx_id;
	size_t ope_list_after_completions;
	ssize_t cq_read_after_completions;
};

/**
 * @brief fi_write a long read write, deliver a READ_NACK for it before or
 * after its RTW packet completes, and drain every send completion. The
 * caller must arm efa_qp_post_send.
 */
int efa_test_longread_write_read_nack_continues(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain, bool nack_after_rtw_completion,
	struct efa_test_proto_read_nack_write_result *out);

struct efa_test_proto_read_nack_req_result {
	ssize_t ret;
	size_t pke_cnt;
	int handler_set;
	size_t payload_size;
	int hdr_type;
	int expected_hdr_type;
	int hdr_read_nack_flag;
	size_t ope_list_after_ctsdata;
	ssize_t cq_read_after_ctsdata;
	size_t ope_list_after_req;
	ssize_t cq_read_after_req;
	int cq_entry_is_send;
};

/**
 * @brief Construct a read NACK long CTS REQ, complete a CTSDATA packet that
 * acks all the data while the REQ is in flight, then complete the REQ.
 */
int efa_test_longcts_read_nack_req_completes_txe_last(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain,
	struct efa_test_proto_read_nack_req_result *out);

struct efa_test_proto_rma_handshake_result {
	ssize_t ret;
	size_t queued_cnt_before;
	int queued_before;
	int proto_pending_before;
	size_t queued_cnt_after;
	int queued_list_empty_after;
	int proto_chosen;
	int req_pkt_type;
	int expected_req_pkt_type;
};

/**
 * @brief Post a 64 byte RMA write, or read, to a peer whose handshake has not
 * arrived, then deliver the handshake and progress the endpoint's queues. The
 * peer supports no device RMA, so the RMA takes an emulated protocol. The
 * caller must arm efa_qp_post_send.
 */
int efa_test_rma_chooses_protocol_after_handshake(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain, bool read,
	struct efa_test_proto_rma_handshake_result *out);

struct efa_test_proto_rma_long_handshake_result {
	ssize_t ret;
	int queued_before;
	int queued_list_empty_after;
	int proto_chosen;
	int progress_cleared;
};

/**
 * @brief Post a long RMA write, or read, to a peer whose handshake has not
 * arrived, into a txe slot filled with nonzero bytes, then deliver the
 * handshake and progress the endpoint's queues. The peer supports no device
 * RMA, so the RMA takes long CTS write or long CTS read in place.
 * progress_cleared tells whether the txe's sender or receiver holds only what
 * posting its REQ wrote. The caller must arm efa_qp_post_send.
 */
int efa_test_rma_long_after_handshake_clears_progress(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain, bool read,
	struct efa_test_proto_rma_long_handshake_result *out);

struct efa_test_proto_rma_device_read_result {
	ssize_t ret;
	int queued_before;
	int after_rma_cleared;
	int queued_list_empty_after;
	int device_read;
	int no_local_read_pkt;
};

/**
 * @brief Post a 64 byte read to a peer whose handshake has not arrived, into
 * a txe slot filled with nonzero bytes, then deliver a handshake that allows
 * a device read and progress the endpoint's queues. after_rma_cleared tells
 * whether the space after the waiting read's rma group was cleared. The
 * caller must arm efa_qp_post_send and efa_qp_post_read.
 */
int efa_test_rma_device_read_after_handshake(
	struct fid_ep *ep, struct fid_av *av, struct fid_cq *cq,
	struct fid_domain *domain,
	struct efa_test_proto_rma_device_read_result *out);

struct efa_test_proto_rma_choice_error_result {
	ssize_t ret;
	int expected_ret;
	int slot_returned;
	size_t ope_list_after;
};

/**
 * @brief Post an RMA write, or read, whose protocol cannot be chosen: its
 * buffer is CUDA memory without p2p, and p2p is required.
 */
int efa_test_rma_choice_error_frees_txe(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	bool read, struct efa_test_proto_rma_choice_error_result *out);

struct efa_test_proto_rtw_read_nack_result {
	size_t ope_list_after_nack_post;
	size_t ope_list_after_nack_send;
	int nack_is_read_nack;
	uint32_t nack_send_id;
};

/**
 * @brief Receive a LONGREAD RTW for a target buffer the device cannot reach
 * peer to peer, so the receiver posts a READ_NACK, then complete the NACK's
 * send. The caller must arm efa_qp_post_send and save the posted wr_id into
 * @p wr_id.
 */
int efa_test_longread_write_read_nack_releases_rxe(
	struct fid_ep *ep, struct fid_av *av, struct fid_domain *domain,
	const uintptr_t *wr_id,
	struct efa_test_proto_rtw_read_nack_result *out);

#ifdef __cplusplus
}
#endif

#endif /* EFA_GTEST_PROTO_UTILS_H */
