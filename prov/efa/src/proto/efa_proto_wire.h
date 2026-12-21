/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#ifndef _EFA_PROTO_WIRE_H
#define _EFA_PROTO_WIRE_H

#include <assert.h>
#include <stddef.h>

/*
 * This header file contains constants, flags and data structures
 * that are defined in EFA proto protocol v4. Any change to this
 * header file can potentially break backward compatibility, thus
 * need to be reviewed with extra care.
 *
 * The section number in this file refers to the sections
 * in EFA proto protocol version 4.
 */

#define EFA_PROTO_VERSION	(4)

/*
 * Extra Feature/Request Flags (section 2.1)
 */
#define EFA_PROTO_EXTRA_FEATURE_RDMA_READ			BIT_ULL(0)
#define EFA_PROTO_EXTRA_FEATURE_DELIVERY_COMPLETE 	BIT_ULL(1)
#define EFA_PROTO_EXTRA_REQUEST_CONSTANT_HEADER_LENGTH	BIT_ULL(2)
#define EFA_PROTO_EXTRA_REQUEST_CONNID_HEADER		BIT_ULL(3)
#define EFA_PROTO_EXTRA_FEATURE_RUNT			BIT_ULL(4)
#define EFA_PROTO_EXTRA_FEATURE_RDMA_WRITE		BIT_ULL(5)
#define EFA_PROTO_EXTRA_FEATURE_READ_NACK		BIT_ULL(6)
#define EFA_PROTO_EXTRA_FEATURE_REQUEST_USER_RECV_QP	BIT_ULL(7)
#define EFA_PROTO_EXTRA_FEATURE_UNSOLICITED_WRITE_RECV	BIT_ULL(8)
#define EFA_PROTO_EXTRA_FEATURE_PEER_ERROR		BIT_ULL(9)
#define EFA_PROTO_NUM_EXTRA_FEATURE_OR_REQUEST		10
/*
 * The length of 64-bit extra_info array used in efa_proto_ep
 * and efa_proto_peer
 * 4 means 64*4=256 bits of extra features or requests
 */
#define EFA_PROTO_MAX_NUM_EXINFO				(4)

#define EFA_PROTO_HEADERLESS_PKT 0 /**< Sentinel value for headerless packets */

/*
 * Packet type ID of each packet type (section 1.3)
 *
 * Changing packet type ID would break backward compatiblity thus is strictly
 * prohibited.
 *
 * New packet types can be added with introduction of an extra feature
 * (section 2.1)
 */
#define EFA_PROTO_RETIRED_RTS_PKT		1
#define EFA_PROTO_RETIRED_CONNACK_PKT	2
#define EFA_PROTO_CTS_PKT			3
#define EFA_PROTO_CTSDATA_PKT		4
#define EFA_PROTO_READRSP_PKT		5
#define EFA_PROTO_RMA_CONTEXT_PKT		6
#define EFA_PROTO_EOR_PKT			7
#define EFA_PROTO_ATOMRSP_PKT 	        8
#define EFA_PROTO_HANDSHAKE_PKT		9
#define EFA_PROTO_RECEIPT_PKT 		10
#define EFA_PROTO_READ_NACK_PKT		11
#define EFA_PROTO_PEER_ERROR_PKT		12

#define EFA_PROTO_REQ_PKT_BEGIN		64
#define EFA_PROTO_BASELINE_REQ_PKT_BEGIN	64
#define EFA_PROTO_EAGER_MSGRTM_PKT	64
#define EFA_PROTO_EAGER_TAGRTM_PKT	65
#define EFA_PROTO_MEDIUM_MSGRTM_PKT	66
#define EFA_PROTO_MEDIUM_TAGRTM_PKT	67
#define EFA_PROTO_LONGCTS_MSGRTM_PKT	68
#define EFA_PROTO_LONGCTS_TAGRTM_PKT	69
#define EFA_PROTO_EAGER_RTW_PKT		70
#define EFA_PROTO_LONGCTS_RTW_PKT		71
#define EFA_PROTO_SHORT_RTR_PKT		72
#define EFA_PROTO_LONGCTS_RTR_PKT		73
#define EFA_PROTO_WRITE_RTA_PKT		74
#define EFA_PROTO_FETCH_RTA_PKT		75
#define EFA_PROTO_COMPARE_RTA_PKT		76
#define EFA_PROTO_BASELINE_REQ_PKT_END	77

#define EFA_PROTO_EXTRA_REQ_PKT_BEGIN	128
#define EFA_PROTO_LONGREAD_MSGRTM_PKT	128
#define EFA_PROTO_LONGREAD_TAGRTM_PKT	129
#define EFA_PROTO_LONGREAD_RTW_PKT	130
#define EFA_PROTO_READ_RTR_PKT		131

#define EFA_PROTO_DC_REQ_PKT_BEGIN	132
#define EFA_PROTO_DC_EAGER_MSGRTM_PKT 	133
#define EFA_PROTO_DC_EAGER_TAGRTM_PKT 	134
#define EFA_PROTO_DC_MEDIUM_MSGRTM_PKT 	135
#define EFA_PROTO_DC_MEDIUM_TAGRTM_PKT 	136
#define EFA_PROTO_DC_LONGCTS_MSGRTM_PKT  	137
#define EFA_PROTO_DC_LONGCTS_TAGRTM_PKT  	138
#define EFA_PROTO_DC_EAGER_RTW_PKT    	139
#define EFA_PROTO_DC_LONGCTS_RTW_PKT     	140
#define EFA_PROTO_DC_WRITE_RTA_PKT    	141
#define EFA_PROTO_DC_REQ_PKT_END		142

#define EFA_PROTO_RUNT_PKT_BEGIN		142
#define EFA_PROTO_RUNTCTS_MSGRTM_PKT	142
#define EFA_PROTO_RUNTCTS_TAGRTM_PKT	143
#define EFA_PROTO_RUNTCTS_RTW_PKT		144
#define EFA_PROTO_RUNTREAD_MSGRTM_PKT	145
#define EFA_PROTO_RUNTREAD_TAGRTM_PKT	146
#define EFA_PROTO_RUNTREAD_RTW_PKT	147
#define EFA_PROTO_RUNT_PKT_END		148
#define EFA_PROTO_EXTRA_REQ_PKT_END   	148

#define EFA_PROTO_ENSURE_HEADER_SIZE(hdr, size)	\
	static_assert(sizeof (struct hdr) == (size), #hdr " size check")

/*
 * Fields common to all packets.
 */
#define EFA_PROTO_BASE_HEADER()			\
	struct {				\
		uint8_t		type;		\
		uint8_t		version;	\
		uint16_t	flags;		\
	}

struct efa_proto_base_hdr {
	EFA_PROTO_BASE_HEADER();
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_base_hdr, 4);

/* Universal flags that can be applied on "efa_proto_base_hdr.flags".
 *
 * Universal flags start from the last bit and goes backwards.
 * Because "efa_proto_base_hdr.flags" is a 16-bits integer, the
 * last bit is the 15th bit.
 * Other than universal flags, each packet type defines its
 * own set of flags, which generally starts from the 0th bit
 * in "efa_proto_base_hdr.flags".
 */

/* indicate this packet has the sender connid */
#define EFA_PROTO_PKT_CONNID_HDR		BIT_ULL(15)

struct efa_rma_iov {
	uint64_t		addr;
	size_t			len;
	uint64_t		key;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_rma_iov, 24);

/*
 * @brief header format of CTS packet (Packet Type ID 3)
 *
 * CTS is used in long-CTS sub-protocols for flow control.
 *
 * It is sent from receiver to sender, and contains number of bytes
 * receiver is ready to receive.
 *
 * long-CTS is used not only by two-sided communication but also
 * by emulated write and emulated read protocols.
 *
 * In emulated write, requester is sender, and responder is receiver.
 *
 * In emulated read, requester is receiver, and responder is sender.
 */
struct efa_proto_cts_hdr {
	EFA_PROTO_BASE_HEADER();
	union {
		uint32_t connid; /* sender connection ID, set when EFA_PROTO_PKT_CONNID_HDR is on */
		uint32_t padding; /* otherwise, a padding space to 8 bytes */
	};
	uint32_t send_id; /* ID of the send opertaion on sender side */
	uint32_t recv_id; /* ID of the receive operatin on receive side */
	uint64_t recv_length; /* number of bytes receiver is ready to receive */
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_cts_hdr, 24);

/* this flag is to indicated the CTS is the response of a RTR packet */
#define EFA_PROTO_CTS_READ_REQ		BIT_ULL(7)


/*
 * @brief optional connid header for DATA packet
 */
struct efa_proto_ctsdata_opt_connid_hdr {
	uint32_t connid;
	uint32_t padding;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_ctsdata_opt_connid_hdr, 8);

/*
 * @brief header format of CTSDATA packet header (Packet Type ID 4)
 *
 * DATA is used in long-CTS sub-protocols.
 *
 * It is sent from sender to receiver, and contains a segment
 * of application data.
 *
 * long-CTS is used not only by two-sided communication but also
 * by emulated write and emulated read protocols.
 *
 * In emulated write, requester is sender, and responder is receiver.
 *
 * In emulated read, requester is receiver, and responder is sender.
 */
struct efa_proto_ctsdata_hdr {
	EFA_PROTO_BASE_HEADER();
	uint32_t recv_id; /* ID of the receive operation on receiver */
	uint64_t seg_length;
	uint64_t seg_offset;
	/* optional connid header, present when EFA_PROTO_PKT_CONNID_HDR is on */
	struct efa_proto_ctsdata_opt_connid_hdr connid_hdr[0];
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_ctsdata_hdr, 24);

/*
 *  @brief READRSP packet header (Packet Type ID 5)
 *
 *  READRSP is sent from read responder to read requester, and it contains
 *  application data.
 */
struct efa_proto_readrsp_hdr {
	EFA_PROTO_BASE_HEADER();
	union {
		uint32_t connid; /* sender connection ID, set when EFA_PROTO_PKT_CONNID_HDR is on */
		uint32_t padding; /* otherwise, a padding space to 8 bytes boundary */
	};
	uint32_t recv_id; /* ID of the receive operation on the read requester, from rtr packet */
	uint32_t send_id; /* ID of the send operation on the read responder, will be included in CTS packet */
	uint64_t seg_length;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_readrsp_hdr, 24);

struct efa_proto_readrsp_pkt {
	struct efa_proto_readrsp_hdr hdr;
	char data[];
};

/*
 * RMA Context pkt (Packe Type ID 6) is a special type
 * of packet. It is used as the context of an RMA
 * operatation, thus is not sent over wire. Therefore
 * its header format is not part of protocol. In doc,
 * the packet type ID 6 is marked as reserved
 */

/*
 * @brief format of the EOR packet. (Packet Type ID 7)
 *
 * EOR packet is used in long-read sub-protocols, which is
 * part of the extra request: RDMA read based data transfer.
 *
 * It is sent from receiver to sender, to notify
 * the finish of data transfer.
 *
 * long-read is used not only by two-sided communication but also
 * by emulated write.
 *
 * In emulated write, requester is sender, and responder is receiver.
 */
struct efa_proto_eor_hdr {
	EFA_PROTO_BASE_HEADER();
	uint32_t send_id; /* ID of the send operation on sender */
	uint32_t recv_id; /* ID of the receive operation on receiver */
	union {
		uint32_t connid; /* sender connection ID, optional, set whne EFA_PROTO_PKT_CONNID_HDR is on */
		uint32_t padding; /* otherwise, a padding space to 8 bytes boundary */
	};
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_eor_hdr, 16);

/*
 * @brief format of the read NACK packet. (Packet Type ID 11)
 *
 */
struct efa_proto_read_nack_hdr {
	EFA_PROTO_BASE_HEADER();
	uint32_t send_id; /* ID of the send operation on sender */
	uint32_t recv_id; /* ID of the receive operation on receiver */
	union {
		uint32_t connid; /* sender connection ID, optional, set whne EFA_PROTO_PKT_CONNID_HDR is on */
		uint32_t padding; /* otherwise, a padding space to 8 bytes boundary */
	};
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_read_nack_hdr, 16);

/*
 * @brief format of the peer error packet. (Packet Type ID 12)
 *
 * PEER_ERROR is a bidirectional control packet telling the remote peer this
 * side is abandoning an in-flight two-sided protocol step. It carries only
 * identifiers, never a verdict about what the remote must do: a device TX
 * error can fire while the data still arrives at the peer, so only the
 * receiving side's local state can decide the outcome. msg_id (with the
 * packet's source peer) always uniquely names the transfer. op_id is an
 * optional ope id owned by the packet's receiver that avoids a linear msg_id
 * search. It holds EFA_PROTO_OPE_ID_INVALID when the emitter knows no id, and
 * is usable only when it still resolves to the ope that created it.
 */
struct efa_proto_peer_error_hdr {
	EFA_PROTO_BASE_HEADER();
	uint32_t msg_id;      /* per-peer msg_id of the aborted transfer (always valid) */
	uint32_t op_id;       /* peer-owned ope id, or EFA_PROTO_OPE_ID_INVALID */
	uint32_t emitter_ope_type; /* enum efa_proto_ope_type of the emitting side: EFA_PROTO_TXE (1) or EFA_PROTO_RXE (2) */
	uint32_t prov_errno;  /* the prov_errno that triggered the abort, for logging */
	union {
		uint32_t connid;  /* set when EFA_PROTO_PKT_CONNID_HDR is on */
		uint32_t padding;
	};
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_peer_error_hdr, 24);

/**
 * @brief header format of ATOMRSP packet. (Packet Type ID 8)
 * ATOMRSP packet is used in emulated fetch/compare atomic sub-protocol.
 *
 * It is sent from responder to requester, which contains the response
 * to a fetch/compare atomic request
 */
struct efa_proto_atomrsp_hdr {
	EFA_PROTO_BASE_HEADER();
	union {
		uint32_t connid; /* sender connid. set when EFA_PROTO_PKT_CONNID_HDR is on in flags */
		uint32_t padding; /* otherwise, a padding space to 8 bytes boundary */
	};
	uint32_t reserved;
	uint32_t recv_id;
	uint64_t seg_length;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_atomrsp_hdr, 24);

struct efa_proto_atomrsp_pkt {
	struct efa_proto_atomrsp_hdr hdr;
	char data[];
};

/**
 * @brief header format of a HANDSHAKE packet
 *
 * HANDSHAKE packet is used in the handshake sub-protocol.
 *
 * Upon receiving 1st packet from a peer, an endpoint will
 * send a HANDSHAKE packet back, which contains its capablity bits
 */
struct efa_proto_handshake_hdr {
	EFA_PROTO_BASE_HEADER();
	/* nextra_p3 is number of members in extra_info plus 3.
	 * The "p3" part was introduced for backward compatibility.
	 * See protocol v4 document section 2.1 for detail.
	 */
	uint32_t nextra_p3;
	uint64_t extra_info[0];
};

/* indicate this package has the sender host id */
#define EFA_PROTO_HANDSHAKE_HOST_ID_HDR		BIT_ULL(0)
#define EFA_PROTO_HANDSHAKE_DEVICE_VERSION_HDR	BIT_ULL(1)
#define EFA_PROTO_HANDSHAKE_USER_RECV_QP_HDR	BIT_ULL(2)
#define EFA_PROTO_HANDSHAKE_HMEM_P2P_HDR		BIT_ULL(3)

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_handshake_hdr, 8);

struct efa_proto_handshake_opt_connid_hdr {
	union {
		uint32_t connid;
		uint64_t padding;
	};
};

struct efa_proto_handshake_opt_host_id_hdr {
	uint64_t host_id;
};

struct efa_proto_handshake_opt_device_version_hdr {
	union {
		uint32_t device_version;
		uint64_t reserved;
	};
};

struct efa_proto_handshake_opt_user_recv_qp_hdr {
	uint32_t qpn;
	uint32_t qkey;
};

/**
 * @brief Optional handshake header advertising HMEM p2p capability.
 *
 * p2p_supported = 1 means the peer's buffers can be accessed by the NIC
 * directly. This covers all operations posted to the NIC, including RDMA
 * read/write sources and targets.
 * p2p_supported = 0 means the peer has accelerator memory (FI_HMEM) without p2p
 * support, so operations posted directly to the NIC involving that peer's
 * buffers may fail.
 */
struct efa_proto_handshake_opt_hmem_cap_hdr {
	union {
		struct {
			uint8_t p2p_supported;
		};
		uint64_t reserved;
	};
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_handshake_opt_connid_hdr, 8);
EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_handshake_opt_host_id_hdr, 8);
EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_handshake_opt_device_version_hdr, 8);
EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_handshake_opt_user_recv_qp_hdr, 8);
EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_handshake_opt_hmem_cap_hdr, 8);

/* @brief header format of RECEIPT packet */
struct efa_proto_receipt_hdr {
	EFA_PROTO_BASE_HEADER();
	uint32_t tx_id;
	uint32_t msg_id;
	union {
		uint32_t connid; /* sender connection ID, set when EFA_PROTO_PKT_CONNID_HDR is on */
		uint32_t padding; /* otherwise, a padding space to 8 bytes */
	};
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_receipt_hdr, 16);

/*
 * The following are REQ packets related constants, flags
 * and data structures.
 *
 * REQ packets can be classifed into 4 categories (section 3.1):
 *    RTM (Request To Message) is used by message
 *    RTW (Request To Write) is used by RMA write
 *    RTR (Request To Read) is used by RMA read
 *    RTA (Request To Atomic) is used by Atomic
 */


/*
 * REQ Packets common Header Flags (section 3.1)
 */
#define EFA_PROTO_REQ_OPT_RAW_ADDR_HDR	BIT_ULL(0)
#define EFA_PROTO_REQ_OPT_CQ_DATA_HDR	BIT_ULL(1)
#define EFA_PROTO_REQ_MSG			BIT_ULL(2)
#define EFA_PROTO_REQ_TAGGED		BIT_ULL(3)
#define EFA_PROTO_REQ_RMA			BIT_ULL(4)
#define EFA_PROTO_REQ_ATOMIC		BIT_ULL(5)

/* Same as EFA_PROTO_OPE_READ_NACK in efa_proto_ope.h */
#define EFA_PROTO_REQ_READ_NACK	BIT_ULL(13)

/*
 * optional headers for REQ packets
 */
struct efa_proto_req_opt_raw_addr_hdr {
	uint32_t addr_len;
	char raw_addr[0];
};

struct efa_proto_req_opt_cq_data_hdr {
	uint64_t cq_data;
};

struct efa_proto_req_opt_connid_hdr {
	uint32_t connid; /* sender's connection ID */
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_req_opt_raw_addr_hdr, 4);
EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_req_opt_cq_data_hdr, 8);
EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_req_opt_connid_hdr, 4);

#define EFA_PROTO_REQ_OPT_HDR_ALIGNMENT 8
#define EFA_PROTO_REQ_OPT_RAW_ADDR_HDR_SIZE (((sizeof(struct efa_proto_req_opt_raw_addr_hdr) + EFA_EP_ADDR_LEN - 1)/EFA_PROTO_REQ_OPT_HDR_ALIGNMENT + 1) * EFA_PROTO_REQ_OPT_HDR_ALIGNMENT)

/*
 * Base header for all RTM packets
 */
#define EFA_PROTO_RTM_BASE_HEADER()		\
	struct {				\
		EFA_PROTO_BASE_HEADER();	\
		uint32_t	msg_id;		\
	}

struct efa_proto_rtm_base_hdr {
	EFA_PROTO_RTM_BASE_HEADER();
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_rtm_base_hdr, 8);

/**
 * @brief header format of EAGER_MSGRTM packet (Packet Type ID 64)
 */
struct efa_proto_eager_msgrtm_hdr {
	struct efa_proto_rtm_base_hdr hdr;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_eager_msgrtm_hdr, 8);

/**
 * @brief header format of EAGER_TAGRTM packet (Packet Type ID 65)
 */
struct efa_proto_eager_tagrtm_hdr {
	struct efa_proto_rtm_base_hdr hdr;
	uint64_t tag;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_eager_tagrtm_hdr, 16);

struct efa_proto_medium_rtm_base_hdr {
	struct efa_proto_rtm_base_hdr hdr;
	uint64_t msg_length;
	uint64_t seg_offset;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_medium_rtm_base_hdr, 24);

/**
 * @brief header format of MEDIUM_MSGRTM packet (Packet Type ID 66)
 */
struct efa_proto_medium_msgrtm_hdr {
	struct efa_proto_medium_rtm_base_hdr hdr;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_medium_msgrtm_hdr, 24);

/**
 * @brief header format of MEDIUM_TAGRTM packet (Packet Type ID 67)
 */
struct efa_proto_medium_tagrtm_hdr {
	struct efa_proto_medium_rtm_base_hdr hdr;
	uint64_t tag;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_medium_tagrtm_hdr, 32);

struct efa_proto_longcts_rtm_base_hdr {
	struct efa_proto_rtm_base_hdr hdr;
	uint64_t msg_length;
	uint32_t send_id;
	uint32_t credit_request;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_longcts_rtm_base_hdr, 24);

/**
 * @brief header format of LONGCTS_MSGRTM packet (Packet Type ID 68)
 */
struct efa_proto_longcts_msgrtm_hdr {
	struct efa_proto_longcts_rtm_base_hdr hdr;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_longcts_msgrtm_hdr, 24);

/**
 * @brief header format of LONGCTS_TAGRTM packet (Packet Type ID 69)
 */
struct efa_proto_longcts_tagrtm_hdr {
	struct efa_proto_longcts_rtm_base_hdr hdr;
	uint64_t tag;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_longcts_tagrtm_hdr, 32);

/*
 * Base header for all RTW packets.
 */
#define EFA_PROTO_RTW_BASE_HEADER()		\
	struct {				\
		EFA_PROTO_BASE_HEADER();	\
		uint32_t	rma_iov_count;	\
	}

struct efa_proto_rtw_base_hdr {
	EFA_PROTO_RTW_BASE_HEADER();
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_rtw_base_hdr, 8);

/**
 * @brief header format of EAGER_RTW packet (Packet Type ID 70)
 */
struct efa_proto_eager_rtw_hdr {
	EFA_PROTO_RTW_BASE_HEADER();
	struct efa_rma_iov rma_iov[0];
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_eager_rtw_hdr, 8);

/**
 * @brief header format of LONGCTS_RTW packet (Packet Type ID 71)
 */
struct efa_proto_longcts_rtw_hdr {
	EFA_PROTO_RTW_BASE_HEADER();
	uint64_t msg_length;
	uint32_t send_id;
	uint32_t credit_request;
	struct efa_rma_iov rma_iov[0];
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_longcts_rtw_hdr, 24);

/*
 * efa_proto_rtr_hdr is used by both SHORT_RTR (Packet Type ID 72)
 * and LONGCTS_RTR (Packet Type ID 73)
 */
struct efa_proto_rtr_hdr {
	EFA_PROTO_BASE_HEADER();
	uint32_t rma_iov_count;
	uint64_t msg_length;
	uint32_t recv_id; /* ID of the receive operation of the read requester, will be included in DATA/READRSP header */
	uint32_t recv_length; /* number of bytes that the read requester is ready to receive */
	struct efa_rma_iov rma_iov[0];
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_rtr_hdr, 24);

/* @brief efa_proto_rta_hdr are shared by 4 types of RTA:
 *    WRITE_RTA (Packet Type ID 74),
 *    FETCH_RTA (Packet Type ID 75),
 *    COMPARE_RTA (Packet Type ID 76) and
 *    DC_WRTIE_RTA (Packe Type ID 141)
 */
struct efa_proto_rta_hdr {
	/* msg_id is read through efa_proto_rtm_base_hdr to order atomics */
	EFA_PROTO_RTM_BASE_HEADER();
	uint32_t rma_iov_count;
	uint32_t atomic_datatype;
	uint32_t atomic_op;
	union {
		/* padding is used by WRITE_RTA, align to 8 bytes */
		uint32_t padding;
		/* recv_id is used by FETCH_RTA and COMPARE_RTA. It is the ID of the receive operation on atomic requester,
		 * it will be included in ATOMRSP packet header.
		 */
		uint32_t recv_id;
		/* send_id is used by DC_WRITE_RTA. It is ID of the send operation on the atomic requester.
		 * It will be included in RECEIPT packet header.
		 */
		uint32_t send_id;
	};

	struct efa_rma_iov rma_iov[0];
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_rta_hdr, 24);

/*
 * Extra request: RDMA read based data transfer (section 4.1)
 */
struct efa_proto_longread_rtm_base_hdr {
	struct efa_proto_rtm_base_hdr hdr;
	uint64_t msg_length;
	uint32_t send_id;
	uint32_t read_iov_count;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_longread_rtm_base_hdr, 24);

/**
 * @brief header format of LONGREAD_MSGRTM (Packet Type ID 128)
 */
struct efa_proto_longread_msgrtm_hdr {
	struct efa_proto_longread_rtm_base_hdr hdr;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_longread_msgrtm_hdr, 24);

/**
 * @brief header format of LONGREAD_MSGRTM (Packet Type ID 129)
 */
struct efa_proto_longread_tagrtm_hdr {
	struct efa_proto_longread_rtm_base_hdr hdr;
	uint64_t tag;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_longread_tagrtm_hdr, 32);

/**
 * @brief header format of LONGREAD_MSGRTM (Packet Type ID 130)
 */
struct efa_proto_longread_rtw_hdr {
	EFA_PROTO_RTW_BASE_HEADER();
	uint64_t msg_length;
	uint32_t send_id;
	uint32_t read_iov_count;
	struct efa_rma_iov rma_iov[0];
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_longread_rtw_hdr, 24);

/*
 * Extra requester: delivery complete (section 4.2)
 */

struct efa_proto_dc_eager_rtm_base_hdr {
	EFA_PROTO_RTM_BASE_HEADER();
	uint32_t send_id;
	uint32_t padding;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_dc_eager_rtm_base_hdr, 16);

/**
 * @brief header format of a DC_EAGER_MSGRTM packet
 */
struct efa_proto_dc_eager_msgrtm_hdr {
	struct efa_proto_dc_eager_rtm_base_hdr hdr;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_dc_eager_msgrtm_hdr, 16);

/**
 * @brief header format of a DC_EAGER_TAGRTM packet
 */
struct efa_proto_dc_eager_tagrtm_hdr {
	struct efa_proto_dc_eager_rtm_base_hdr hdr;
	uint64_t tag;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_dc_eager_tagrtm_hdr, 24);

struct efa_proto_dc_medium_rtm_base_hdr {
	struct efa_proto_rtm_base_hdr hdr;
	uint32_t send_id;
	uint32_t padding;
	uint64_t msg_length;
	uint64_t seg_offset;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_dc_medium_rtm_base_hdr, 32);

/**
 * @brief header format of a DC_MEDIUM_MSGRTM packet
 */
struct efa_proto_dc_medium_msgrtm_hdr {
	struct efa_proto_dc_medium_rtm_base_hdr hdr;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_dc_medium_msgrtm_hdr, 32);

/**
 * @brief header format of a DC_MEDIUM_TAGRTM packet
 */
struct efa_proto_dc_medium_tagrtm_hdr {
	struct efa_proto_dc_medium_rtm_base_hdr hdr;
	uint64_t tag;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_dc_medium_tagrtm_hdr, 40);

/**
 * @brief header format of a DC_LONGCTS_MSGRTM packet
 */
struct efa_proto_dc_longcts_msgrtm_hdr {
	struct efa_proto_longcts_rtm_base_hdr hdr;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_dc_longcts_msgrtm_hdr, 24);

/**
 * @brief header format of a DC_LONGCTS_TAGRTM packet
 */
struct efa_proto_dc_longcts_tagrtm_hdr {
	struct efa_proto_longcts_rtm_base_hdr hdr;
	uint64_t tag;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_dc_longcts_tagrtm_hdr, 32);

/**
 * @brief header format of a DC_EAGER_RTW packet
 */
struct efa_proto_dc_eager_rtw_hdr {
	EFA_PROTO_RTW_BASE_HEADER();
	uint32_t send_id;
	uint32_t padding;
	struct efa_rma_iov rma_iov[0];
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_dc_eager_rtw_hdr, 16);

/**
 * @brief header format of a DC_LONGCTS_RTW packet
 */
struct efa_proto_dc_longcts_rtw_hdr {
	EFA_PROTO_RTW_BASE_HEADER();
	uint64_t msg_length;
	uint32_t send_id;
	uint32_t credit_request;
	struct efa_rma_iov rma_iov[0];
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_dc_longcts_rtw_hdr, 24);

/* DC_WRITE_RTA header format is merged into efa_proto_rta_hdr */

/* Extra feature runting protocols related headers */

struct efa_proto_runtcts_rtm_base_hdr {
	struct efa_proto_rtm_base_hdr hdr;
	uint64_t msg_length;
	uint32_t send_id;
	uint32_t credit_request;
	uint64_t seg_offset;
	uint64_t runt_length;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_runtcts_rtm_base_hdr, 40);

/**
 * @brief header format of RUNTCTS_MSGRTM (Packet Type ID 142)
 */
struct efa_proto_runtcts_msgrtm_hdr {
	struct efa_proto_runtcts_rtm_base_hdr hdr;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_runtcts_msgrtm_hdr, 40);

/**
 * @brief header format of RUNTCTS_TAGRTM (Packet Type ID 143)
 */
struct efa_proto_runtcts_tagrtm_hdr {
	struct efa_proto_runtcts_rtm_base_hdr hdr;
	uint64_t tag;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_runtcts_tagrtm_hdr, 48);

/**
 * @brief header format of RUNTCTS_RTW (Packet Type ID 144)
 */
struct efa_proto_runtcts_rtw_hdr {
	EFA_PROTO_BASE_HEADER();
	uint32_t rma_iov_count;
	uint64_t msg_length;
	uint32_t send_id;
	uint32_t credit_request;
	uint64_t seg_offset;
	uint64_t runt_length;
	struct efa_rma_iov rma_iov[0];
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_runtcts_rtw_hdr, 40);

struct efa_proto_runtread_rtm_base_hdr {
	struct efa_proto_rtm_base_hdr hdr;
	uint64_t msg_length;
	uint32_t send_id;
	uint32_t read_iov_count;
	uint64_t seg_offset;
	uint64_t runt_length;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_runtread_rtm_base_hdr, 40);

/**
 * @brief header format of RUNTREAD_MSGRTM (Packet Type ID 145)
 */
struct efa_proto_runtread_msgrtm_hdr {
	struct efa_proto_runtread_rtm_base_hdr hdr;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_runtread_msgrtm_hdr, 40);

/**
 * @brief header format of RUNTREAD_MSGRTM (Packet Type ID 146)
 */
struct efa_proto_runtread_tagrtm_hdr {
	struct efa_proto_runtread_rtm_base_hdr hdr;
	uint64_t tag;
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_runtread_tagrtm_hdr, 48);

/**
 * @brief header format of RUNTREAD_RTW (Packet Type ID 147)
 */
struct efa_proto_runtread_rtw_hdr {
	EFA_PROTO_BASE_HEADER();
	uint32_t rma_iov_count;
	uint64_t msg_length;
	uint32_t send_id;
	uint32_t read_iov_count;
	uint64_t seg_offset;
	uint64_t runt_length;
	struct efa_rma_iov rma_iov[0];
};

EFA_PROTO_ENSURE_HEADER_SIZE(efa_proto_runtread_rtw_hdr, 40);

#endif
