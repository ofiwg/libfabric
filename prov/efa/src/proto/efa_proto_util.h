/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef _EFA_PROTO_UTIL_H
#define _EFA_PROTO_UTIL_H

#include "efa.h"
#include "efa_proto_protocol.h"
#include "efa_proto_pke.h"

#define EFA_PROTO_MSG_PREFIX_SIZE (sizeof(struct efa_proto_pke) + sizeof(struct efa_proto_eager_msgrtm_hdr) + EFA_PROTO_REQ_OPT_RAW_ADDR_HDR_SIZE)

#if defined(static_assert)
static_assert(EFA_PROTO_MSG_PREFIX_SIZE % 8 == 0, "message prefix size alignment check");
#endif


bool efa_proto_get_use_device_rdma(uint32_t fabric_api_version);

void efa_proto_get_desc_for_shm(int numdesc, void **efa_desc, void **shm_desc);

int efa_proto_construct_msg_with_local_and_peer_information(struct efa_proto_ep *ep, struct efa_proto_peer *peer, char *msg, const char *base_msg, size_t msg_len);

int efa_proto_write_error_msg(struct efa_proto_ep *ep, struct efa_proto_peer *peer, int prov_errno, char *err_msg, size_t *buflen);

#ifdef ENABLE_EFA_POISONING
static inline void efa_proto_poison_mem_region(void *ptr, size_t size)
{
	uint32_t efa_proto_poison_value = 0xdeadbeef;
	for (int i = 0; i < size / sizeof(efa_proto_poison_value); i++)
		memcpy((uint32_t *)ptr + i, &efa_proto_poison_value, sizeof(efa_proto_poison_value));
}
#endif


#endif /* _EFA_PROTO_UTIL_H */
