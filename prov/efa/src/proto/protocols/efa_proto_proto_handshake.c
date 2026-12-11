/* Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */

#include "efa_proto_proto.h"
#include "efa_proto_proto_handshake.h"

/*
 * The protocol of a txe that sends a HANDSHAKE packet, or the zero byte eager
 * RTW that triggers the peer's handshake.
 */
EFA_PROTO_PROTOCOL_DEF(handshake);
