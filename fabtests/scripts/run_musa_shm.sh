#!/bin/bash
# SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only
# Run with fabtests on PATH. Pass a second visible GPU ordinal for peer tests.
set -eu

peer=${1:-0}
export FI_HMEM=musa

pingpong()
{
	local test=$1 provider=$2 size=$3 device=$4
	shift 4
	local args=(-p "$provider" -D musa -S "$size" -b -v -j 0 -I 10 -w 0 "$@")
	local pid status=0

	echo "$test $provider size=$size peer=$device IPC=$FI_HMEM_MUSA_ENABLE_IPC async=$FI_HMEM_MUSA_ENABLE_ASYNC_COPY"
	timeout 30 "$test" "${args[@]}" -i 0 &
	pid=$!
	sleep 1
	timeout 30 "$test" "${args[@]}" -i "$device" 127.0.0.1 || status=$?
	wait "$pid" || status=$?
	return "$status"
}

export FI_HMEM_MUSA_ENABLE_IPC=0 FI_HMEM_MUSA_ENABLE_ASYNC_COPY=0
pingpong fi_rdm_pingpong shm 65536 0
pingpong fi_rdm_pingpong sm2 64 0

export FI_HMEM_MUSA_ENABLE_IPC=1
pingpong fi_rdm_pingpong shm 65536 "$peer"
pingpong fi_rdm_pingpong sm2 65536 "$peer"

export FI_HMEM_MUSA_ENABLE_ASYNC_COPY=1
pingpong fi_rdm_pingpong shm 65536 "$peer"
pingpong fi_rdm_tagged_pingpong shm 1048576 "$peer" -r
