"""
fi_efa_xpu: FI_XPU on efa-direct, a kernel posting to the NIC on the GPU and
waiting on the XPU send counter while the host reads the CQs (see
prov/efa/src/efa_xpu/efa_xpu.c).

A bandwidth run is one launch shape - an operation, a scope, how many threads
and blocks - timed on the device over a size sweep; the latency runs time
writes from one work item. The host checks that every completion carries the
context of exactly one post. Every test also runs with the send queue's 64-bit
request IDs turned off, which sends the send queue through the context table
that stands in for them on NICs without them.

The runs are independent, so they suit xdist: each worker gets its own GPU,
the EFA device nearest it and its own OOB port (see ClientServerTest), which
needs runfabtests.py -b. They need two nodes.
"""

import copy

import pytest
from common import ClientServerTest

pytestmark = [
    pytest.mark.functional,
    pytest.mark.cuda_memory,
    pytest.mark.xpu,
    pytest.mark.fabric(params=["efa-direct"]),
]

OPS = ["msg", "write", "writedata", "read"]


def _shape(args, id):
    return pytest.param(args, id=id)


@pytest.fixture(params=["req_id_64", "ctx_table"])
def xpu_cmdline_args(request, cmdline_args):
    """The send queue's 64-bit request IDs as the device offers them, or
    turned off, so the send queue runs through a context table."""
    if request.param == "req_id_64":
        return cmdline_args
    args = copy.copy(cmdline_args)
    args.append_environ("FI_EFA_USE_SQ_REQ_ID_64_BIT=0")
    return args


@pytest.fixture(autouse=True)
def xpu_two_nodes(cmdline_args):
    """Both sides of a single node run share a GPU, whose time-slicing of
    the two processes' kernels stalls any kernel waiting on the other."""
    if cmdline_args.server_id == cmdline_args.client_id:
        pytest.skip("fi_efa_xpu needs two nodes")


def run_xpu(cmdline_args, fabric, args):
    test = ClientServerTest(cmdline_args, "fi_efa_xpu " + args,
                            memory_type="cuda_to_cuda", fabric=fabric)
    test.run()


# One operation per issuer, and what makes an issuer is the scope: a thread,
# a warp or a block. The shapes cover a warp that ends short, and several
# blocks posting into one queue.
SHAPES = [
    _shape("--scope work_item --threads 1", "work_item-1"),
    _shape("--scope work_item --threads 64 --blocks 4 -W 256",
           "work_item-64x4"),
    _shape("--scope subgroup --threads 33", "subgroup-33"),
    _shape("--scope subgroup --threads 200 --blocks 4", "subgroup-200x4"),
    _shape("--scope work_group --threads 256 --blocks 4", "work_group-256x4"),
]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("op", OPS)
def test_xpu_bw(xpu_cmdline_args, fabric, op, shape):
    """Bandwidth of every operation at every scope: only the send queue bounds
    what is in flight, so a post to a full queue is refused with -FI_EAGAIN
    and retried as the host's CQ reads free room."""
    run_xpu(xpu_cmdline_args, fabric, f"-o {op} {shape}")


@pytest.mark.parametrize("args", [
    pytest.param("-o write --scope work_item --threads 64 --eps 4",
                 id="write-eps4"),
    pytest.param("-o msg --scope work_item --threads 64 --eps 16",
                 id="msg-eps16"),
    pytest.param("-o read --scope subgroup --threads 128 --eps 2",
                 id="read-subgroup-eps2"),
    pytest.param("-o writedata --scope work_group --threads 64 --blocks 4 "
                 "--eps 4", id="writedata-work_group-eps4"),
])
def test_xpu_multi_qp(xpu_cmdline_args, fabric, args):
    """A QP per lane: issuer i posts on endpoint i % N to the peer's endpoint
    i % N, each endpoint with a send CQ and a host thread of its own."""
    run_xpu(xpu_cmdline_args, fabric, args)


@pytest.mark.parametrize("args", [
    pytest.param("--lat", id="pingpong"),
    pytest.param("--lat-local", id="local"),
])
def test_xpu_lat_write(xpu_cmdline_args, fabric, args):
    """Write latency on one work item: a ping-pong spinning on the written
    data, or each write waited on for its own completion on the XPU
    counter."""
    run_xpu(xpu_cmdline_args, fabric, f"-o write {args}")


@pytest.mark.parametrize("args", [
    pytest.param("-o write --scope work_item --threads 16 --eps 16 "
                 "--share single", id="single"),
    pytest.param("-o msg --scope work_item --threads 64 --blocks 2 "
                 "--eps 2 -W 256 --share group", id="group"),
    pytest.param("-o write --lat --share single", id="single-lat"),
    pytest.param("-o write --lat-local --share single",
                 id="single-lat-local"),
])
def test_xpu_share(xpu_cmdline_args, fabric, args):
    """Posts that pass a narrower sharing mode, each endpoint posted on by
    one work item or one block."""
    run_xpu(xpu_cmdline_args, fabric, args)


def test_xpu_invalid_scope_refused(cmdline_args, fabric):
    """A value that is not a scope is refused; the run also checks on the
    GPU that work item lanes are batched by endpoint."""
    run_xpu(cmdline_args, fabric, "-o msg --scope unknown")
