"""
fi_efa_xpu: FI_XPU device posts on efa-direct (see
prov/efa/src/efa_xpu/efa_xpu.c).

A kernel posts sends, writes, writes with immediate data or reads, many times
the queue depth, while the host reads the completions. A post to a full queue
is refused with -FI_EAGAIN and made again, so a run that finishes shows posts
wait for the host's CQ reads rather than overrunning the queue. Every
completion has to hand back the context its post was given, exactly once.
Every test also runs with the send queue's 64-bit request IDs turned off,
which sends the send queue through a context table.

The runs are independent, so they suit xdist: each worker gets its own GPU,
the EFA device nearest it and its own OOB port (see ClientServerTest), which
needs runfabtests.py -b.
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


def run_xpu(cmdline_args, fabric, args):
    test = ClientServerTest(cmdline_args, "fi_efa_xpu " + args,
                            memory_type="cuda_to_cuda", fabric=fabric)
    test.run()


# One operation per issuer per call, and the scope says what an issuer is: a
# thread, a warp or a block. The shapes cover a warp that ends short and
# several blocks posting into one queue.
@pytest.mark.parametrize("shape", [
    _shape("--scope work_item --threads 1", "work_item-1"),
    _shape("--scope work_item --threads 64", "work_item-64"),
    _shape("--scope work_item --threads 256 -W 256", "work_item-256"),
    _shape("--scope subgroup --threads 33", "subgroup-33"),
    _shape("--scope subgroup --threads 128", "subgroup-128"),
    _shape("--scope work_group --threads 256 --blocks 4", "work_group-256x4"),
])
@pytest.mark.parametrize("op", OPS)
def test_xpu_bw(xpu_cmdline_args, fabric, op, shape):
    """Every operation at every scope, every message size."""
    run_xpu(xpu_cmdline_args, fabric, f"-o {op} {shape}")


@pytest.mark.parametrize("shape", [
    _shape("--scope work_item --threads 32 --eps 4", "work_item-32-eps4"),
    _shape("--scope work_item --threads 64 --blocks 2 --eps 3 -W 256",
           "work_item-64x2-eps3"),
    _shape("--scope subgroup --threads 128 --eps 2", "subgroup-eps2"),
    _shape("--scope work_item --threads 64 --eps 16", "work_item-64-eps16"),
])
@pytest.mark.parametrize("op", OPS)
def test_xpu_multi_qp(xpu_cmdline_args, fabric, op, shape):
    """A QP per lane or per block: issuer i posts on endpoint i % N to the
    peer's endpoint i % N."""
    run_xpu(xpu_cmdline_args, fabric, f"-o {op} {shape}")


def test_xpu_invalid_scope_refused(cmdline_args, fabric):
    """A value that is not a scope is refused by every device post call."""
    run_xpu(cmdline_args, fabric, "-o msg --scope unknown")
