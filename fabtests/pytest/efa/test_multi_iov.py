from efa.efa_common import memory_type_list_bi_dir

import pytest


# Sends with several iovs on each side; see fi_multi_iov in fabtests(7). On
# efa-direct the iovs go to the device as they are, so this is what covers
# multi-SGE descriptors.
# TODO: add -o write and -o read once the EFA provider takes the RMA iovs its
# tx_attr->iov_limit advertises; the direct data path posts one local buffer.
@pytest.mark.pr_ci
@pytest.mark.functional
@pytest.mark.fabric(params=["efa", "efa-direct"])
@pytest.mark.memory_type(memory_type_list_bi_dir)
def test_multi_iov(cmdline_args, memory_type, fabric):
    from common import ClientServerTest
    test = ClientServerTest(cmdline_args, "fi_multi_iov -e rdm -o msg",
                            datacheck_type="with_datacheck",
                            memory_type=memory_type, fabric=fabric)
    test.run()
