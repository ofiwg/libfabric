import pytest
from common import ClientServerTest
from efa.efa_common import (
    DIRECT_SIZES,
    efa_run_client_server_test,
    memory_type_list_host_and_neuron,
)

@pytest.mark.hw_cntr
@pytest.mark.fabric(params=["efa-direct"])
@pytest.mark.message_sizes(default_efa_direct=DIRECT_SIZES)
@pytest.mark.short
@pytest.mark.functional
def test_efa_hw_cntr_pingpong(cmdline_args, message_sizes, fabric):
    test = ClientServerTest(cmdline_args, "fi_efa_hw_cntr",
                            iteration_type="short",
                            message_size=message_sizes,
                            fabric=fabric,
                            additional_env="FI_EFA_USE_HW_CNTR=1")
    test.run()

@pytest.mark.hw_cntr
@pytest.mark.fabric(params=["efa-direct"])
@pytest.mark.message_sizes(default_efa_direct=DIRECT_SIZES)
@pytest.mark.short
@pytest.mark.functional
def test_efa_hw_cntr_rma_write(cmdline_args, message_sizes, rma_fabric):
    test = ClientServerTest(cmdline_args, "fi_efa_hw_cntr -o write",
                            iteration_type="short",
                            message_size=message_sizes,
                            fabric=rma_fabric,
                            additional_env="FI_EFA_USE_HW_CNTR=1")
    test.run()

@pytest.mark.hw_cntr
@pytest.mark.fabric(params=["efa-direct"])
@pytest.mark.message_sizes(default_efa_direct=DIRECT_SIZES)
@pytest.mark.short
@pytest.mark.functional
@pytest.mark.memory_type(memory_type_list_host_and_neuron)
def test_efa_hw_cntr_pingpong_ext_mem(cmdline_args, memory_type, message_sizes, fabric):
    efa_run_client_server_test(cmdline_args, "fi_efa_hw_cntr --external-mem", "short",
                               "transmit_complete", memory_type, message_sizes,
                               fabric=fabric,
                               additional_env="FI_EFA_USE_HW_CNTR=1")

@pytest.mark.hw_cntr
@pytest.mark.fabric(params=["efa-direct"])
@pytest.mark.message_sizes(default_efa_direct=DIRECT_SIZES)
@pytest.mark.short
@pytest.mark.functional
@pytest.mark.memory_type(memory_type_list_host_and_neuron)
def test_efa_hw_cntr_rma_write_ext_mem(cmdline_args, memory_type, message_sizes, rma_fabric):
    efa_run_client_server_test(cmdline_args, "fi_efa_hw_cntr --external-mem -o write", "short",
                               "transmit_complete", memory_type, message_sizes,
                               fabric=rma_fabric,
                               additional_env="FI_EFA_USE_HW_CNTR=1")
