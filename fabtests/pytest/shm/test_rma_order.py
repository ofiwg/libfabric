import pytest
from common import ClientServerTest


# Device memory is copied with CUDA IPC, async by default; gdrcopy moves small
# writes through inject. The parameters cover each mix of those paths.
@pytest.mark.functional
@pytest.mark.parametrize("copy_path_env", [
    pytest.param("", id="async_copy"),
    pytest.param("FI_HMEM_CUDA_USE_GDRCOPY=0", id="async_copy_no_gdrcopy"),
    pytest.param("FI_HMEM_CUDA_ENABLE_ASYNC_COPY=0", id="sync_copy"),
])
def test_rdm_rma_order(cmdline_args, memory_type, copy_path_env):
    if copy_path_env and "cuda" not in memory_type:
        pytest.skip("copy path only applies to CUDA memory")

    test = ClientServerTest(cmdline_args, "fi_rdm_rma_order",
                            memory_type=memory_type,
                            additional_env=copy_path_env,
                            hmem_device_offset={"server": 1, "client": 0})
    test.run()
