// SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only
#include <musa_runtime.h>

__global__ static void check_pattern(const unsigned char *data, size_t len,
				     int *mismatch)
{
	for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < len;
	     i += gridDim.x * blockDim.x) {
		if (data[i] != i % 100 + 1)
			atomicExch(mismatch, 1);
	}
}

/* Only the verdict crosses back to the host. */
extern "C" int ft_musa_check_saw(const void *data, size_t len)
{
	int *result, mismatch;
	musaError_t ret;

	if (musaMalloc((void **) &result, sizeof(int)) != musaSuccess)
		return -1;
	ret = musaMemset(result, 0, sizeof(int));
	if (ret == musaSuccess) {
		check_pattern<<<64, 256>>>((const unsigned char *) data, len, result);
		ret = musaGetLastError();
	}
	if (ret == musaSuccess)
		ret = musaMemcpy(&mismatch, result, sizeof(int), musaMemcpyDeviceToHost);
	musaFree(result);
	return ret == musaSuccess ? mismatch : -1;
}
