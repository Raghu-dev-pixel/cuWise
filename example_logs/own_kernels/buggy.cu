// Two buggy kernels for compute-sanitizer.
#include <cstdio>
#include <cuda_runtime.h>

// Bug 1: no bounds check. Launched with more threads than elements, so the last threads write past the end.
__global__ void vec_add_no_bounds(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    c[i] = a[i] + b[i];
}

// Bug 2: tree reduction without __syncthreads(): threads read shared values other threads may not have written yet.
__global__ void reduce_missing_sync(const float* in, float* out, int n) {
    __shared__ float s[256];
    int tid = threadIdx.x, i = blockIdx.x * blockDim.x + threadIdx.x;
    s[tid] = (i < n) ? in[i] : 0.f;
    // missing __syncthreads() here
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        // and missing __syncthreads() here
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}

int main() {
    int n = 1000;                                   // not a multiple of 256
    float *a, *b, *c, *out;
    cudaMalloc(&a, n * sizeof(float)); cudaMalloc(&b, n * sizeof(float)); cudaMalloc(&c, n * sizeof(float));
    cudaMalloc(&out, 4 * sizeof(float));
    cudaMemset(a, 0, n * sizeof(float)); cudaMemset(b, 0, n * sizeof(float));
    vec_add_no_bounds<<<(n + 255) / 256, 256>>>(a, b, c, n);      // 1024 threads for 1000 elements
    reduce_missing_sync<<<(n + 255) / 256, 256>>>(a, out, n);
    printf("launches: %s\n", cudaGetErrorString(cudaDeviceSynchronize()));
    return 0;
}
