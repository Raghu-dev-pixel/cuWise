// cuWise test kernels: three slow/fast pairs, each showing one classic bottleneck.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#define CHECK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
    printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1); } } while (0)

// ---- 1. vector add -------------------------------------------------------
// Slow: launched with a single block of 32 threads; each thread loops over a huge range.
__global__ void vec_add_one_block(const float* a, const float* b, float* c, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        c[i] = a[i] + b[i];
}
// Fast: one thread per element, enough blocks to fill the GPU.
__global__ void vec_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

// ---- 2. matrix transpose -------------------------------------------------
// Slow: reads are coalesced, but writes jump n floats apart (uncoalesced).
__global__ void transpose_naive(const float* in, float* out, int n) {
    int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 32 + threadIdx.y;
    if (x < n && y < n) out[x * n + y] = in[y * n + x];
}
// Fast: stage a 32x32 tile in shared memory (+1 column against bank conflicts), write it out coalesced.
__global__ void transpose_tiled(const float* in, float* out, int n) {
    __shared__ float tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 32 + threadIdx.y;
    if (x < n && y < n) tile[threadIdx.y][threadIdx.x] = in[y * n + x];
    __syncthreads();
    x = blockIdx.y * 32 + threadIdx.x; y = blockIdx.x * 32 + threadIdx.y;
    if (x < n && y < n) out[y * n + x] = tile[threadIdx.x][threadIdx.y];
}

// ---- 3. matrix multiply --------------------------------------------------
// Slow: every thread reads a full row of A and column of B from global memory.
__global__ void matmul_naive(const float* A, const float* B, float* C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n) {
        float s = 0.f;
        for (int k = 0; k < n; ++k) s += A[row * n + k] * B[k * n + col];
        C[row * n + col] = s;
    }
}
// Fast: 16x16 tiles of A and B are loaded once into shared memory and reused 16 times.
#define T 16
__global__ void matmul_tiled(const float* A, const float* B, float* C, int n) {
    __shared__ float As[T][T], Bs[T][T];
    int row = blockIdx.y * T + threadIdx.y, col = blockIdx.x * T + threadIdx.x;
    float s = 0.f;
    for (int t = 0; t < (n + T - 1) / T; ++t) {
        int ac = t * T + threadIdx.x, br = t * T + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < n && ac < n) ? A[row * n + ac] : 0.f;
        Bs[threadIdx.y][threadIdx.x] = (br < n && col < n) ? B[br * n + col] : 0.f;
        __syncthreads();
        for (int k = 0; k < T; ++k) s += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < n && col < n) C[row * n + col] = s;
}

// ---- host ----------------------------------------------------------------
static float timed(const char* name, void (*launch)(void*), void* args) {
    cudaEvent_t s, e; CHECK(cudaEventCreate(&s)); CHECK(cudaEventCreate(&e));
    nvtxRangePushA(name);
    CHECK(cudaEventRecord(s)); launch(args); CHECK(cudaGetLastError()); CHECK(cudaEventRecord(e));
    CHECK(cudaEventSynchronize(e));
    nvtxRangePop();
    float ms; CHECK(cudaEventElapsedTime(&ms, s, e));
    printf("%-20s %8.3f ms\n", name, ms);
    return ms;
}

struct Buf { float *a, *b, *c; int n; };
static void l_vec_slow(void* p) { Buf* x = (Buf*)p; vec_add_one_block<<<1, 32>>>(x->a, x->b, x->c, x->n); }
static void l_vec_fast(void* p) { Buf* x = (Buf*)p; vec_add<<<(x->n + 255) / 256, 256>>>(x->a, x->b, x->c, x->n); }
static void l_tr_naive(void* p) { Buf* x = (Buf*)p; dim3 g(x->n / 32, x->n / 32), b(32, 32); transpose_naive<<<g, b>>>(x->a, x->c, x->n); }
static void l_tr_tiled(void* p) { Buf* x = (Buf*)p; dim3 g(x->n / 32, x->n / 32), b(32, 32); transpose_tiled<<<g, b>>>(x->a, x->c, x->n); }
static void l_mm_naive(void* p) { Buf* x = (Buf*)p; dim3 g((x->n + 15) / 16, (x->n + 15) / 16), b(16, 16); matmul_naive<<<g, b>>>(x->a, x->b, x->c, x->n); }
static void l_mm_tiled(void* p) { Buf* x = (Buf*)p; dim3 g((x->n + T - 1) / T, (x->n + T - 1) / T), b(T, T); matmul_tiled<<<g, b>>>(x->a, x->b, x->c, x->n); }

static Buf make(int elems, int n) {
    Buf x; x.n = n;
    float* h = (float*)malloc(sizeof(float) * elems);
    for (int i = 0; i < elems; ++i) h[i] = (float)(i % 97) * 0.01f;
    CHECK(cudaMalloc(&x.a, sizeof(float) * elems)); CHECK(cudaMalloc(&x.b, sizeof(float) * elems));
    CHECK(cudaMalloc(&x.c, sizeof(float) * elems));
    CHECK(cudaMemcpy(x.a, h, sizeof(float) * elems, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(x.b, h, sizeof(float) * elems, cudaMemcpyHostToDevice));
    free(h); return x;
}
static void release(Buf& x) { cudaFree(x.a); cudaFree(x.b); cudaFree(x.c); }

// compare GPU result with a CPU reference at a few positions
static bool check_matmul(Buf& x) {
    int n = x.n; float* A = (float*)malloc(4 * n * n); float* C = (float*)malloc(4 * n * n);
    CHECK(cudaMemcpy(A, x.a, 4 * n * n, cudaMemcpyDeviceToHost)); CHECK(cudaMemcpy(C, x.c, 4 * n * n, cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int t = 0; t < 8; ++t) {
        int r = (t * 131) % n, c = (t * 197) % n; double s = 0;
        for (int k = 0; k < n; ++k) s += (double)A[r * n + k] * A[k * n + c];   // A == B here
        if (fabs(s - C[r * n + c]) > 1e-2 * fabs(s) + 1e-3) ok = false;
    }
    free(A); free(C); return ok;
}

int main() {
    cudaDeviceProp p; CHECK(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s, %d SMs\n", p.name, p.multiProcessorCount);
    CHECK(cudaFree(0));                                   // create the CUDA context before timing

    Buf v = make(1 << 24, 1 << 24);                        // 16M floats
    timed("vec_add_one_block", l_vec_slow, &v);
    timed("vec_add", l_vec_fast, &v);
    release(v);

    Buf t = make(4096 * 4096, 4096);                       // 4096 x 4096
    timed("transpose_naive", l_tr_naive, &t);
    timed("transpose_tiled", l_tr_tiled, &t);
    release(t);

    Buf m = make(1024 * 1024, 1024);                       // 1024 x 1024
    timed("matmul_naive", l_mm_naive, &m);
    printf("matmul_naive correct: %s\n", check_matmul(m) ? "yes" : "NO");
    timed("matmul_tiled", l_mm_tiled, &m);
    printf("matmul_tiled correct: %s\n", check_matmul(m) ? "yes" : "NO");
    release(m);
    return 0;
}
