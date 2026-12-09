// Host <-> device copy bandwidth from pinned memory, per GPU. Decides whether weights can
// stream from RAM during sampling without slowing it down.
#include <cstdio>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e = (x); if (e) { printf("%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

int main() {
    int n = 0;
    CHECK(cudaGetDeviceCount(&n));
    const size_t bytes = size_t(256) << 20;
    for (int d = 0; d < n; ++d) {
        CHECK(cudaSetDevice(d));
        cudaDeviceProp p;
        CHECK(cudaGetDeviceProperties(&p, d));
        void *host, *dev;
        CHECK(cudaHostAlloc(&host, bytes, cudaHostAllocDefault));
        CHECK(cudaMalloc(&dev, bytes));
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        for (int dir = 0; dir < 2; ++dir) {
            auto kind = dir ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
            for (int w = 0; w < 3; ++w)
                CHECK(cudaMemcpyAsync(dir ? host : dev, dir ? dev : host, bytes, kind));
            cudaEventRecord(a);
            const int reps = 20;
            for (int r = 0; r < reps; ++r)
                CHECK(cudaMemcpyAsync(dir ? host : dev, dir ? dev : host, bytes, kind));
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms;
            cudaEventElapsedTime(&ms, a, b);
            printf("GPU%d %s sm_%d%d %s: %.2f GB/s\n", d, p.name, p.major, p.minor,
                   dir ? "device->host" : "host->device", reps * bytes / (ms * 1e6));
        }
        cudaFree(dev);
        cudaFreeHost(host);
    }
    return 0;
}
