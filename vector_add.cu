
#include <stdio.h>
#include <cuda.h>
#include <chrono>
#include <vector>

__global__ void vectorAddGPU(const float *a, const float *b, float *c, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

int main() {
    int n = 10000000;
    size_t size = n * sizeof(float);
    std::vector<float> h_a(n, 1.0f), h_b(n, 2.0f), h_c(n);

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, size);
    cudaMalloc(&d_b, size);
    cudaMalloc(&d_c, size);

    cudaMemcpy(d_a, h_a.data(), size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b.data(), size, cudaMemcpyHostToDevice);

    // CPU Vector Addition
    auto start_cpu = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < n; i++) h_c[i] = h_a[i] + h_b[i];
    auto end_cpu = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> cpu_time = end_cpu - start_cpu;

    // GPU Vector Addition
    int threadsPerBlock = 256;
    int blocks = (n + threadsPerBlock - 1) / threadsPerBlock;
    auto start_gpu = std::chrono::high_resolution_clock::now();
    vectorAddGPU<<<blocks, threadsPerBlock>>>(d_a, d_b, d_c, n);
    cudaDeviceSynchronize(); // Wait for GPU to finish
    auto end_gpu = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> gpu_time = end_gpu - start_gpu;

    cudaMemcpy(h_c.data(), d_c, size, cudaMemcpyDeviceToHost); // Copy result back to host

    printf("CPU time: %f seconds\n", cpu_time.count());
    printf("GPU time: %f seconds\n", gpu_time.count());
    printf("Speedup: %f\n", cpu_time.count() / gpu_time.count());

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return 0;
}
