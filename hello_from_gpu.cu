
#include <stdio.h>

__global__ void helloFromGPU() {
    int threadId = threadIdx.x + blockIdx.x * blockDim.x;
    printf("Hello from thread %d\n", threadId);
}

int main() {
    int threadsPerBlock = 8;
    int numBlocks = 2;

    helloFromGPU<<<numBlocks, threadsPerBlock>>>();

    cudaDeviceSynchronize();

    return 0;
}
