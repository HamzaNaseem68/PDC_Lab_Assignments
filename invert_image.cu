
#include <stdio.h>
#include <cuda.h>
#include <opencv2/opencv.hpp>
#include <chrono>

__global__ void invertImageGPU(unsigned char* d_img, int size) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < size) {
        d_img[idx] = 255 - d_img[idx];
    }
}

int main() {
    // Load the image
    cv::Mat img = cv::imread("input.jpg", cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
        printf("Image not found! Make sure 'input.jpg' is in the same directory.\n");
        return -1;
    }

    int size = img.rows * img.cols;
    unsigned char *d_img;
    cudaMalloc(&d_img, size);
    cudaMemcpy(d_img, img.data, size, cudaMemcpyHostToDevice);

    // CPU Image Inversion
    auto start_cpu = std::chrono::high_resolution_clock::now();
    cv::Mat cpu_result = img.clone();
    for (int i = 0; i < size; i++) cpu_result.data[i] = 255 - img.data[i];
    auto end_cpu = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> cpu_time = end_cpu - start_cpu;

    // GPU Image Inversion
    int threadsPerBlock = 256;
    int blocks = (size + threadsPerBlock - 1) / threadsPerBlock;
    auto start_gpu = std::chrono::high_resolution_clock::now();
    invertImageGPU<<<blocks, threadsPerBlock>>>(d_img, size);
    cudaDeviceSynchronize(); // Wait for GPU to finish
    auto end_gpu = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> gpu_time = end_gpu - start_gpu;

    // Copy result back to host and save
    cv::Mat gpu_result = img.clone();
    cudaMemcpy(gpu_result.data, d_img, size, cudaMemcpyDeviceToHost);
    cv::imwrite("cpu_output.jpg", cpu_result);
    cv::imwrite("gpu_output.jpg", gpu_result);

    printf("CPU time: %f seconds\n", cpu_time.count());
    printf("GPU time: %f seconds\n", gpu_time.count());
    printf("Speedup: %f\n", cpu_time.count() / gpu_time.count());

    cudaFree(d_img);

    return 0;
}
