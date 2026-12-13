// Execute the native Stream1 CUTLASS hidden GEMM on saved FP16 activations.
#include "stream1.hpp"
#include "cuda_check.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

template <typename T>
std::vector<T> read_exact(const std::filesystem::path& path, std::size_t count) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != static_cast<std::streamoff>(count * sizeof(T)))
        throw std::runtime_error("invalid input size");
    file.seekg(0);
    std::vector<T> values(count);
    file.read(reinterpret_cast<char*>(values.data()), count * sizeof(T));
    if (!file) throw std::runtime_error("input read failed");
    return values;
}

int main(int argc, char** argv) {
    try {
        if (argc != 5) throw std::runtime_error("usage: probe INPUT WEIGHT ROWS OUTPUT");
        if (std::filesystem::exists(argv[4])) throw std::runtime_error("output already exists");
        const auto rows = static_cast<std::uint32_t>(std::stoul(argv[3]));
        if (!rows || rows > 4096) throw std::runtime_error("invalid row count");
        constexpr std::uint32_t in_cols = 2048, out_cols = 1024;
        auto input = read_exact<std::uint16_t>(argv[1], std::size_t(rows) * in_cols);
        auto weights = read_exact<std::uint16_t>(argv[2], std::size_t(in_cols) * out_cols);
        std::vector<std::uint16_t> output(std::size_t(rows) * out_cols);
        half *d_input = nullptr, *d_weights = nullptr, *d_output = nullptr;
        BEAM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_input), input.size() * sizeof(half)));
        BEAM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_weights), weights.size() * sizeof(half)));
        BEAM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_output), output.size() * sizeof(half)));
        BEAM_CUDA_CHECK(cudaMemcpy(d_input, input.data(), input.size() * sizeof(half), cudaMemcpyHostToDevice));
        BEAM_CUDA_CHECK(cudaMemcpy(d_weights, weights.data(), weights.size() * sizeof(half), cudaMemcpyHostToDevice));
        beam::stream1_cutlass_linear_cuda(d_input, d_weights, d_output, rows, in_cols, out_cols,
                                          beam::STREAM1_DTYPE_FP16, nullptr);
        BEAM_CUDA_CHECK(cudaGetLastError());
        BEAM_CUDA_CHECK(cudaDeviceSynchronize());
        BEAM_CUDA_CHECK(cudaMemcpy(output.data(), d_output, output.size() * sizeof(half), cudaMemcpyDeviceToHost));
        std::ofstream file(argv[4], std::ios::binary);
        file.write(reinterpret_cast<const char*>(output.data()), output.size() * sizeof(std::uint16_t));
        if (!file) throw std::runtime_error("output write failed");
        BEAM_CUDA_CHECK(cudaFree(d_output));
        BEAM_CUDA_CHECK(cudaFree(d_weights));
        BEAM_CUDA_CHECK(cudaFree(d_input));
        std::cout << "completed=" << output.size() << '\n';
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "probe failed: " << exc.what() << '\n';
        return 1;
    }
}
