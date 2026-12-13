// Capture intermediate states from the unchanged native Stream1 inference.
// Re-run with 0..3 residual blocks; this is not a beam search.
#include "stream1.hpp"
#include "cuda_check.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::uint32_t kStateLength = 120;
constexpr std::uint32_t kStateStorage = 128;
constexpr std::uint32_t kClasses = 120;
constexpr std::uint32_t kHidden1 = 2048;
constexpr std::uint32_t kHidden2 = 1024;
constexpr std::uint32_t kResiduals = 3;
constexpr std::uint32_t kMoves = 24;

struct DeviceBuffers {
    std::vector<void*> ptrs;
    ~DeviceBuffers() { for (void* p : ptrs) cudaFree(p); }
    template <typename T> T* alloc(std::size_t n) {
        T* result = nullptr;
        BEAM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&result), n * sizeof(T)));
        ptrs.push_back(result);
        return result;
    }
    template <typename T> T* upload(const std::vector<T>& data) {
        T* result = alloc<T>(data.size());
        BEAM_CUDA_CHECK(cudaMemcpy(result, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
        return result;
    }
};

template <typename T>
std::vector<T> read_exact(const std::filesystem::path& path, std::size_t count) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != static_cast<std::streamoff>(count * sizeof(T)))
        throw std::runtime_error("invalid file size: " + path.string());
    file.seekg(0);
    std::vector<T> values(count);
    file.read(reinterpret_cast<char*>(values.data()), count * sizeof(T));
    if (!file) throw std::runtime_error("failed to read: " + path.string());
    return values;
}

template <typename T>
void write_new(const std::filesystem::path& path, const std::vector<T>& values) {
    if (std::filesystem::exists(path)) throw std::runtime_error("output exists: " + path.string());
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
    if (!file) throw std::runtime_error("failed to write: " + path.string());
}

half* load_weight(DeviceBuffers& buffers, const std::filesystem::path& root,
                  const std::string& name, const std::string& dtype, std::size_t count) {
    auto bits = read_exact<std::uint16_t>(root / (name + "." + dtype), count);
    return reinterpret_cast<half*>(buffers.upload(bits));
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 8) throw std::runtime_error(
            "usage: probe WEIGHT_DIR fp16|bf16 PARENTS N SCORE_OUT RAW_OUTPUT_OUT STAGE_DIR");
        const std::filesystem::path weights(argv[1]), parents_path(argv[3]);
        const std::string dtype(argv[2]);
        if (dtype != "fp16" && dtype != "bf16") throw std::runtime_error("invalid dtype");
        const auto n_long = std::stoul(argv[4]);
        if (n_long == 0 || n_long > 65536) throw std::runtime_error("invalid parent count");
        const auto n = static_cast<std::uint32_t>(n_long);
        if (std::filesystem::exists(argv[5]) || std::filesystem::exists(argv[6]))
            throw std::runtime_error("output already exists");
        const std::filesystem::path stage_dir(argv[7]);
        if (std::filesystem::exists(stage_dir)) throw std::runtime_error("stage directory exists");
        std::filesystem::create_directories(stage_dir);
        static_assert(sizeof(beam::State128) == kStateStorage);
        static_assert(beam::STATE_LEN == kStateLength && beam::MOVE_COUNT == kMoves);
        auto parents = read_exact<beam::State128>(parents_path, n);
        for (const auto& state : parents) {
            for (std::uint32_t i = 0; i < kStateLength; ++i)
                if (state.v[i] >= kClasses) throw std::runtime_error("invalid state value");
            for (std::uint32_t i = kStateLength; i < kStateStorage; ++i)
                if (state.v[i] != 0) throw std::runtime_error("nonzero parent padding");
        }
        int device = 0;
        cudaDeviceProp prop{};
        BEAM_CUDA_CHECK(cudaGetDevice(&device));
        BEAM_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        std::cout << "device=" << prop.name << " capability=" << prop.major << "." << prop.minor
                  << " dtype=" << dtype << " parents=" << n << " candidates=" << n * kMoves << '\n';

        DeviceBuffers buffers;
        const auto load = [&](const std::string& name, std::size_t count) {
            return load_weight(buffers, weights, name, dtype, count);
        };
        const half* input_weight = load("input_weight_hxk", std::size_t(kStateLength) * kClasses * kHidden1);
        const half* input_bias = load("input_bias", kHidden1);
        const half* hidden_weight = load("hidden_weight_hxk", std::size_t(kHidden1) * kHidden2);
        const half* hidden_bias = load("hidden_bias", kHidden2);
        const half* output_weight = load("output_weight_hxk", std::size_t(kHidden2) * kMoves);
        const half* output_bias = load("output_bias", kMoves);
        std::vector<const half*> fc1w, fc1b, fc2w, fc2b;
        for (std::uint32_t i = 0; i < kResiduals; ++i) {
            const auto prefix = std::string("residual") + std::to_string(i);
            fc1w.push_back(load(prefix + "_fc1_weight_hxk", std::size_t(kHidden2) * kHidden2));
            fc1b.push_back(load(prefix + "_fc1_bias", kHidden2));
            fc2w.push_back(load(prefix + "_fc2_weight_hxk", std::size_t(kHidden2) * kHidden2));
            fc2b.push_back(load(prefix + "_fc2_bias", kHidden2));
        }
        const beam::Stream1NetworkDims dims{
            kStateLength, kClasses, kHidden1, kHidden2, kResiduals, kMoves,
            dtype == "fp16" ? beam::STREAM1_DTYPE_FP16 : beam::STREAM1_DTYPE_BF16,
            beam::STREAM1_NORM_NONE};
        beam::Stream1NetworkView network{
            input_weight, input_bias, nullptr, nullptr, hidden_weight, hidden_bias, nullptr, nullptr,
            fc1w.data(), fc1b.data(), nullptr, nullptr, fc2w.data(), fc2b.data(), nullptr, nullptr,
            output_weight, output_bias, dims};
        auto* d_parents = buffers.upload(parents);
        auto* d_base = buffers.upload(std::vector<std::uint64_t>{0});
        auto* d_count = buffers.upload(std::vector<std::uint32_t>{n});
        auto* d_scores = buffers.alloc<std::uint32_t>(std::size_t(n) * kMoves);
        beam::Stream1CutlassScratch scratch{
            buffers.alloc<half>(std::size_t(n) * kHidden1),
            buffers.alloc<half>(std::size_t(n) * kHidden2),
            buffers.alloc<half>(std::size_t(n) * kHidden2),
            buffers.alloc<half>(std::size_t(n) * kMoves)};
        BEAM_CUDA_CHECK(cudaMemset(d_scores, 0xff, std::size_t(n) * kMoves * sizeof(std::uint32_t)));
        BEAM_CUDA_CHECK(cudaMemset(scratch.hidden1, 0xff, std::size_t(n) * kHidden1 * sizeof(half)));
        BEAM_CUDA_CHECK(cudaMemset(scratch.hidden2, 0xff, std::size_t(n) * kHidden2 * sizeof(half)));
        BEAM_CUDA_CHECK(cudaMemset(scratch.residual_tmp, 0xff, std::size_t(n) * kHidden2 * sizeof(half)));
        BEAM_CUDA_CHECK(cudaMemset(scratch.output, 0xff, std::size_t(n) * kMoves * sizeof(half)));
        for (std::uint32_t blocks = 0; blocks <= kResiduals; ++blocks) {
            network.dims.residual_count = blocks;
            beam::stream1_inference_cutlass_cuda(d_parents, d_base, d_count, nullptr,
                                                network, scratch, d_scores, n, nullptr);
            BEAM_CUDA_CHECK(cudaGetLastError());
            BEAM_CUDA_CHECK(cudaDeviceSynchronize());
            if (blocks == 0) {
                std::vector<std::uint16_t> embedding(std::size_t(n) * kHidden1);
                BEAM_CUDA_CHECK(cudaMemcpy(embedding.data(), scratch.hidden1,
                                          embedding.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
                write_new(stage_dir / "input.bin", embedding);
            }
            const half* layer = (blocks % 2 == 0) ? scratch.hidden2 : scratch.hidden1;
            std::vector<std::uint16_t> stage(std::size_t(n) * kHidden2);
            BEAM_CUDA_CHECK(cudaMemcpy(stage.data(), layer, stage.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
            const auto name = blocks == 0 ? "hidden.bin" : "residual" + std::to_string(blocks - 1) + ".bin";
            write_new(stage_dir / name, stage);
        }
        std::vector<std::uint32_t> scores(std::size_t(n) * kMoves);
        std::vector<std::uint16_t> raw(std::size_t(n) * kMoves);
        BEAM_CUDA_CHECK(cudaMemcpy(scores.data(), d_scores, scores.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
        BEAM_CUDA_CHECK(cudaMemcpy(raw.data(), scratch.output, raw.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
        for (const auto value : scores) if (value > beam::SCORE_MAX_KEY)
            throw std::runtime_error("missing or invalid score");
        write_new(argv[5], scores);
        write_new(argv[6], raw);
        std::cout << "completed_candidates=" << scores.size() << '\n';
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "probe failed: " << exc.what() << '\n';
        return 1;
    }
}
