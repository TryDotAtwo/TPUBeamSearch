#include "stream1_ensemble_libtorch.hpp"

#include <ATen/Context.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/version.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

namespace fs = std::filesystem;
using beam::stream1_libtorch::NativeEnsemble;
using beam::stream1_libtorch::read_binary_exact;
using beam::stream1_libtorch::read_text_exact;

int parse_nonnegative_int(std::string_view text) {
    int value = -1;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < 0) {
        throw std::invalid_argument("batch and device must be nonnegative integers");
    }
    return value;
}

}  // namespace

int main(int argc, char** argv) try {
    static_assert(std::endian::native == std::endian::little);
    const bool timed = argc == 7 && std::string_view(argv[6]) == "--timed";
    if (argc != 6 && !timed) {
        throw std::invalid_argument(
            "usage: cube555_native_key_dump <probe-dir> <corpus> <batch> <device> <keys.bin> [--timed]");
    }
    const fs::path probe = argv[1];
    const fs::path corpus = argv[2];
    const int batch = parse_nonnegative_int(argv[3]);
    const int device_ordinal = parse_nonnegative_int(argv[4]);
    const auto manifest_text = read_text_exact(probe / "ensemble.json");
    const auto manifest = nlohmann::json::parse(manifest_text);
    const auto& members = manifest.at("models");
    if (members.size() != 1 || members.at(0).at("family") != "cube555_mlp" ||
        members.at(0).at("coefficient") != 1.0 ||
        manifest.at("calibration_frontier_file") != corpus.filename().string()) {
        throw std::invalid_argument("expected the single ResMLPQ probe and its named corpus");
    }

    const auto corpus_bytes = fs::file_size(corpus);
    const auto parents = static_cast<std::int64_t>(corpus_bytes / beam::STATE_STORAGE_LEN);
    if (corpus_bytes % beam::STATE_STORAGE_LEN || batch == 0 || parents < batch) {
        throw std::invalid_argument("invalid padded corpus or inference batch size");
    }
    auto padded = read_binary_exact(corpus, corpus_bytes);
    for (std::size_t row = 0; row < padded.size(); row += beam::STATE_STORAGE_LEN) {
        const auto* state = padded.data() + row;
        if (std::any_of(state + beam::STATE_LEN, state + beam::STATE_STORAGE_LEN,
                        [](std::uint8_t byte) { return byte != 0; })) {
            throw std::invalid_argument("corpus state padding must be zero");
        }
    }

    c10::cuda::CUDAGuard guard(device_ordinal);
    c10::InferenceMode inference;
    const torch::Device device(torch::kCUDA, device_ordinal);
    NativeEnsemble model(probe, device, batch);
    if (model.use_cutlass) {
        throw std::invalid_argument("select BEAM_ENSEMBLE_BACKEND=libtorch");
    }
    const auto states = torch::from_blob(padded.data(), {parents, beam::STATE_STORAGE_LEN},
                                         torch::TensorOptions().dtype(torch::kUInt8))
                            .to(device).narrow(1, 0, beam::STATE_LEN);
    auto keys = torch::empty({parents, beam::MOVE_COUNT}, states.options().dtype(torch::kInt32));
    auto numeric_guard = torch::zeros({1}, keys.options());
    auto* key_data = reinterpret_cast<std::uint32_t*>(keys.data_ptr<std::int32_t>());
    auto* error_data = reinterpret_cast<std::uint32_t*>(numeric_guard.data_ptr<std::int32_t>());
    const auto stream = c10::cuda::getCurrentCUDAStream(device_ordinal);
    const auto score_full_corpus = [&] {
        for (std::int64_t offset = 0; offset < parents; offset += batch) {
            const auto count = std::min<std::int64_t>(batch, parents - offset);
            model.score(states.narrow(0, offset, count), key_data + offset * beam::MOVE_COUNT,
                        error_data, stream.stream());
        }
    };
    nlohmann::json result = {
        {"backend", "libtorch"}, {"dtype", "<u4"}, {"shape", {parents, beam::MOVE_COUNT}},
        {"layout", "parent-major, manifest move order"}, {"batch", batch},
        {"inference_microbatch", model.inference_micro},
        {"corpus_sha256", picosha2::hash256_hex_string(padded)},
        {"probe_manifest_sha256", picosha2::hash256_hex_string(manifest_text)},
    };

    if (timed) {
        const auto weights = probe / members.at(0).at("weights_dir").get<std::string>();
        const auto member_text = read_text_exact(weights / "manifest.json");
        const auto member = nlohmann::json::parse(member_text);
        if (member.at("graph_hash") != manifest.at("graph_hash")) {
            throw std::invalid_argument("probe and model graph identities differ");
        }
        result["checkpoint_sha256"] = member.at("checkpoint_sha256");
        result["puzzle_info_sha256"] = member.at("puzzle_info_sha256");
        result["model_manifest_sha256"] = picosha2::hash256_hex_string(member_text);
        result["move_names"] = member.at("move_names");

        cudaDeviceProp gpu{};
        int max_sm_clock_khz = 0;
        int runtime_version = 0;
        C10_CUDA_CHECK(cudaGetDeviceProperties(&gpu, device_ordinal));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_sm_clock_khz, cudaDevAttrClockRate, device_ordinal));
        C10_CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
        result["device"] = {{"name", gpu.name}, {"ordinal", device_ordinal},
                            {"compute_capability", {gpu.major, gpu.minor}},
                            {"chip_count", 1}, {"sm_count", gpu.multiProcessorCount},
                            {"max_sm_clock_khz", max_sm_clock_khz}};
        result["precision"] = {{"feature_body", member.at("dtype")},
                               {"head_operand_dtype", "float32"},
                               {"head_cublas_allows_tf32", at::globalContext().allowTF32CuBLAS()},
                               {"body_cublas_allows_reduced_fp16_accumulation",
                                at::globalContext().allowFP16ReductionCuBLAS()}};
        result["runtime_versions"] = {{"libtorch", TORCH_VERSION}, {"cuda_runtime", runtime_version}};

        using Clock = std::chrono::steady_clock;
        constexpr int warmups = 5;
        constexpr int samples = 12;
        std::array<double, samples> synchronized_seconds{};
        std::array<double, samples> cuda_event_seconds{};
        at::cuda::CUDAEvent begin(cudaEventDefault), end(cudaEventDefault);
        // Initialize the event pair and wait for input/model placement before scoring.
        begin.record(stream);
        end.record(stream);
        end.synchronize();
        const auto first_started = Clock::now();
        score_full_corpus();
        C10_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
        const auto first_seconds = std::chrono::duration<double>(Clock::now() - first_started).count();
        for (int warmup = 0; warmup < warmups; ++warmup) {
            score_full_corpus();
        }
        C10_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
        for (int sample = 0; sample < samples; ++sample) {
            const auto started = Clock::now();
            begin.record(stream);
            score_full_corpus();
            end.record(stream);
            end.synchronize();
            synchronized_seconds[sample] = std::chrono::duration<double>(Clock::now() - started).count();
            cuda_event_seconds[sample] = begin.elapsed_time(end) / 1000.0;
        }
        result["timing"] = {{"endpoint", "device-resident full-corpus score keys and numeric guard"},
                            {"first_synchronized_seconds", first_seconds}, {"warmup_count", warmups},
                            {"synchronized_sample_seconds", synchronized_seconds},
                            {"cuda_event_sample_seconds", cuda_event_seconds}};
    } else {
        score_full_corpus();
    }

    const auto numeric_error = numeric_guard.item<std::int32_t>();
    result["numeric_error"] = numeric_error;
    if (numeric_error != 0) {
        std::cout << result.dump() << '\n';
        return 2;
    }

    const auto host_keys = keys.cpu();
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(host_keys.data_ptr<std::int32_t>());
    const auto length = static_cast<std::size_t>(host_keys.numel()) * sizeof(std::uint32_t);
    std::ofstream output(argv[5], std::ios::binary);
    output.write(reinterpret_cast<const char*>(bytes), length);
    output.close();
    if (!output) {
        throw std::runtime_error("cannot write the score key output");
    }
    result["key_bytes"] = length;
    result["keys_sha256"] = picosha2::hash256_hex_string(bytes, bytes + length);
    std::cout << result.dump() << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
