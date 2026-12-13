// Single-rank adapter. All sorting, deduplication, histogram construction,
// threshold selection and final row selection execute in the donor's CUDA TUs.
#include <cuda_runtime.h>
#include "stream4.hpp"
#include "threshold.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace beam;
namespace {
constexpr unsigned cap = 128, slots = 2 * cap;
constexpr unsigned blocks = (slots + 255) / 256;
constexpr unsigned temp_bytes = 8U << 20; // Same as the donor's union test.

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template<class T> struct Device {
    T* p{};
    explicit Device(std::size_t size) {
        check(cudaMalloc(&p, size * sizeof(T)));
        check(cudaMemset(p, 0, size * sizeof(T)));
    }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
};

template<class T> std::vector<T> read(const T* device, std::size_t count) {
    std::vector<T> host(count);
    if (count) check(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

void print_rows(const std::vector<CandidateMeta>& rows) {
    std::cout << '[';
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (i) std::cout << ',';
        std::array<std::uint32_t, 8> words{};
        static_assert(sizeof(words) == sizeof(CandidateMeta));
        std::memcpy(words.data(), &rows[i], sizeof(words));
        std::cout << '[';
        for (std::size_t w = 0; w < words.size(); ++w) std::cout << (w ? "," : "") << words[w];
        std::cout << ']';
    }
    std::cout << ']';
}

void print_histogram(const std::uint64_t* histogram) {
    const auto bins = read(histogram, SCORE_BIN_COUNT);
    std::cout << '[';
    bool comma = false;
    for (std::size_t i = 0; i < bins.size(); ++i) {
        if (!bins[i]) continue;
        std::cout << (comma ? "," : "") << '[' << i << ',' << bins[i] << ']';
        comma = true;
    }
    std::cout << ']';
}

void capture() {
    unsigned beam_width, lengths[2];
    if (!(std::cin >> beam_width >> lengths[0] >> lengths[1]) ||
        !beam_width || beam_width > slots || lengths[0] > cap || lengths[1] > cap)
        throw std::runtime_error("invalid beam or bank size");
    // Low-score poison makes accidental reads past clean prefixes visible.
    std::vector<CandidateMeta> host(slots, CandidateMeta{{91, 92}, 99, 0, 1});
    for (unsigned bank = 0; bank < 2; ++bank) {
        for (unsigned i = 0; i < lengths[bank]; ++i) {
            std::array<std::uint32_t, 8> words{};
            for (auto& w : words) if (!(std::cin >> w)) throw std::runtime_error("truncated row");
            if (words[6] > SCORE_MAX_KEY) throw std::runtime_error("score outside donor bins");
            std::memcpy(&host[bank * cap + i], words.data(), sizeof(CandidateMeta));
        }
    }
    std::cin >> std::ws;
    if (!std::cin.eof()) throw std::runtime_error("trailing rows");
    Device<CandidateMeta> states(slots), value(slots), reduced_value(slots), selected(slots);
    Device<Hash128> key(slots), reduced_key(slots);
    Device<unsigned> clean(2), dirty(2), busy(2), active(2), snapshot(2);
    Device<unsigned> flags(slots), block_count(blocks), offsets(blocks), count(1);
    Device<unsigned> score_a(slots), score_b(slots), hist_a(2 * SCORE_BIN_COUNT), hist_b(2 * SCORE_BIN_COUNT);
    Device<std::uint64_t> count_a(slots), count_b(slots), histogram(SCORE_BIN_COUNT);
    Device<unsigned char> temp(temp_bytes);
    Device<unsigned> cutoff(2), initialized(2), cutoff_slot(1);
    Device<FinalRequest> requests(slots);
    Device<unsigned> request_count(1), send_count(1), send_offsets(2);
    check(cudaMemcpy(states.p, host.data(), slots * sizeof(CandidateMeta), cudaMemcpyHostToDevice));
    check(cudaMemcpy(dirty.p, lengths, sizeof(lengths), cudaMemcpyHostToDevice));
    // Histogram publication ping-pong is independent of physical bank A/B.
    const unsigned pubs[2]{0, 1};
    check(cudaMemcpy(active.p, pubs, sizeof(pubs), cudaMemcpyHostToDevice));
    for (unsigned bank = 0; bank < 2; ++bank) {
        stream4_shard_job_cuda(states.p + bank * cap, clean.p + bank, dirty.p + bank, busy.p + bank,
            UINT32_THRESHOLD_MAX, cap, key.p, reduced_key.p, value.p, reduced_value.p, score_a.p,
            score_b.p, count_a.p, count_b.p, flags.p, block_count.p, offsets.p, count.p,
            hist_a.p + bank * SCORE_BIN_COUNT, hist_b.p + bank * SCORE_BIN_COUNT,
            active.p + bank, temp.p, temp_bytes, nullptr);
    }
    auto sizes = read(clean.p, 2);
    if (sizes[0] > cap || sizes[1] > cap) throw std::runtime_error("invalid physical clean counts");
    std::cout << "{\"a\":";
    print_rows(read(states.p, sizes[0]));
    std::cout << ",\"b\":";
    print_rows(read(states.p + cap, sizes[1]));
    threshold_build_conservative_histogram_cuda(hist_a.p, hist_b.p, active.p, snapshot.p,
        histogram.p, 1, 2, nullptr);
    std::cout << ",\"online_hist\":";
    print_histogram(histogram.p);
    threshold_update_periodic_cuda(histogram.p, cutoff.p, initialized.p, cutoff_slot.p, beam_width, nullptr);
    auto slot = read(cutoff_slot.p, 1)[0] & 1U;
    std::cout << ",\"online_threshold\":" << read(cutoff.p + slot, 1)[0]
              << ",\"online_initialized\":" << read(initialized.p + slot, 1)[0];
    threshold_build_exact_bank_union_histogram_cuda(states.p, clean.p, histogram.p, 1, cap, nullptr);
    std::cout << ",\"pressure_hist\":";
    print_histogram(histogram.p);

    // The dispatcher passes the drained snapshot's safe sort bound and keeps
    // every clean row until the final exact threshold is known.
    stream4_finalize_logical_shard_union_cuda(states.p, clean.p, dirty.p, busy.p, UINT32_THRESHOLD_MAX, cap,
        key.p, reduced_key.p, value.p, reduced_value.p, score_a.p, score_b.p, count_a.p, count_b.p,
        flags.p, block_count.p, offsets.p, count.p, hist_a.p, hist_b.p, active.p,
        temp.p, temp_bytes, nullptr, std::max(1U, sizes[0] + sizes[1]));
    sizes = read(clean.p, 2);
    if (sizes[0] > cap || sizes[1] > cap) throw std::runtime_error("invalid union counts");
    std::cout << ",\"union_counts\":[" << sizes[0] << ',' << sizes[1] << "],\"union\":";
    // The donor compacts from slot 0 and spills to bank B only after filling A.
    if (sizes[1] && sizes[0] != cap) throw std::runtime_error("noncontiguous logical union");
    print_rows(read(states.p, sizes[0] + sizes[1]));
    threshold_build_local_histogram_cuda(hist_a.p, hist_b.p, active.p, snapshot.p, histogram.p, 2, nullptr);
    std::cout << ",\"final_hist\":";
    print_histogram(histogram.p);
    threshold_select_cuda(histogram.p, cutoff.p, initialized.p, cutoff_slot.p, beam_width, nullptr);
    slot = read(cutoff_slot.p, 1)[0] & 1U;
    const auto final_threshold = read(cutoff.p + slot, 1)[0];
    std::cout << ",\"threshold\":" << final_threshold << ",\"phase_counts\":[";
    for (unsigned phase = 0; phase < 2; ++phase) {
        final_count_score_phase_cuda(states.p, clean.p, flags.p, block_count.p, offsets.p, count.p,
            final_threshold, phase, 2, cap, cap, nullptr);
        std::cout << (phase ? "," : "") << read(count.p, 1)[0];
    }
    final_filter_load_balance_cuda(states.p, clean.p, flags.p, block_count.p, offsets.p, selected.p, count.p,
        requests.p, request_count.p, send_count.p, send_offsets.p, final_threshold, 0, 1, 0, beam_width,
        slots, 2, cap, cap, nullptr);
    const auto kept = read(count.p, 1)[0];
    if (kept > beam_width || read(request_count.p, 1)[0] != kept)
        throw std::runtime_error("invalid single-rank output counts");
    std::cout << "],\"selected\":";
    print_rows(read(selected.p, kept));
    std::cout << "}\n";
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
}
} // namespace

int main() {
    try {
        check(cudaSetDevice(0));
        capture();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "CUDA logical union oracle failed: " << e.what() << '\n';
        return 1;
    }
}
