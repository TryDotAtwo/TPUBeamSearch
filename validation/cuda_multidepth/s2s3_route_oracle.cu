// Four virtual ranks on one GPU: donor's Stream2 and Stream3 owner partition.
// This tests routing records and buffers, not NCCL or a real four-GPU run.
#include <cuda_runtime.h>
#include "stream2.hpp"
#include "stream3.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace beam;
namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void read_exact(std::ifstream& input, void* dst, std::size_t bytes) {
    if (bytes && !input.read(static_cast<char*>(dst), bytes))
        throw std::runtime_error("truncated input");
}
template<class T> struct Device {
    T* p{};
    explicit Device(std::size_t n) {
        check(cudaMalloc(&p, std::max<std::size_t>(n, 1) * sizeof(T)));
        check(cudaMemset(p, 0, std::max<std::size_t>(n, 1) * sizeof(T)));
    }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
};
template<class T> std::vector<T> fetch(const T* p, std::size_t n) {
    std::vector<T> values(n);
    if (n) check(cudaMemcpy(values.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return values;
}
template<class T> void print_words(const std::vector<T>& values) {
    static_assert(sizeof(T) % sizeof(std::uint32_t) == 0);
    std::cout << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) std::cout << ',';
        std::array<std::uint32_t, sizeof(T) / sizeof(std::uint32_t)> words{};
        std::memcpy(words.data(), &values[i], sizeof(T));
        std::cout << '[';
        for (std::size_t j = 0; j < words.size(); ++j)
            std::cout << (j ? "," : "") << words[j];
        std::cout << ']';
    }
    std::cout << ']';
}

void run(const char* path, std::uint16_t rank) {
    static_assert(STATE_LEN == 120 && STATE_STORAGE_LEN == 128 &&
                  MOVE_COUNT >= 1 && MOVE_COUNT <= 255);
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open input");
    char magic[8];
    read_exact(input, magic, sizeof(magic));
    if (std::memcmp(magic, "TBSDEP01", sizeof(magic))) throw std::runtime_error("bad magic");
    std::uint32_t header[4];
    read_exact(input, header, sizeof(header));
    const std::uint32_t capacity = header[0], count = header[1], batch = header[2], depth = header[3];
    if (!capacity || capacity > 256 || count > capacity || !batch || batch > 16 ||
        capacity % batch || !depth) throw std::runtime_error("invalid geometry");
    std::vector<State128> parents(capacity), central(1);
    std::vector<std::uint8_t> generators(MOVE_COUNT * STATE_STORAGE_LEN);
    std::vector<Hash128> zobrist(STATE_STORAGE_LEN * STATE_VALUE_PAD);
    std::vector<std::uint32_t> scores(capacity * MOVE_COUNT);
    read_exact(input, parents.data(), parents.size() * sizeof(parents[0]));
    read_exact(input, generators.data(), generators.size());
    read_exact(input, central.data(), sizeof(State128));
    read_exact(input, zobrist.data(), zobrist.size() * sizeof(Hash128));
    read_exact(input, scores.data(), scores.size() * sizeof(scores[0]));
    if (input.peek() != std::ifstream::traits_type::eof()) throw std::runtime_error("trailing input");
    for (const auto& state : parents)
        for (std::size_t i = 0; i < STATE_STORAGE_LEN; ++i)
            if (state.v[i] >= STATE_VALUE_PAD) throw std::runtime_error("state value out of range");
    for (auto v : generators) if (v >= STATE_STORAGE_LEN) throw std::runtime_error("generator out of range");
    for (auto v : scores) if (v > SCORE_MAX_KEY) throw std::runtime_error("score outside donor bins");

    const std::uint32_t candidate_slots = batch * MOVE_COUNT;
    const std::uint32_t block_count = (candidate_slots + 255) / 256;
    constexpr std::size_t temp_bytes = 8U << 20;
    Device<State128> dp(capacity), dc(1);
    Device<std::uint8_t> dg(generators.size());
    Device<Hash128> dz(zobrist.size()), hashes(candidate_slots), compact_key(candidate_slots),
        reduce_key(candidate_slots), unique_key(candidate_slots);
    Device<std::uint64_t> base(1), compact_val(candidate_slots), reduce_val(candidate_slots),
        unique_val(candidate_slots);
    Device<std::uint32_t> n(1), score(candidate_slots), flags(candidate_slots),
        block_counts(block_count), block_offsets(block_count), unique_count(1), local_count(1),
        send_count(4), send_offsets(5), owners(candidate_slots), solved_flag(1), stop_flag(1),
        solved_count(1), solved_overflow(1), solved_depth(candidate_slots);
    Device<CandidateMeta> pending(candidate_slots), remote(candidate_slots), solved_meta(candidate_slots);
    Device<unsigned char> temp(temp_bytes);
    check(cudaMemcpy(dp.p, parents.data(), parents.size() * sizeof(State128), cudaMemcpyHostToDevice));
    check(cudaMemcpy(dc.p, central.data(), sizeof(State128), cudaMemcpyHostToDevice));
    check(cudaMemcpy(dg.p, generators.data(), generators.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(dz.p, zobrist.data(), zobrist.size() * sizeof(Hash128), cudaMemcpyHostToDevice));

    Stream2SolvedBuffers solved{};
    solved.solved_flag = solved_flag.p;
    solved.stop_flag = stop_flag.p;
    solved.solved_count = solved_count.p;
    solved.solved_overflow = solved_overflow.p;
    solved.solved_meta_list = solved_meta.p;
    solved.solved_depth_list = solved_depth.p;
    solved.solved_result_capacity = candidate_slots;
    solved.stop_on_found = 0;
    std::cout << "{\"batches\":[";
    for (std::uint32_t offset = 0; offset < capacity; offset += batch) {
        const std::uint32_t current = offset < count ? std::min(batch, count - offset) : 0U;
        const std::uint64_t parent_base = offset;
        check(cudaMemcpy(base.p, &parent_base, sizeof(parent_base), cudaMemcpyHostToDevice));
        check(cudaMemcpy(n.p, &current, sizeof(current), cudaMemcpyHostToDevice));
        check(cudaMemcpy(score.p, scores.data() + offset * MOVE_COUNT,
                         candidate_slots * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
        check(cudaMemset(solved_flag.p, 0, sizeof(std::uint32_t)));
        check(cudaMemset(stop_flag.p, 0, sizeof(std::uint32_t)));
        check(cudaMemset(solved_count.p, 0, sizeof(std::uint32_t)));
        check(cudaMemset(solved_overflow.p, 0, sizeof(std::uint32_t)));
        stream2_hash_goal_cuda(dp.p, base.p, n.p, dg.p, dc.p, dz.p, hashes.p,
                               0, 0, batch, depth, 0, solved, nullptr);
        stream3_pack_threshold_cuda(score.p, hashes.p, base.p, n.p, compact_key.p, compact_val.p,
            reduce_key.p, reduce_val.p, unique_key.p, unique_val.p, flags.p, block_counts.p,
            block_offsets.p, unique_count.p, temp.p, temp_bytes, UINT32_THRESHOLD_MAX,
            batch, candidate_slots, nullptr);
        stream3_restore_owner_split_cuda(unique_key.p, unique_val.p, unique_count.p, base.p,
            pending.p, local_count.p, remote.p, send_count.p, send_offsets.p, owners.p,
            rank, 4, batch, candidate_slots, nullptr);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        const auto total = fetch(local_count.p, 1)[0];
        const auto offsets = fetch(send_offsets.p, 5);
        if (total > candidate_slots || offsets.back() > candidate_slots ||
            total + offsets.back() != fetch(unique_count.p, 1)[0])
            throw std::runtime_error("invalid native routed count");
        if (offset) std::cout << ',';
        std::cout << "{\"base\":" << offset << ",\"count\":" << current << ",\"hashes\":";
        print_words(fetch(hashes.p, current * MOVE_COUNT));
        std::cout << ",\"records\":";
        print_words(fetch(pending.p, total));
        std::cout << ",\"remote\":";
        print_words(fetch(remote.p, offsets.back()));
        std::cout << ",\"send_count\":[";
        const auto counts = fetch(send_count.p, 4);
        for (std::size_t i = 0; i < counts.size(); ++i) std::cout << (i ? "," : "") << counts[i];
        std::cout << "],\"send_offsets\":[";
        for (std::size_t i = 0; i < offsets.size(); ++i) std::cout << (i ? "," : "") << offsets[i];
        std::cout << ']';
        std::cout << ",\"solved_count\":" << fetch(solved_count.p, 1)[0]
                  << ",\"solved_overflow\":" << fetch(solved_overflow.p, 1)[0] << '}';
    }
    std::cout << "]}\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: s2s3_route_oracle input.bin rank");
        const int rank = std::stoi(argv[2]);
        if (rank < 0 || rank >= 4) throw std::runtime_error("rank out of range");
        check(cudaSetDevice(0));
        run(argv[1], static_cast<std::uint16_t>(rank));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "CUDA S2/S3 oracle failed: " << e.what() << '\n';
        return 1;
    }
}
