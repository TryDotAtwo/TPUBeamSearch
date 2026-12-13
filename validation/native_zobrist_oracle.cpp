// Compile with the pinned MultiGPUBeamSearch src/hash.cpp and geometry defines.
// Writes the complete source table in TPU's four-plane uint32 layout.
#include "hash.hpp"

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 4) throw std::invalid_argument("classes seed output");
    const auto classes = std::stoul(argv[1]);
    const auto seed = std::stoull(argv[2], nullptr, 0);
    if (classes == 0 || classes > beam::STATE_VALUE_PAD) throw std::invalid_argument("classes");
    const auto table = beam::make_deterministic_zobrist(seed);
    const auto plane = beam::STATE_STORAGE_LEN * classes;
    std::vector<std::uint32_t> words(4 * plane);
    for (std::size_t p = 0; p < beam::STATE_STORAGE_LEN; ++p) {
        for (std::size_t value = 0; value < classes; ++value) {
            const auto h = table[p][value];
            const auto offset = p * classes + value;
            words[offset] = static_cast<std::uint32_t>(h.lo);
            words[plane + offset] = static_cast<std::uint32_t>(h.lo >> 32U);
            words[2 * plane + offset] = static_cast<std::uint32_t>(h.hi);
            words[3 * plane + offset] = static_cast<std::uint32_t>(h.hi >> 32U);
        }
    }
    std::ofstream out(argv[3], std::ios::binary);
    out.write(reinterpret_cast<const char*>(words.data()), words.size() * sizeof(words[0]));
    if (!out) throw std::runtime_error("failed to write oracle");
}
