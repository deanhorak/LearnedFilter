#include "learnedfilter/corpus.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

namespace learnedfilter {
Corpus load_corpus(const std::filesystem::path& path) {
    if constexpr (std::endian::native != std::endian::little)
        throw std::runtime_error("Native corpus reader currently requires a little-endian host");
    std::ifstream input(path, std::ios::binary);
    char magic[8];
    std::uint32_t sizes[3];
    if (!input.read(magic, 8) || std::string(magic, 8) != "LFCORP01" ||
        !input.read(reinterpret_cast<char*>(sizes), 12)) throw std::runtime_error("Bad corpus header");
    Corpus result;
    result.clips = sizes[0]; result.length = sizes[1]; result.dimensions = sizes[2];
    if (!result.clips || result.clips > 200000 ||
        !((result.length == 98 && result.dimensions == 40) || result.pcm()))
        throw std::runtime_error("Unsupported corpus dimensions");
    const auto elements = result.clips * result.length * result.dimensions;
    if (std::filesystem::file_size(path) != 20 + result.clips * 4 + elements * 4)
        throw std::runtime_error("Corpus size mismatch");
    result.labels.resize(result.clips); result.values.resize(elements);
    if (!input.read(reinterpret_cast<char*>(result.labels.data()), result.clips * 4) ||
        !input.read(reinterpret_cast<char*>(result.values.data()), elements * 4))
        throw std::runtime_error("Truncated corpus");
    if (!std::all_of(result.values.begin(), result.values.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("Non-finite corpus values");
    return result;
}
} // namespace learnedfilter
