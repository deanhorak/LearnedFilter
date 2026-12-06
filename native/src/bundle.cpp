#include "learnedfilter/bundle.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace learnedfilter {
namespace {
std::uint32_t integer(std::istream& stream) {
    unsigned char bytes[4];
    if (!stream.read(reinterpret_cast<char*>(bytes), 4)) throw std::runtime_error("Truncated bundle");
    return static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8) |
        (static_cast<std::uint32_t>(bytes[2]) << 16) | (static_cast<std::uint32_t>(bytes[3]) << 24);
}
float scalar(std::istream& stream) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const auto value = std::bit_cast<float>(integer(stream));
    if (!std::isfinite(value)) throw std::runtime_error("Non-finite bundle value");
    return value;
}
template<class Container> void read(std::istream& stream, Container& array) {
    for (auto& value : array) value = scalar(stream);
}
}

Bundle load_bundle(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    char magic[8];
    if (!stream.read(magic, 8) || std::string(magic, 8) != std::string("LFLT0001", 8))
        throw std::runtime_error("Invalid LearnedFilter bundle magic/version");
    Bundle result;
    auto& w = result.weights;
    w.inputs = integer(stream); w.hidden = integer(stream); w.classes = integer(stream);
    w.leak = scalar(stream);
    if (w.inputs != 40 || w.hidden == 0 || w.hidden > 4096 || w.classes == 0 || w.classes > 4096)
        throw std::runtime_error("Unsupported bundle dimensions");
    const auto joined = w.inputs + w.hidden;
    const auto count = w.hidden * joined + w.hidden + w.classes * w.hidden + w.classes +
        40 * 2 + 400 + 40 * 257 + joined;
    if (std::filesystem::file_size(path) != 24 + 4 * count)
        throw std::runtime_error("Bundle byte count does not match header");
    w.matrix.resize(w.hidden * joined); w.bias.resize(w.hidden);
    w.readout.resize(w.classes * w.hidden); w.readout_bias.resize(w.classes);
    result.threshold_scales.resize(joined);
    read(stream, w.matrix); read(stream, w.bias); read(stream, w.readout); read(stream, w.readout_bias);
    read(stream, result.frontend.mean); read(stream, result.frontend.scale);
    read(stream, result.frontend.window); read(stream, result.frontend.mel);
    read(stream, result.threshold_scales);
    w.validate();
    for (float value : result.frontend.scale)
        if (value <= 0) throw std::runtime_error("Non-positive normalization scale");
    for (float value : result.threshold_scales)
        if (value <= 0) throw std::runtime_error("Non-positive threshold scale");
    return result;
}
} // namespace learnedfilter
