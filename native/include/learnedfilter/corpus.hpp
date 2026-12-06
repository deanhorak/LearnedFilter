#pragma once
#include "learnedfilter/audio.hpp"
#include <cstdint>
#include <filesystem>
#include <vector>

namespace learnedfilter {
struct Corpus {
    std::size_t clips{}, length{}, dimensions{};
    std::vector<std::uint32_t> labels;
    std::vector<float> values;
    bool pcm() const { return length == 16000 && dimensions == 1; }
    const float* clip(std::size_t index) const { return values.data() + index * length * dimensions; }
};
Corpus load_corpus(const std::filesystem::path& path);
} // namespace learnedfilter
