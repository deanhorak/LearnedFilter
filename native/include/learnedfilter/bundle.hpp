#pragma once

#include "learnedfilter/audio.hpp"
#include "learnedfilter/filter.hpp"
#include <filesystem>

namespace learnedfilter {
struct Bundle {
    Weights weights;
    FrontendParameters frontend;
    std::vector<float> threshold_scales;
};
Bundle load_bundle(const std::filesystem::path& path);
} // namespace learnedfilter
