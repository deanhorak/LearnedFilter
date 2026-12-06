#pragma once

#include <array>
#include <complex>
#include <filesystem>
#include <span>

namespace learnedfilter {
using PCM = std::array<float, 16000>;
using Frame = std::array<float, 40>;
struct FrontendParameters {
    Frame mean{}, scale{};
    std::array<float, 400> window{};
    std::array<float, 40 * 257> mel{};
};

PCM read_wave(const std::filesystem::path& path);

class Frontend {
public:
    explicit Frontend(const FrontendParameters& parameters);
    // index in [0,98); caller provides resident, normalized PCM.
    void frame(const PCM& pcm, std::size_t index, Frame& output);
private:
    const FrontendParameters& p_;
    std::array<std::complex<double>, 512> fft_{};
    std::array<std::complex<double>, 256> twiddles_{};
    std::array<std::size_t, 512> reverse_{};
    std::array<double, 257> power_{};
};
} // namespace learnedfilter
