#pragma once
#include <array>
#include <filesystem>
#include <span>
#include <vector>

namespace learnedfilter {
class Baseline {
public:
    explicit Baseline(const std::filesystem::path& path);
    void reset() noexcept;
    void step(std::span<const float> frame);
    std::span<const float> logits() noexcept;
    std::size_t state_bytes() const noexcept;
private:
    bool cnn_{};
    std::size_t classes_{}, frames_{};
    std::vector<float> weights_, logits_;
    std::array<double, 80> sums_{};
    std::array<float, 80> summary_{};
    std::array<float, 32> a_{}, b_{};
    std::array<float, 2 * 5 * 32> ring_{};
};
} // namespace learnedfilter
