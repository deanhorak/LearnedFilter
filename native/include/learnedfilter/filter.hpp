#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace learnedfilter {

enum class Mode { Dense, Accepted, Sparse, Hybrid };

struct Weights {
    std::size_t inputs{}, hidden{}, classes{};
    float leak{0.5F};
    std::vector<float> matrix;  // Column major: matrix[j * hidden + i].
    std::vector<float> bias;
    std::vector<float> readout; // Row major: readout[c * hidden + i].
    std::vector<float> readout_bias;
    bool mean_pooling{false};
    std::vector<float> gate_bias; // Empty for leaky cell; otherwise FastGRNN.
    float zeta{1.F}, nu{0.F}; // Already sigmoid-transformed scalar parameters.
    void validate() const;
};

const char* dense_backend() noexcept;

class Filter {
public:
    // Weights must outlive the filter and remain immutable.
    Filter(const Weights& weights, Mode mode, std::span<const float> thresholds,
           std::size_t crossover = 0, std::size_t rebuild_interval = 0);
    void reset() noexcept;
    void step(std::span<const float> frame);
    // The same affine path exposed for controlled-activity kernel measurements.
    // This advances the affine/rebuild counter but does not evolve hidden state.
    void update_affine(std::span<const float> joined);
    std::span<const float> logits() noexcept;
    std::span<const float> hidden() const noexcept { return h_; }
    std::span<const float> accepted() const noexcept { return q_; }
    std::span<const float> accumulator() const noexcept { return a_; }
    std::span<const float> joined() const noexcept { return u_; }
    std::size_t changed_count() const noexcept { return changed_; }
    bool used_dense() const noexcept { return dense_; }
    std::size_t state_bytes() const noexcept;

private:
    void recompute(std::span<const float> values) noexcept;
    const Weights& w_;
    Mode mode_;
    std::size_t crossover_, rebuild_interval_, frames_{}, changed_{};
    bool dense_{}, activation_valid_{};
    std::vector<float> h_, q_, a_, u_, delta_, thresholds_, logits_, activation_;
    std::vector<float> gate_, sum_, pooled_;
    std::vector<std::size_t> indices_;
};
} // namespace learnedfilter
