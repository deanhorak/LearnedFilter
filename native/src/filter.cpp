#include "learnedfilter/filter.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#ifdef LEARNEDFILTER_USE_BLAS
#include <cblas.h>
#endif

namespace learnedfilter {
void Weights::validate() const {
    if (!inputs || !hidden || !classes || inputs > 4096 || hidden > 4096 || classes > 4096 ||
        matrix.size() != hidden * (inputs + hidden) || bias.size() != hidden ||
        readout.size() != classes * hidden || readout_bias.size() != classes ||
        !std::isfinite(leak) || leak <= 0 || leak > 1) {
        throw std::invalid_argument("Invalid model dimensions or leak");
    }
    for (const auto* array : {&matrix, &bias, &readout, &readout_bias}) {
        if (!std::all_of(array->begin(), array->end(), [](float x) { return std::isfinite(x); }))
            throw std::invalid_argument("Non-finite weights");
    }
}

const char* dense_backend() noexcept {
#ifdef LEARNEDFILTER_USE_BLAS
    return "cblas_sgemv";
#else
    return "portable_cpp_not_an_optimized_baseline";
#endif
}

Filter::Filter(const Weights& w, Mode mode, std::span<const float> thresholds,
               std::size_t crossover, std::size_t rebuild_interval)
    : w_(w), mode_(mode), crossover_(crossover), rebuild_interval_(rebuild_interval) {
    w.validate();
    const auto joined = w.inputs + w.hidden;
    if (thresholds.size() != joined || crossover > joined ||
        !std::all_of(thresholds.begin(), thresholds.end(),
                     [](float x) { return std::isfinite(x) && x >= 0; }))
        throw std::invalid_argument("Invalid thresholds or crossover");
    h_.resize(w.hidden); q_.resize(joined); a_.resize(w.hidden); u_.resize(joined);
    delta_.resize(joined); indices_.resize(joined); logits_.resize(w.classes);
    thresholds_.assign(thresholds.begin(), thresholds.end());
    reset();
}

void Filter::reset() noexcept {
    std::fill(h_.begin(), h_.end(), 0);
    std::fill(q_.begin(), q_.end(), 0);
    std::fill(u_.begin(), u_.end(), 0);
    std::fill(delta_.begin(), delta_.end(), 0);
    std::fill(logits_.begin(), logits_.end(), 0);
    std::copy(w_.bias.begin(), w_.bias.end(), a_.begin());
    frames_ = changed_ = 0;
    dense_ = false;
}

void Filter::recompute(std::span<const float> values) noexcept {
    std::copy(w_.bias.begin(), w_.bias.end(), a_.begin());
#ifdef LEARNEDFILTER_USE_BLAS
    cblas_sgemv(CblasColMajor, CblasNoTrans, static_cast<int>(w_.hidden),
                static_cast<int>(values.size()), 1.F, w_.matrix.data(),
                static_cast<int>(w_.hidden), values.data(), 1, 1.F, a_.data(), 1);
#else
    for (std::size_t j = 0; j < values.size(); ++j) {
        const float* column = w_.matrix.data() + j * w_.hidden;
        for (std::size_t i = 0; i < w_.hidden; ++i) a_[i] += column[i] * values[j];
    }
#endif
}

void Filter::step(std::span<const float> frame) {
    if (frame.size() != w_.inputs) throw std::invalid_argument("Wrong frame width");
    // Finite-value validation belongs at the input boundary, outside the hot loop.
    std::copy(frame.begin(), frame.end(), u_.begin());
    std::copy(h_.begin(), h_.end(), u_.begin() + static_cast<std::ptrdiff_t>(w_.inputs));
    ++frames_;
    changed_ = 0;
    if (mode_ == Mode::Dense) {
        dense_ = true;
        recompute(u_);
    } else {
        for (std::size_t j = 0; j < u_.size(); ++j) {
            delta_[j] = u_[j] - q_[j];
            if (std::abs(delta_[j]) > thresholds_[j]) {
                indices_[changed_++] = j;
                q_[j] = u_[j];
            }
        }
        dense_ = mode_ == Mode::Accepted ||
            (mode_ == Mode::Hybrid && changed_ > crossover_) ||
            (rebuild_interval_ && frames_ % rebuild_interval_ == 0);
        if (dense_) {
            recompute(q_); // Always b + M q, including the dense fallback.
        } else {
            for (std::size_t k = 0; k < changed_; ++k) {
                const auto j = indices_[k];
                const float* column = w_.matrix.data() + j * w_.hidden;
                const float delta = delta_[j];
                for (std::size_t i = 0; i < w_.hidden; ++i) a_[i] += column[i] * delta;
            }
        }
    }
    for (std::size_t i = 0; i < w_.hidden; ++i)
        h_[i] = (1.F - w_.leak) * h_[i] + w_.leak * std::tanh(a_[i]);
}

std::span<const float> Filter::logits() noexcept {
#ifdef LEARNEDFILTER_USE_BLAS
    std::copy(w_.readout_bias.begin(), w_.readout_bias.end(), logits_.begin());
    cblas_sgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(w_.classes),
                static_cast<int>(w_.hidden), 1.F, w_.readout.data(),
                static_cast<int>(w_.hidden), h_.data(), 1, 1.F, logits_.data(), 1);
#else
    for (std::size_t c = 0; c < w_.classes; ++c) {
        float value = w_.readout_bias[c];
        for (std::size_t i = 0; i < w_.hidden; ++i) value += w_.readout[c * w_.hidden + i] * h_[i];
        logits_[c] = value;
    }
#endif
    return logits_;
}

std::size_t Filter::state_bytes() const noexcept {
    return (h_.size() + q_.size() + a_.size() + u_.size() + delta_.size() + thresholds_.size()
            + logits_.size()) * sizeof(float) + indices_.size() * sizeof(std::size_t);
}
} // namespace learnedfilter
