#include "learnedfilter/baselines.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

#ifdef LEARNEDFILTER_USE_BLAS
#include <cblas.h>
#endif

namespace learnedfilter {
namespace {
void linear(const float* weights, const float* bias, const float* x, float* y,
            std::size_t rows, std::size_t columns, bool relu = false) noexcept {
    std::copy_n(bias, rows, y);
#ifdef LEARNEDFILTER_USE_BLAS
    cblas_sgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(rows), static_cast<int>(columns),
                1.F, weights, static_cast<int>(columns), x, 1, 1.F, y, 1);
#else
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t j = 0; j < columns; ++j) y[i] += weights[i * columns + j] * x[j];
#endif
    if (relu) for (std::size_t i = 0; i < rows; ++i) y[i] = std::max(y[i], 0.F);
}
}
Baseline::Baseline(const std::filesystem::path& path) {
    if constexpr (std::endian::native != std::endian::little)
        throw std::runtime_error("Baseline reader requires little endian");
    std::ifstream input(path, std::ios::binary);
    char magic[8]; std::uint32_t sizes[2];
    if (!input.read(magic, 8) || std::string(magic, 8) != "LFBAS001" ||
        !input.read(reinterpret_cast<char*>(sizes), 8) || sizes[0] > 1 || !sizes[1] || sizes[1] > 4096)
        throw std::runtime_error("Invalid baseline header");
    cnn_ = sizes[0]; classes_ = sizes[1];
    const auto elements = cnn_ ? 1312 + 2 * 1248 + classes_ * 33 : classes_ * 81;
    if (std::filesystem::file_size(path) != 16 + elements * 4)
        throw std::runtime_error("Baseline size mismatch");
    weights_.resize(elements); logits_.resize(classes_);
    if (!input.read(reinterpret_cast<char*>(weights_.data()), elements * 4) ||
        !std::all_of(weights_.begin(), weights_.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("Invalid baseline weights");
    reset();
}
void Baseline::reset() noexcept {
    frames_ = 0; sums_.fill(0); summary_.fill(0); a_.fill(0); b_.fill(0); ring_.fill(0);
    std::fill(logits_.begin(), logits_.end(), 0);
}
void Baseline::step(std::span<const float> frame) {
    if (frame.size() != 40) throw std::invalid_argument("Wrong baseline input width");
    if (!cnn_) {
        for (std::size_t j = 0; j < 40; ++j) {
            sums_[j] += frame[j]; sums_[40 + j] += double(frame[j]) * frame[j];
        }
    } else {
        const float* w = weights_.data();
        linear(w, w + 1280, frame.data(), a_.data(), 32, 40, true); w += 1312;
        for (std::size_t block = 0; block < 2; ++block) {
            float* ring = ring_.data() + block * 160;
            std::copy(a_.begin(), a_.end(), ring + (frames_ % 5) * 32);
            for (std::size_t j = 0; j < 32; ++j) {
                float value = w[160 + j];
                for (std::size_t k = 0; k < 5; ++k)
                    value += w[j * 5 + k] * ring[((frames_ + 1 + k) % 5) * 32 + j];
                b_[j] = std::max(value, 0.F);
            }
            w += 192;
            linear(w, w + 1024, b_.data(), a_.data(), 32, 32, true); w += 1056;
        }
        for (std::size_t j = 0; j < 32; ++j) sums_[j] += a_[j];
    }
    ++frames_;
}
std::span<const float> Baseline::logits() noexcept {
    if (!frames_) { std::fill(logits_.begin(), logits_.end(), 0); return logits_; }
    const std::size_t width = cnn_ ? 32 : 80;
    for (std::size_t j = 0; j < (cnn_ ? 32 : 40); ++j) summary_[j] = float(sums_[j] / frames_);
    if (!cnn_) for (std::size_t j = 0; j < 40; ++j) {
        const double mean = sums_[j] / frames_;
        summary_[40 + j] = float(std::sqrt(std::max(0., sums_[40 + j] / frames_ - mean * mean)));
    }
    const float* w = weights_.data() + (cnn_ ? 3808 : 0);
    linear(w, w + classes_ * width, summary_.data(), logits_.data(), classes_, width);
    return logits_;
}
std::size_t Baseline::state_bytes() const noexcept {
    return sizeof(sums_) + sizeof(summary_) + sizeof(a_) + sizeof(b_) + sizeof(ring_) + logits_.size() * sizeof(float);
}
} // namespace learnedfilter
