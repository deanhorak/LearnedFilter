#include "learnedfilter/audio.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace learnedfilter {
namespace {
std::uint32_t little(const unsigned char* p, int count) {
    std::uint32_t value = 0;
    for (int i = 0; i < count; ++i) value |= static_cast<std::uint32_t>(p[i]) << (8 * i);
    return value;
}
}

PCM read_wave(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open WAV");
    const auto size = std::filesystem::file_size(path);
    unsigned char header[12];
    if (!input.read(reinterpret_cast<char*>(header), 12) ||
        std::string(reinterpret_cast<char*>(header), 4) != "RIFF" ||
        std::string(reinterpret_cast<char*>(header + 8), 4) != "WAVE")
        throw std::runtime_error("Expected RIFF WAVE");
    const auto end = static_cast<std::uint64_t>(little(header + 4, 4)) + 8;
    if (end > size || end < 12) throw std::runtime_error("Truncated WAV container");
    bool format_ok = false, data_seen = false;
    PCM result{};
    while (static_cast<std::uint64_t>(input.tellg()) + 8 <= end) {
        unsigned char chunk[8];
        if (!input.read(reinterpret_cast<char*>(chunk), 8)) throw std::runtime_error("Bad WAV chunk");
        const std::string tag(reinterpret_cast<char*>(chunk), 4);
        const auto length = little(chunk + 4, 4);
        const auto start = static_cast<std::uint64_t>(input.tellg());
        if (start + length + (length & 1U) > end) throw std::runtime_error("Truncated WAV chunk");
        if (tag == "fmt ") {
            unsigned char fmt[16];
            if (length < 16 || !input.read(reinterpret_cast<char*>(fmt), 16))
                throw std::runtime_error("Bad WAV format");
            format_ok = little(fmt, 2) == 1 && little(fmt + 2, 2) == 1 &&
                little(fmt + 4, 4) == 16000 && little(fmt + 8, 4) == 32000 &&
                little(fmt + 12, 2) == 2 && little(fmt + 14, 2) == 16;
            if (!format_ok) throw std::runtime_error("Expected 16 kHz mono signed 16-bit PCM");
        } else if (tag == "data") {
            if (data_seen || length % 2) throw std::runtime_error("Invalid WAV data chunks");
            data_seen = true;
            const auto samples = std::min<std::size_t>(length / 2, result.size());
            std::array<unsigned char, 32000> bytes{};
            if (!input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(samples * 2)))
                throw std::runtime_error("Truncated WAV data");
            for (std::size_t i = 0; i < samples; ++i) {
                int value = static_cast<int>(little(bytes.data() + 2 * i, 2));
                if (value >= 32768) value -= 65536;
                result[i] = static_cast<float>(value) / 32768.F;
            }
        }
        input.seekg(static_cast<std::streamoff>(start + length + (length & 1U)));
    }
    if (!format_ok || !data_seen) throw std::runtime_error("Missing WAV format or data");
    return result;
}

Frontend::Frontend(const FrontendParameters& parameters) : p_(parameters) {
    for (std::size_t k = 0; k < twiddles_.size(); ++k) {
        const double angle = -2 * std::numbers::pi * static_cast<double>(k) / 512;
        twiddles_[k] = {std::cos(angle), std::sin(angle)};
    }
    for (std::size_t i = 0; i < reverse_.size(); ++i) {
        std::size_t value = i, reversed = 0;
        for (int bit = 0; bit < 9; ++bit) { reversed = (reversed << 1) | (value & 1); value >>= 1; }
        reverse_[i] = reversed;
    }
}

void Frontend::frame(const PCM& pcm, std::size_t index, Frame& output) {
    if (index >= 98) throw std::out_of_range("Frame index must be below 98");
    for (std::size_t i = 0; i < 512; ++i) {
        // Match the published float32 windowed samples before the reference double FFT.
        const float sample = i < 400 ? pcm[index * 160 + i] * p_.window[i] : 0;
        fft_[reverse_[i]] = {sample, 0};
    }
    for (std::size_t length = 2; length <= 512; length *= 2) {
        for (std::size_t start = 0; start < 512; start += length) {
            for (std::size_t j = 0; j < length / 2; ++j) {
                const auto even = fft_[start + j];
                const auto odd = fft_[start + j + length / 2] * twiddles_[j * (512 / length)];
                fft_[start + j] = even + odd;
                fft_[start + j + length / 2] = even - odd;
            }
        }
    }
    for (std::size_t bin = 0; bin < power_.size(); ++bin) power_[bin] = std::norm(fft_[bin]);
    for (std::size_t channel = 0; channel < 40; ++channel) {
        double energy = 0;
        for (std::size_t bin = 0; bin < 257; ++bin)
            energy += power_[bin] * p_.mel[channel * 257 + bin];
        const float log_energy = static_cast<float>(std::log(std::max(energy, 1e-6)));
        output[channel] = (log_energy - p_.mean[channel]) / p_.scale[channel];
    }
}
} // namespace learnedfilter
