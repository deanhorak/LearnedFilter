#include "learnedfilter/filter.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace lf = learnedfilter;
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message); // Remains active in Release builds.
}
void close(double actual, double expected, double tolerance = 1e-5) {
    require(std::abs(actual - expected) <= tolerance, "Numeric discrepancy");
}

lf::Weights fixture() {
    lf::Weights w;
    w.inputs = 40; w.hidden = 128; w.classes = 35;
    w.matrix.resize(w.hidden * (w.inputs + w.hidden));
    w.bias.resize(w.hidden); w.readout.resize(w.classes * w.hidden); w.readout_bias.resize(w.classes);
    for (std::size_t i = 0; i < w.matrix.size(); ++i) w.matrix[i] = 0.02F * std::sin(float(i));
    for (std::size_t i = 0; i < w.bias.size(); ++i) w.bias[i] = 0.01F * std::cos(float(i));
    for (std::size_t i = 0; i < w.readout.size(); ++i) w.readout[i] = 0.03F * std::sin(float(i));
    return w;
}

void oracle_cases() {
    const auto w = fixture();
    std::vector<float> thresholds(w.inputs + w.hidden, 0);
    for (int pattern = 0; pattern < 4; ++pattern) {
        for (const auto mode : {lf::Mode::Dense, lf::Mode::Accepted, lf::Mode::Sparse, lf::Mode::Hybrid}) {
            lf::Filter model(w, mode, thresholds, 8);
            std::vector<double> oracle(w.hidden, 0), joined(w.inputs + w.hidden), next(w.hidden);
            std::vector<float> frame(w.inputs);
            for (std::size_t t = 0; t < 98; ++t) {
                for (std::size_t j = 0; j < w.inputs; ++j) {
                    frame[j] = pattern == 0 ? 0.F : pattern == 1 ? float(t) * 0.001F :
                        pattern == 2 ? (t % 2 ? 1.F : -1.F) : 0.2F * std::sin(float(t * 41 + j));
                    joined[j] = frame[j];
                }
                std::copy(oracle.begin(), oracle.end(), joined.begin() + static_cast<std::ptrdiff_t>(w.inputs));
                for (std::size_t i = 0; i < w.hidden; ++i) {
                    double affine = w.bias[i];
                    for (std::size_t j = 0; j < joined.size(); ++j) affine += w.matrix[j * w.hidden + i] * joined[j];
                    next[i] = (1. - w.leak) * oracle[i] + w.leak * std::tanh(affine);
                }
                oracle = next;
                model.step(frame);
                for (std::size_t i = 0; i < w.hidden; ++i) {
                    close(model.hidden()[i], oracle[i]);
                    if (mode != lf::Mode::Dense) {
                        double affine = w.bias[i];
                        for (std::size_t j = 0; j < joined.size(); ++j)
                            affine += double(w.matrix[j * w.hidden + i]) * model.accepted()[j];
                        close(model.accumulator()[i], affine);
                    }
                }
            }
            const auto logits = model.logits();
            for (std::size_t c = 0; c < w.classes; ++c) {
                double value = w.readout_bias[c];
                for (std::size_t i = 0; i < w.hidden; ++i) value += w.readout[c * w.hidden + i] * oracle[i];
                close(logits[c], value);
            }
            model.reset();
            for (float value : model.hidden()) require(value == 0, "Hidden reset failed");
            for (float value : model.accepted()) require(value == 0, "Accepted reset failed");
            for (std::size_t i = 0; i < w.hidden; ++i) close(model.accumulator()[i], w.bias[i], 0);
        }
    }
}

void threshold_cases() {
    lf::Weights w{2, 1, 1, 0.5F, {1, 2, 0}, {0}, {1}, {0}};
    std::vector<float> thresholds{0.25F, 0.25F, 100};
    lf::Filter sparse(w, lf::Mode::Sparse, thresholds);
    lf::Filter accepted(w, lf::Mode::Accepted, thresholds);
    lf::Filter hybrid(w, lf::Mode::Hybrid, thresholds, 0);
    for (float value : {0.0625F, 0.125F, 0.25F, 0.3125F, -0.5F}) {
        const std::vector<float> frame{value, 0.125F};
        sparse.step(frame); accepted.step(frame); hybrid.step(frame);
        close(sparse.hidden()[0], accepted.hidden()[0]);
        close(sparse.hidden()[0], hybrid.hidden()[0]);
        close(hybrid.accumulator()[0], hybrid.accepted()[0]); // second raw input must be ignored.
        if (value <= 0.25F && value > 0) require(sparse.changed_count() == 0, "Threshold accumulation failed");
    }
    w.bias[0] = 0.5F;
    lf::Filter quiet(w, lf::Mode::Sparse, std::vector<float>{100, 100, 100});
    quiet.step(std::vector<float>{0, 0});
    const float first = quiet.hidden()[0];
    quiet.step(std::vector<float>{0, 0});
    require(quiet.changed_count() == 0 && quiet.hidden()[0] > first, "Quiet evolution failed");
    lf::Filter quiet_reference(w, lf::Mode::Accepted, std::vector<float>{100, 100, 100});
    quiet.reset();
    for (std::size_t i = 0; i < 98; ++i) {
        quiet.step(std::vector<float>{0, 0});
        quiet_reference.step(std::vector<float>{0, 0});
        close(quiet.hidden()[0], quiet_reference.hidden()[0], 0);
    }
    // An external affine update must invalidate the cached nonlinearity too.
    quiet.update_affine(std::vector<float>{101, 0, 0});
    quiet.step(std::vector<float>{101, 0});
    require(quiet.hidden()[0] > 0.7F, "Stale cached activation after affine update");
    lf::Filter rebuild(w, lf::Mode::Sparse, thresholds, 0, 2);
    rebuild.step(std::vector<float>{1, 0});
    require(!rebuild.used_dense(), "Unexpected rebuild");
    rebuild.step(std::vector<float>{1, 0});
    require(rebuild.used_dense(), "Periodic rebuild failed");
}

void gated_pooling_cases() {
    lf::Weights w{2, 1, 1, 0.5F, {1, 2, 0}, {.5F}, {1}, {0}};
    w.gate_bias = {1.F}; w.zeta = .73F; w.nu = .018F; w.mean_pooling = true;
    lf::Filter sparse(w, lf::Mode::Sparse, std::vector<float>{100, 100, 100});
    lf::Filter accepted(w, lf::Mode::Accepted, std::vector<float>{100, 100, 100});
    double state = 0, sum = 0;
    const double gate = 1. / (1. + std::exp(-1.));
    for (int t = 1; t <= 98; ++t) {
        sparse.step(std::vector<float>{0, 0}); accepted.step(std::vector<float>{0, 0});
        state = gate * state + (w.zeta * (1. - gate) + w.nu) * std::tanh(.5);
        sum += state;
        close(sparse.hidden()[0], state);
        close(sparse.logits()[0], sum / t);
        close(sparse.hidden()[0], accepted.hidden()[0], 0);
        require(sparse.changed_count() == 0, "Quiet gated affine unexpectedly changed");
    }
    sparse.reset();
    close(sparse.logits()[0], 0, 0);
    sparse.step(std::vector<float>{0, 0});
    close(sparse.logits()[0], (w.zeta * (1. - gate) + w.nu) * std::tanh(.5));
}

int main() {
    try {
        oracle_cases(); threshold_cases(); gated_pooling_cases();
        std::cout << "Native oracle, invariant, threshold, fallback, quiet-state and reset checks passed; "
                  << lf::dense_backend() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
