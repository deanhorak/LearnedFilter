#include "learnedfilter/bundle.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace lf = learnedfilter;

int main(int argc, char** argv) {
    try {
        if (argc < 4) {
            std::cerr << "Usage: learnedfilter <infer|features> MODEL.lf CLIP.wav "
                         "[--mode dense|accepted|sparse|hybrid] [--lambda VALUE] [--crossover N] "
                         "[--rebuild N] [--labels LABELS.txt]\n";
            return 2;
        }
        const std::string command = argv[1];
        if (command != "infer" && command != "features") throw std::invalid_argument("Unknown command");
        auto bundle = lf::load_bundle(argv[2]);
        const auto pcm = lf::read_wave(argv[3]);
        lf::Mode mode = lf::Mode::Dense;
        float lambda = 0;
        std::size_t crossover = 0, rebuild = 0;
        std::vector<std::string> labels;
        bool crossover_supplied = false;
        for (int i = 4; i < argc; i += 2) {
            if (i + 1 >= argc) throw std::invalid_argument("Missing option value");
            const std::string key = argv[i], value = argv[i + 1];
            std::size_t consumed = 0;
            if (key == "--mode") {
                if (value == "dense") mode = lf::Mode::Dense;
                else if (value == "accepted") mode = lf::Mode::Accepted;
                else if (value == "sparse") mode = lf::Mode::Sparse;
                else if (value == "hybrid") mode = lf::Mode::Hybrid;
                else throw std::invalid_argument("Unknown mode");
            } else if (key == "--lambda") {
                lambda = std::stof(value, &consumed);
                if (consumed != value.size() || !std::isfinite(lambda) || lambda < 0)
                    throw std::invalid_argument("Invalid lambda");
            } else if (key == "--crossover" || key == "--rebuild") {
                if (value.empty() || value[0] == '-') throw std::invalid_argument("Invalid crossover");
                const auto number = std::stoul(value, &consumed);
                if (consumed != value.size()) throw std::invalid_argument("Invalid crossover");
                if (key == "--crossover") { crossover = number; crossover_supplied = true; }
                else rebuild = number;
            } else if (key == "--labels") {
                std::ifstream stream(value);
                if (!stream) throw std::invalid_argument("Cannot open label list");
                std::string label;
                while (std::getline(stream, label)) {
                    if (!label.empty() && label.back() == '\r') label.pop_back();
                    if (label.empty() || label.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_- ") != std::string::npos)
                        throw std::invalid_argument("Labels must contain letters, digits, spaces, underscores or hyphens");
                    labels.push_back(label);
                }
                if (labels.size() != bundle.weights.classes)
                    throw std::invalid_argument("Label count differs from model class count");
            } else throw std::invalid_argument("Unknown option");
        }
        if (mode == lf::Mode::Hybrid && !crossover_supplied)
            throw std::invalid_argument("Hybrid requires an explicit measured --crossover");
        for (float& value : bundle.threshold_scales) value *= lambda;
        lf::Filter filter(bundle.weights, mode, bundle.threshold_scales, crossover, rebuild);
        lf::Frontend frontend(bundle.frontend);
        lf::Frame features{};
        std::size_t accepted = 0, dense_frames = 0;
        std::cout << std::setprecision(9);
        if (command == "features") std::cout << '[';
        for (std::size_t frame = 0; frame < 98; ++frame) {
            frontend.frame(pcm, frame, features);
            if (command == "features") {
                if (frame) std::cout << ',';
                std::cout << '[';
                for (std::size_t j = 0; j < features.size(); ++j) {
                    if (j) std::cout << ',';
                    std::cout << features[j];
                }
                std::cout << ']';
            } else {
                filter.step(features);
                accepted += filter.changed_count();
                dense_frames += filter.used_dense();
            }
        }
        if (command == "features") {
            std::cout << "]\n";
            return 0;
        }
        const auto logits = filter.logits();
        const auto prediction = std::max_element(logits.begin(), logits.end()) - logits.begin();
        std::cout << "{\"label_index\":" << prediction;
        if (!labels.empty()) std::cout << ",\"label\":\"" << labels[static_cast<std::size_t>(prediction)] << '"';
        std::cout << ",\"frames\":98,\"dense_backend\":\""
                  << lf::dense_backend() << "\",\"dense_frames\":" << dense_frames
                  << ",\"state_bytes\":" << filter.state_bytes() << ",\"accepted_coordinates\":";
        if (mode == lf::Mode::Dense) std::cout << "null";
        else std::cout << accepted;
        std::cout << ",\"logits\":[";
        for (std::size_t c = 0; c < logits.size(); ++c) {
            if (!std::isfinite(logits[c])) throw std::runtime_error("Non-finite inference output");
            if (c) std::cout << ',';
            std::cout << logits[c];
        }
        std::cout << "]}\n";
    } catch (const std::exception& error) {
        std::cerr << "learnedfilter: " << error.what() << '\n';
        return 1;
    }
}
