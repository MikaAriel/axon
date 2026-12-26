#pragma once
#include <axon/runtime.hpp>
#include <utility>
struct axon_runtime_v1 {
    axon::Runtime runtime;
    explicit axon_runtime_v1(axon::RuntimeOptions options) : runtime(std::move(options)) {
        runtime.initialize();
    }
};
