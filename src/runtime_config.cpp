#include <axon/net/runtime_config.hpp>

#include "numeric_parse.hpp"
#include "net/constraints.hpp"
#include <bit>
#include <yaml-cpp/yaml.h>

#include <charconv>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>

namespace axon {
namespace {
std::string scalar(const YAML::Node& node) {
    if (!node.IsScalar() || node.Scalar().empty() || node.Scalar().find('\0') != std::string::npos)
        throw std::invalid_argument("expected nonempty runtime scalar");
    return node.Scalar();
}

template<class T = std::size_t>
T decimal(const std::string& text, bool allow_zero = false) {
    T value{};
    const auto end = text.data() + text.size();
    auto [next, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || next != end || (!value && !allow_zero))
        throw std::invalid_argument("invalid runtime decimal integer");
    return value;
}

bool boolean(const std::string& key, const std::string& value) {
    if (value != "true" && value != "false")
        throw std::invalid_argument("expected true or false for " + key);
    return value == "true";
}

void parse_parallel(const YAML::Node& fields, RuntimeOptions& options) {
    if (!fields.IsMap()) throw std::invalid_argument("expected parallel mapping");
    std::set<std::string> keys{"backend", "max_threads"};
    for (const auto& field : fields) {
        const auto key = scalar(field.first);
        if (!keys.erase(key))
            throw std::invalid_argument("unknown or duplicate parallel key " + key);
        const auto value = scalar(field.second);
        if (key == "max_threads") options.max_threads = value == "auto" ? 0 : decimal(value);
        else if (value == "auto") options.backend = Parallel::automatic;
        else if (value == "serial") options.backend = Parallel::serial;
        else if (value == "tbb") options.backend = Parallel::tbb;
        else throw std::invalid_argument("unknown parallel backend");
    }
}

MathShape parse_shape(const YAML::Node& fields) {
    if (!fields.IsMap()) throw std::invalid_argument("expected shape mapping");
    std::set<std::string> keys{"rows", "cols", "row_stride_bytes", "col_stride_bytes", "seeded", "batch"};
    MathShape shape{};
    shape.col_stride_bytes = sizeof(std::int64_t);
    shape.batch = 1;
    for (const auto& field : fields) {
        const auto key = scalar(field.first);
        if (!keys.erase(key))
            throw std::invalid_argument("unknown or duplicate shape key " + key);
        const auto value = scalar(field.second);
        if (key == "rows") shape.rows = decimal<std::uint64_t>(value);
        else if (key == "cols") shape.cols = decimal<std::uint64_t>(value);
        else if (key == "row_stride_bytes") shape.row_stride_bytes = decimal<std::uint64_t>(value);
        else if (key == "col_stride_bytes") shape.col_stride_bytes = decimal<std::uint64_t>(value);
        else if (key == "seeded") shape.seeded = boolean(key, value);
        else if (key == "batch") shape.batch = decimal<std::uint32_t>(value);
    }
    if (!shape.rows || !shape.cols)
        throw std::invalid_argument("shape requires rows and cols");
    if (!shape.row_stride_bytes) {
        if (shape.cols > std::numeric_limits<std::uint64_t>::max() / shape.col_stride_bytes)
            throw std::invalid_argument("shape row stride overflow");
        shape.row_stride_bytes = shape.cols * shape.col_stride_bytes;
    }
    return shape;
}

NumericOptions numeric_shape(const YAML::Node& fields) {
    if (!fields.IsMap()) throw std::invalid_argument("expected numeric shape mapping");
    std::set<std::string> keys{"op", "dtype", "m", "n", "k", "lda", "ldb", "inplace", "slots"};
    auto o = numeric_options(0, 0, 0);
    for (const auto& field : fields) {
        const auto key = scalar(field.first);
        if (!keys.erase(key)) throw std::invalid_argument("unknown or duplicate numeric shape key " + key);
        const auto value = scalar(field.second);
        if (key == "op") o.op = detail::numeric_operation(value);
        else if (key == "dtype") o.precision = detail::numeric_precision(value);
        else if (key == "n") o.n = decimal<std::uint64_t>(value);
        else if (key == "m") o.m = decimal<std::uint64_t>(value);
        else if (key == "k") o.k = decimal<std::uint64_t>(value);
        else if (key == "lda") o.lda = decimal<std::uint64_t>(value);
        else if (key == "ldb") o.ldb = decimal<std::uint64_t>(value);
        else if (key == "inplace") o.inplace = boolean(key, value);
        else if (key == "slots") o.slots = decimal<std::uint32_t>(value);
    }
    if (!o.op || !o.precision || !o.n || o.slots > 64)
        throw std::invalid_argument("expected numeric op, dtype, n and at most 64 slots");
    if (o.op == AXON_NUMERIC_MATMUL) {
        if (!o.lda) o.lda = o.k;
        if (!o.ldb) o.ldb = o.n;
        if (o.inplace || !o.m || !o.k || o.lda < o.k || o.ldb < o.n)
            throw std::invalid_argument("invalid matmul shape");
    } else if (o.m || o.k || o.lda || o.ldb || !std::has_single_bit(o.n) ||
               (o.inplace && o.op >= AXON_NUMERIC_RFFT)) {
        throw std::invalid_argument("invalid FFT shape");
    }
    return o;
}

void parse_numeric(const YAML::Node& fields, RuntimeOptions& options) {
    if (!fields.IsMap()) throw std::invalid_argument("expected numeric mapping");
    unsigned mm = 0, fft = 0;
    std::uint32_t threads = 1;
    std::set<std::string> keys{"matmul", "fft", "vendor_threads", "shapes"};
    for (const auto& field : fields) {
        const auto key = scalar(field.first);
        if (!keys.erase(key)) throw std::invalid_argument("unknown or duplicate numeric key " + key);
        if (key == "shapes") {
            if (!field.second.IsSequence() || field.second.size() > max_shapes)
                throw std::invalid_argument("expected bounded list of numeric shapes");
            for (const auto& item : field.second) options.numeric.push_back(numeric_shape(item));
        } else if (key == "matmul") mm = detail::numeric_provider(scalar(field.second));
        else if (key == "fft") fft = detail::numeric_provider(scalar(field.second));
        else threads = decimal<std::uint32_t>(scalar(field.second));
    }
    if (fft == AXON_NUMERIC_OPENBLAS) throw std::invalid_argument("OpenBLAS has no FFT");
    for (auto& shape : options.numeric)
        shape.provider = shape.op == AXON_NUMERIC_MATMUL ? mm : fft;
    detail::set_vendor_threads(options.numeric, threads);
}

RuntimeOptions parse(const YAML::Node& fields) {
    if (!fields.IsMap()) throw std::invalid_argument("expected runtime mapping");
    RuntimeOptions options;
    std::set<std::string> seen;
    for (const auto& field : fields) {
        const auto key = scalar(field.first);
        if (!seen.insert(key).second) throw std::invalid_argument("duplicate runtime key " + key);
        if (key == "numeric") {
            parse_numeric(field.second, options);
            continue;
        }
        if (key == "parallel") {
            parse_parallel(field.second, options);
            continue;
        }
        if (key == "shapes") {
            if (!field.second.IsSequence() || field.second.size() > max_shapes)
                throw std::invalid_argument("expected bounded list of runtime shapes");
            for (const auto& shape : field.second) options.shapes.push_back(parse_shape(shape));
            continue;
        }
        const auto value = scalar(field.second);
        if (key == "profile") {
            if (value == "balanced") options.profile = Profile::balanced;
            else if (value == "embedded") options.profile = Profile::embedded;
            else if (value == "latency") options.profile = Profile::latency;
            else if (value == "throughput") options.profile = Profile::throughput;
            else throw std::invalid_argument("unknown runtime profile");
        } else if (key == "optimization") {
            if (value == "automatic") options.optimization = Optimization::automatic;
            else if (value == "manual") options.optimization = Optimization::manual;
            else throw std::invalid_argument("unknown runtime optimization");
        } else if (key == "workload") {
            if (value == "frames") options.workload = Workload::frames;
            else if (value == "thread") options.workload = Workload::thread;
            else throw std::invalid_argument("unknown runtime workload");
        } else if (key == "thread_endpoint") {
            if (value == "automatic") options.thread_endpoint = ThreadEndpoint::automatic;
            else if (value == "local") options.thread_endpoint = ThreadEndpoint::local;
            else if (value == "peer") options.thread_endpoint = ThreadEndpoint::peer;
            else throw std::invalid_argument("unknown runtime thread endpoint");
        } else if (key == "queue_slots") {
            options.queue_slots = decimal(value);
            if (*options.queue_slots > bulk::detail::max_pending)
                throw std::invalid_argument("runtime queue_slots must fit in 32 slots");
        } else if (key == "pool_policy") {
            if (value == "auto") options.pool_policy = PoolPolicy::automatic;
            else if (value == "required") options.pool_policy = PoolPolicy::required;
            else throw std::invalid_argument("unknown pool policy");
        } else if (key == "tune_affinity") options.tune_affinity = boolean(key, value);
        else if (key == "tune_requests") options.tune_requests = boolean(key, value);
        else if (key == "local_frame_pool") options.local_frame_pool = boolean(key, value);
        else if (key == "managed_budget_bytes")
            options.managed_budget = std::make_shared<memory::MemoryBudget>(decimal(value, true));
        else if (key == "expected_calls") options.expected_calls = decimal<std::uint64_t>(value, true);
        else if (key == "prepare_budget_us") options.prepare_budget_us = decimal<std::uint64_t>(value, true);
        else if (key == "tune_kernels") options.tune_kernels = boolean(key, value);
        else if (key == "cache_only") options.cache_only = boolean(key, value);
        else if (key == "mixed_fft_points") options.mixed_fft_points = decimal(value, true);
        else if (key == "memory_budget") options.memory_budget = decimal(value, true);
        else if (key == "calibration_budget_bytes") options.calibration_budget_bytes = decimal(value, true);
        else if (key == "columns") options.columns = decimal(value);
        else if (key == "frame_bytes") options.frame_bytes = decimal(value);
        else if (key == "simultaneous") options.simultaneous = decimal(value);
        else throw std::invalid_argument("unknown runtime key " + key);
    }
    return options;
}
}  // namespace

RuntimeOptions load_runtime_options(const std::string& path) {
    if (path.find('\0') != std::string::npos)
        throw std::invalid_argument("invalid runtime config path");
    try {
        const auto docs = YAML::LoadAllFromFile(path);
        if (docs.size() != 1 || !docs.front().IsMap())
            throw std::invalid_argument("expected one runtime YAML mapping");
        const auto& root = docs.front();
        std::set<std::string> keys{"version", "runtime"};
        for (const auto& field : root)
            if (!keys.erase(scalar(field.first)))
                throw std::invalid_argument("unknown or duplicate top-level runtime key");
        if (!keys.empty() || scalar(root["version"]) != "1")
            throw std::invalid_argument("expected runtime document version 1");
        return parse(root["runtime"]);
    } catch (const YAML::Exception& e) {
        throw std::invalid_argument(e.what());
    }
}

}  // namespace axon
