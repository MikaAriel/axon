#pragma once
#include <axon/array.hpp>
#include <axon/inference.hpp>
#include <stdexcept>
#include <string_view>

namespace axon::inference::detail {
inline constexpr unsigned attention = 19;
struct Model {
    std::vector<Shape> shapes;
    std::vector<std::vector<float>> weights;
    std::vector<OperatorNode> nodes;
    std::vector<std::size_t> last_use;
    std::string digest;
};

unsigned lt_flags(const Options&);
void validate_options(const Model&, const Options&);
Model parse(std::span<const std::byte>);
std::vector<std::byte> read_file(const std::filesystem::path&);
void fill_probe(std::span<float> input, unsigned sample);
void validate_cuda_reference(const Model&, std::string_view payload, std::span<const float>);

struct Backend {
    virtual ~Backend() = default;
    virtual void run(std::span<const float>, std::span<float>) = 0;
    virtual void background(std::span<const float>, std::span<float>) {
        throw std::logic_error("background lane not prepared");
    }
    virtual std::string diagnostics() const = 0;
    virtual std::size_t arena_bytes() const = 0;
};

using CpuPacked = std::vector<std::vector<float>>;
bool cpu_rows_supported(const Model&) noexcept;
std::unique_ptr<Backend> make_cpu_block(const Model&, const Options&, std::size_t rows,
                                        std::shared_ptr<CpuPacked>);
std::unique_ptr<Backend> make_cpu(const Model&, const Options&);
std::unique_ptr<Backend> make_cuda(const Model&, const Options&);
} // namespace axon::inference::detail
