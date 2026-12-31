#include <cstddef>
extern "C" double metal_consume(const float *values, std::size_t n) noexcept {
    double sum = 0;
    for (std::size_t j = 0; j < n; ++j)
        sum += values[j];
    return sum;
}
