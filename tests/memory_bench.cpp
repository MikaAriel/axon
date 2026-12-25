// Run each size in a fresh process. ru_maxrss is the writer's high-water
// mark, not total RAM used by the writer, the memfd and its readers.
#include <axon/memory.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

int main(int argc, char** argv) {
    const std::string_view size = argc == 2 ? argv[1] : "";
    std::size_t kib = 0;
    const auto end = size.data() + size.size();
    const auto parsed = std::from_chars(size.data(), end, kib);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !kib ||
        kib > std::numeric_limits<std::ptrdiff_t>::max() / 1024) {
        std::fprintf(stderr, "usage: %s frame_KiB\n", argv[0]);
        return 2;
    }
    std::vector<unsigned char> data(kib * 1024);
    for (std::size_t i = 0; i < data.size(); ++i)
        data[i] = static_cast<unsigned char>(i);

    using clock = std::chrono::steady_clock;
    std::puts("frame_kib,sample,seal_ns,minor_faults,writer_peak_kib");
    for (int i = -3; i < 30; ++i) {
        rusage before{}, after{};
        if (::getrusage(RUSAGE_SELF, &before)) return 1;
        const auto start = clock::now();
        const int fd = axon_memory_seal_v1(data.data(), 64, data.data() + 64, data.size() - 64);
        const auto elapsed = clock::now() - start;
        if (fd < 0) {
            std::fprintf(stderr, "seal failed (%d)\n", fd);
            return 1;
        }
        if (::getrusage(RUSAGE_SELF, &after)) return 1;
        // Verify without mapping the file or allocating a second frame.
        unsigned char chunk[4096];
        for (std::size_t off = 0; off < data.size();) {
            const auto n = std::min(sizeof(chunk), data.size() - off);
            const auto got = ::read(fd, chunk, n);
            if (got <= 0 || std::memcmp(chunk, data.data() + off, got)) {
                std::fprintf(stderr, "frame verification failed at byte %zu\n", off);
                return 1;
            }
            off += got;
        }
        if (::close(fd)) return 1;
        if (i >= 0) {
            const long long ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
            std::printf("%zu,%d,%lld,%ld,%ld\n", kib, i + 1, ns,
                        after.ru_minflt - before.ru_minflt, after.ru_maxrss);
        }
    }
}
