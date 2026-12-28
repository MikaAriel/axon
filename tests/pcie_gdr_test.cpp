#include "../src/pcie_gdr.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <source_location>
#include <string>
#include <string_view>
#include <type_traits>

namespace {
using namespace axon::detail::pcie;

constexpr std::size_t page = 64 * 1024;
constexpr std::uintptr_t gpu = 7 * page;

void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) {
        std::fprintf(stderr, "PCIe GDR test failed at line %u\n", unsigned(at.line()));
        std::abort();
    }
}

static_assert(!std::is_copy_constructible_v<Gdr> && !std::is_copy_assignable_v<Gdr>);
static_assert(!std::is_move_constructible_v<Gdr> && !std::is_move_assignable_v<Gdr>);
} // namespace

#ifdef AXON_WITH_GDRCOPY
// All addresses returned to Gdr by this fixture point at CPU memory unless
// testing invalid ranges. No CUDA, GPU or driver is involved.
struct gdr {};
namespace {
constexpr auto last = std::numeric_limits<std::uintptr_t>::max();
alignas(64) std::array<unsigned char, page> dst, src;
gdr context;
struct Mock {
    std::string calls;
    char fault{};
    void* address = dst.data();
    gdr_info_v2_t info{};

    Mock() {
        info.va = gpu;
        info.mapped_size = page;
        info.page_size = page;
        info.mapped = 1;
        info.wc_mapping = 1;
        info.mapping_type = GDR_MAPPING_TYPE_WC;
    }
    int call(char op) {
        calls += op;
        return fault == op;
    }
} mock;
} // namespace

extern "C" {
gdr_t gdr_open() { return mock.call('o') ? nullptr : &context; }

int gdr_pin_buffer(gdr_t g, unsigned long va, std::size_t bytes, std::uint64_t token,
                   std::uint32_t space, gdr_mh_t* handle) {
    check(g == &context && va == gpu && bytes == page && !token && !space);
    handle->h = 42;
    return mock.call('p');
}

int gdr_map(gdr_t g, gdr_mh_t h, void** ptr, std::size_t size) {
    check(g == &context && h.h == 42 && size == page);
    *ptr = mock.address; // Even when map fails, this output can be non-null.
    return mock.call('m');
}

int gdr_get_info_v2(gdr_t g, gdr_mh_t h, gdr_info_v2_t* info) {
    check(g == &context && h.h == 42);
    *info = mock.info;
    return mock.call('i');
}

int gdr_copy_to_mapping(gdr_mh_t h, void* to, const void* from, std::size_t bytes) {
    check(h.h == 42 && to == dst.data() && from == src.data() && bytes && bytes <= page);
    const int status = mock.call('w');
    std::memcpy(to, from, status ? 1 : bytes); // Inject a partially completed write.
    return status;
}

int gdr_unmap(gdr_t g, gdr_mh_t h, void* ptr, std::size_t size) {
    check(g == &context && h.h == 42 && ptr == mock.address && size == page);
    return mock.call('u');
}

int gdr_unpin_buffer(gdr_t g, gdr_mh_t h) {
    check(g == &context && h.h == 42);
    return mock.call('r');
}

int gdr_close(gdr_t g) {
    check(g == &context);
    return mock.call('c');
}
} // extern "C"

namespace {
void setup_failures() {
    Gdr g;
    check(!g.prepare(0, page, page));
    check(!g.prepare(gpu + 1, page, page));
    check(!g.prepare(gpu, 0, page));
    check(!g.prepare(gpu, page - 1, page));
    check(!g.prepare(last - page + 1, page, page));
    check(!g.prepare(gpu, page, page - 1));
    check(mock.calls.empty());
    auto rejected = [&](std::string_view trace) {
        check(!g.prepare(gpu, page, page));
        check(!g.available() && *g.reason());
        check(g.write(Store::library, src.data(), page) == 0);
        check(g.write(Store::avx2, src.data(), page) == 0);
        check(g.close() && mock.calls == trace && dst[0] == 0);
        mock = {};
    };
    mock.fault = 'o'; rejected("o");
    mock.fault = 'p'; rejected("opc");
    mock.fault = 'm'; rejected("opmrc");
    mock.fault = 'i'; rejected("opmiurc");
    mock.address = nullptr; rejected("opmurc");
    mock.address = dst.data() + 1; rejected("opmurc");
    mock.address = reinterpret_cast<void*>(last - 63); rejected("opmurc");
    mock.info.va -= page; rejected("opmiurc");
    mock.info.va += page; rejected("opmiurc");
    mock.info.mapped_size--; rejected("opmiurc");
    mock.info.mapped_size += page; rejected("opmiurc");
    mock.info.page_size = 0; rejected("opmiurc");
    mock.info.page_size = 6000; rejected("opmiurc");
    mock.info.mapped = 0; rejected("opmiurc");
    mock.info.wc_mapping = 0; rejected("opmiurc");
    mock.info.mapping_type = GDR_MAPPING_TYPE_CACHING; rejected("opmiurc");
    mock.info.mapping_type = GDR_MAPPING_TYPE_DEVICE; rejected("opmiurc");
}

void cached_writes() {
    mock.info.page_size = 4096;
    {
        Gdr g;
        check(g.prepare(gpu, page, page));
        check(g.prepare(gpu, page, page) && g.available());
        Gdr other;
        check(!other.prepare(gpu + page, page, page) && !other.available());
        check(g.available());
        check(g.write(Store::library, nullptr, page) == 0);
        check(g.write(Store::library, src.data(), 0) == 0);
        check(g.write(Store::library, src.data(), page + 1) == 0);
        check(g.write(Store::library, dst.data() + 64, 64) == 0);
        check(g.write(Store::library, reinterpret_cast<void*>(last - 63), 64) == 0);
        check(mock.calls == "opmi");
        check(g.write(Store::library, src.data(), 73) == 1);
        check(std::memcmp(dst.data(), src.data(), 73) == 0 && dst[73] == 0);
        check(g.write(Store::library, src.data(), page) == 1 && dst == src);
        for (auto store : {Store::avx2, Store::avx512, Store::movdir64b}) {
            dst.fill(0);
            check(g.write(store, src.data(), 65) == 0 && dst[0] == 0);
            check(g.write(store, src.data(), page) == int(supported(store)));
            check(supported(store) ? dst == src : dst[0] == 0);
        }
        check(mock.calls == "opmiww");
    }
    check(mock.calls == "opmiwwurc");
    mock = {};
    Gdr g;
    check(g.prepare(gpu, page, page));
    check(!g.prepare(gpu + page, page, page));
    check(!g.available() && g.close() && mock.calls == "opmiurc");
}

void transfer_and_close_failures() {
    mock = {};
    mock.fault = 'w';
    dst.fill(0);
    Gdr g;
    check(g.prepare(gpu, page, page));
    check(g.write(Store::library, src.data(), page) == -1 && !g.available());
    check(g.write(Store::avx2, src.data(), page) == -1);
    check(dst[0] == src[0] && dst[1] == 0);
    check(g.close() && g.close() && mock.calls == "opmiwurc");

    for (char fault : {'u', 'r', 'c'}) {
        mock = {};
        mock.fault = fault;
        {
            Gdr failing;
            check(failing.prepare(gpu, page, page));
            check(!failing.close() && !failing.available() && !failing.close());
            check(!failing.prepare(gpu, page, page));
        }
        check(mock.calls == "opmiurc");
    }
    mock = {};
    mock.info.mapped = 0;
    mock.fault = 'u';
    Gdr invalid;
    check(!invalid.prepare(gpu, page, page) && !invalid.close());
    check(mock.calls == "opmiurc");
}
} // namespace
#endif

int main() {
    Gdr g;
    check(!g.available() && *g.reason() && g.close());
    check(g.write(Store::library, &g, 1) == 0);
#ifdef AXON_WITH_GDRCOPY
    for (std::size_t i = 0; i < page; ++i) src[i] = static_cast<unsigned char>(i * 37 + 1);
    setup_failures();
    cached_writes();
    transfer_and_close_failures();
#else
    check(!g.prepare(gpu, page, page));
    check(!g.available() && g.write(Store::avx2, &g, 1) == 0 && g.close());
#endif
}
