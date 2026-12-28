#pragma once

// CPU test declarations only. The mock never links to libgdrapi.
#include <cstddef>
#include <cstdint>

#define GPU_PAGE_SIZE 65536UL

using gdr_t = struct gdr*;
struct gdr_mh_t { unsigned long h; };
enum gdr_mapping_type_t {
    GDR_MAPPING_TYPE_NONE, GDR_MAPPING_TYPE_WC, GDR_MAPPING_TYPE_CACHING, GDR_MAPPING_TYPE_DEVICE
};
struct gdr_info_v2_t {
    std::uint64_t va, mapped_size;
    std::uint32_t page_size;
    unsigned mapped, wc_mapping;
    gdr_mapping_type_t mapping_type;
};

extern "C" {
gdr_t gdr_open();
int gdr_close(gdr_t);
int gdr_pin_buffer(gdr_t, unsigned long, std::size_t, std::uint64_t, std::uint32_t, gdr_mh_t*);
int gdr_unpin_buffer(gdr_t, gdr_mh_t);
int gdr_map(gdr_t, gdr_mh_t, void**, std::size_t);
int gdr_unmap(gdr_t, gdr_mh_t, void*, std::size_t);
int gdr_get_info_v2(gdr_t, gdr_mh_t, gdr_info_v2_t*);
int gdr_copy_to_mapping(gdr_mh_t, void*, const void*, std::size_t);
}
