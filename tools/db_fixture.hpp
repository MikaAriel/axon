#pragma once

#include <axon/array.h>
#include <openssl/sha.h>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace axon::db::fixture {
// The profiler never opens a user model or database file.
struct Directory {
    std::filesystem::path root;
    Directory() {
        auto name=(std::filesystem::temp_directory_path()/"axon-db-path-XXXXXX").string();
        if (!mkdtemp(name.data())) throw std::runtime_error("cannot create private fixture");
        root=name;
    }
    Directory(const Directory&) = delete;
    Directory& operator=(const Directory&) = delete;
    ~Directory() {
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
    }

    std::filesystem::path model(std::uint32_t rows) const {
        const auto path = root/"relu.axir";
        std::array<unsigned char,64+24+48> data{};
        std::memcpy(data.data(), "AXONIR1", 8);
        std::size_t off=8;
        auto put=[&](auto value) {
            if (off+sizeof value>data.size()) throw std::logic_error("fixture size");
            std::memcpy(data.data()+off, &value, sizeof value);
            off+=sizeof value;
        };
        put(1u); put(32u); put(0u); put(1u); put(std::uint64_t(0));
        off=64;
        for (int i=0;i<2;++i) { put(rows); put(4u); put(4u); }
        put(unsigned(AXON_OP_RELU)); put(1u); put(std::uint64_t(0));
        put(UINT64_MAX); put(UINT64_MAX); put(1e-5); put(1.);
        if (off!=data.size() || !SHA256(data.data()+64, off-64, data.data()+32))
            throw std::runtime_error("fixture digest");
        std::ofstream file(path, std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.write(reinterpret_cast<const char*>(data.data()),off);
        file.close();
        return path;
    }
};
} // namespace axon::db::fixture
