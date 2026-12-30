#include <axon/profile_directory.hpp>
#include <axon/runtime.hpp>
#include <array>
#include <fstream>
#include <source_location>
#include <string>
#include <thread>

namespace {
namespace fs = std::filesystem;

void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("profile directory check at line " + std::to_string(at.line()));
}
struct Temp {
    char path[64] = "/tmp/axon-cache-XXXXXX";
    Temp() { check(::mkdtemp(path)); }
    ~Temp() { std::error_code ec; fs::remove_all(path, ec); }
};

void rejects() {
    try { (void)axon::profile_directory(); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("unsafe automatic cache was accepted");
}

void xdg(const fs::path& path) { check(::setenv("XDG_CACHE_HOME", path.c_str(), 1) == 0); }
} // namespace

int main() {
    Temp temp;
    const fs::path home(temp.path);
    check(::setenv("HOME", temp.path, 1) == 0);
    xdg("relative");
    check(axon::RuntimeOptions{}.cache_directory.empty() && fs::is_empty(home));
    const auto expected = home / ".cache/axon";
    auto options = axon::RuntimeOptions::automatic();
    check(options.cache_directory == expected);
    check(fs::status(expected).permissions() == fs::perms::owner_all);
    check(::unsetenv("XDG_CACHE_HOME") == 0);
    check(axon::profile_directory() == expected);
    options.memory_budget = 256;
    options.frame_bytes = 65;
    options.columns = 3;
    options.max_threads = 1;
    check(axon::Runtime::start(options).plan().cache == axon::CacheStatus::written);
    check(axon::Runtime::start(options).plan().cache == axon::CacheStatus::hit);
    ++options.columns;
    check(axon::Runtime::start(options).plan().cache == axon::CacheStatus::written);

    check(::unsetenv("HOME") == 0);
    rejects();
    check(::setenv("HOME", "relative", 1) == 0);
    rejects();
    const auto base = home / "nested/cache";
    xdg(base);
    {
        std::array<std::jthread, 4> workers;
        for (auto& worker : workers)
            worker = std::jthread([&] { check(axon::profile_directory() == base / "axon"); });
    }
    const auto leaf = base / "axon";
    fs::permissions(leaf, fs::perms::group_read, fs::perm_options::add);
    rejects();
    check((fs::status(leaf).permissions() & fs::perms::group_read) != fs::perms::none);
    fs::remove(leaf);
    fs::create_directory_symlink(expected, leaf);
    rejects();
    fs::remove(leaf);
    std::ofstream(leaf) << "existing file";
    rejects();
    check(fs::is_regular_file(leaf));
    const auto link = home / "alias";
    fs::create_directory_symlink(base, link);
    xdg(link / "child");
    rejects();
    check(!fs::exists(base / "child"));
    xdg(home / "new/../cache");
    rejects();
    check(!fs::exists(home / "new"));
    fs::permissions(base, fs::perms::others_write, fs::perm_options::add);
    xdg(base / "child");
    rejects();
    check(!fs::exists(base / "child"));
}
