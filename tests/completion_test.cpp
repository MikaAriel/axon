// Exercise allocator-backed futures also on small Linux targets without gRPC.
#include "../src/net/request_pool.hpp"

#include <chrono>
#include <stdexcept>
#include <thread>
#include <utility>

namespace {
using namespace axon;
using namespace axon::bulk;
using namespace std::chrono_literals;
using bulk::detail::acquire_completion;
constexpr auto bytes = bulk::detail::request_bytes;
void check(bool ok) {
    if (!ok) throw std::runtime_error("pooled completion invariant failed");
}
}

int main() {
    memory::Pool pool{{bytes, 1, 1}};
    for (unsigned i = 0; i < 64; ++i) {
        auto promise = acquire_completion(pool).value();
        auto future = promise.get_future();
        check(pool.stats().in_use_blocks == 1);
        auto full = acquire_completion(pool);
        check(!full && full.error() == status::busy);
        std::jthread worker([p = std::move(promise), i]() mutable {
            p.set_value(Receipt{net::route::view, 9, i});
        });
        check(future.wait_for(5s) == std::future_status::ready);
        check(future.get()->reply == i);
        worker.join();
        check(!pool.stats().in_use_blocks);
    }
    Pending broken;
    {
        auto promise = acquire_completion(pool).value();
        broken = promise.get_future();
    }
    try {
        (void)broken.get();
        check(false);
    } catch (const std::future_error& error) {
        check(error.code() == std::make_error_code(std::future_errc::broken_promise));
    }
    check(!pool.stats().in_use_blocks);
    Pending retained;
    {
        auto promise = acquire_completion(memory::Pool{{bytes, 1, 1}}).value();
        retained = promise.get_future();
        promise.set_value(std::unexpected(failure{status::expired, delivery::not_sent}));
    }
    check(retained.get().error().reason == status::expired);
}
