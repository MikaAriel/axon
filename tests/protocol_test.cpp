// Exercise the server directly so the client cannot pre-filter malformed requests.
#include <axon/bulk.hpp>
#include "bulk.grpc.pb.h"
#include "net/shm.hpp"

#include <grpcpp/grpcpp.h>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <source_location>
#include <stdexcept>
#include <thread>

namespace {
using namespace axon::bulk;
using namespace std::chrono_literals;
using Code = grpc::StatusCode;
using WallClock = std::chrono::system_clock;

void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("protocol check failed at line " + std::to_string(at.line()));
}

struct Directory {
    char name[64] = "/tmp/axon-protocol-XXXXXX";
    Directory() { check(mkdtemp(name) != nullptr); }
    ~Directory() {
        std::error_code ignored;
        std::filesystem::remove_all(name, ignored);
    }
};
}  // namespace

int main() {
    Directory dir;
    Config cfg{.transport = Transport::grpc_uds, .target = std::string(dir.name) + "/bulk.sock",
               .max_bytes = 512, .inline_bytes = 8};
    const std::vector<std::byte> data(128, std::byte{42});
    std::atomic<int> calls{0};
    std::promise<axon::clock::time_point> started;
    std::promise<void> release;
    auto resume = release.get_future();
    Server server(cfg, [&](axon::context ctx, Bytes received) {
        if (++calls == 2) {
            started.set_value(ctx.deadline);
            check(resume.wait_for(3s) == std::future_status::ready);
        }
        check(std::ranges::equal(received, data));
        return 1234;
    });
    auto stub = v1::Bulk::NewStub(grpc::CreateChannel("unix:" + cfg.target,
        grpc::experimental::LocalCredentials(UDS)));
    grpc::ClientContext hello;
    hello.set_deadline(WallClock::now() + 5s);
    v1::Capabilities caps;
    check(stub->Hello(&hello, {}, &caps).ok());
    check(caps.extra() == v1::SHM && caps.generation().size() == 32 && caps.reusable_staging());
    check(!v1::Capabilities{}.reusable_staging()); // Legacy Hello defaults to one transfer.

    auto reserve = [&](const std::string& generation, v1::Path path, std::size_t size,
                       Code expected, WallClock::time_point until = WallClock::now() + 5s) {
        v1::Reservation request;
        request.set_generation(generation);
        request.set_path(path);
        request.set_size(size);
        v1::Ticket ticket;
        grpc::ClientContext rpc;
        rpc.set_deadline(until);
        check(stub->Reserve(&rpc, request, &ticket).error_code() == expected);
        check(ticket.token().size() == (expected == Code::OK ? 32U : 0U));
        return ticket.token();
    };
    auto stage = [&](const std::string& token, Bytes bytes, bool expected) {
        try {
            detail::send_shm(cfg.target + ".shm", token, bytes, axon::clock::now() + 5s);
        } catch (const std::runtime_error&) {
            check(!expected);
            return;
        }
        check(expected);
    };
    v1::Envelope frame;
    auto deliver = [&](Code expected) {
        v1::Ack ack;
        grpc::ClientContext rpc;
        rpc.set_deadline(WallClock::now() + 5s);
        check(stub->Deliver(&rpc, frame, &ack).error_code() == expected);
        if (expected == Code::OK)
            check(ack.path() == v1::SHM && ack.size() == data.size() && ack.reply() == 1234);
    };

    const auto& generation = caps.generation();
    auto stale = generation;
    stale[0] ^= 1;
    reserve(stale, v1::SHM, data.size(), Code::FAILED_PRECONDITION);
    reserve(generation, v1::INLINE, data.size(), Code::FAILED_PRECONDITION);
    reserve(generation, v1::RDMA, data.size(), Code::FAILED_PRECONDITION);
    reserve(generation, v1::SHM, 0, Code::FAILED_PRECONDITION);
    reserve(generation, v1::SHM, cfg.max_bytes + 1, Code::FAILED_PRECONDITION);
    frame.set_generation(generation);
    deliver(Code::FAILED_PRECONDITION);
    frame.set_inline_data("");
    deliver(Code::INVALID_ARGUMENT);
    frame.set_inline_data(std::string(cfg.inline_bytes + 1, 'x'));
    deliver(Code::INVALID_ARGUMENT);

    auto id = reserve(generation, v1::SHM, data.size(), Code::OK);
    auto tampered = id;
    tampered[0] ^= 1;
    stage(tampered, data, false);
    stage(id, Bytes(data).subspan(1), false);
    stage(id, data, true);
    stage(id, data, false);
    frame.set_token(tampered);
    deliver(Code::FAILED_PRECONDITION);
    frame.set_token(id);
    frame.set_generation(stale);
    deliver(Code::FAILED_PRECONDITION);
    frame.set_generation(generation);
    check(calls == 0);
    deliver(Code::OK);
    deliver(Code::FAILED_PRECONDITION);
    stage(id, data, false);

    const auto until = WallClock::now() + 500ms;
    auto expired = reserve(generation, v1::SHM, data.size(), Code::OK, until);
    stage(expired, data, true);
    std::this_thread::sleep_until(until + 100ms);
    frame.set_token(expired);
    deliver(Code::FAILED_PRECONDITION);
    check(calls == 1);

    // An executing handler keeps one of the 32 receiver slots. A late Deliver
    // cannot extend the deadline granted to that ticket by Reserve.
    auto start = axon::clock::now();
    auto executing = reserve(generation, v1::SHM, data.size(), Code::OK, WallClock::now() + 2s);
    stage(executing, data, true);
    frame.set_token(executing);
    auto running = std::async(std::launch::async, [&] { deliver(Code::OK); });
    auto deadline = started.get_future().get();
    check(deadline < start + 3s);
    for (int i = 0; i < 31; ++i) reserve(generation, v1::SHM, 1, Code::OK);
    reserve(generation, v1::SHM, 1, Code::RESOURCE_EXHAUSTED);
    release.set_value();
    running.get();
    reserve(generation, v1::SHM, 1, Code::OK);
    frame.set_inline_data("x");
    deliver(Code::RESOURCE_EXHAUSTED);
    check(calls == 2);
    std::cout << "PASS generation, one-use tickets, deadlines and receiver pressure\n";
}
