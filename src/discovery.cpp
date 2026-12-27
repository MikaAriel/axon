#include <axon/net/discovery.hpp>
#include <axon/net/config.hpp>
#include <stdexcept>

#ifdef AXON_WITH_MDNS
#include <avahi-common/domain.h>
#include <avahi-common/error.h>
#include <avahi-common/simple-watch.h>
#include <avahi-core/core.h>
#include <avahi-core/lookup.h>
#include <avahi-core/publish.h>
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>

#include <chrono>
#include <string_view>
#include <thread>

namespace axon::discovery {
namespace {
using namespace std::chrono;
constexpr auto domain = "local";
constexpr auto protocol = "protocol=axon.bulk.v1";

void check(int error) {
    if (error < 0) throw std::runtime_error(std::string("mDNS: ") + avahi_strerror(error));
}

// Never advertise an address from another NIC, or allow an unsolicited
// multicast record to turn this watcher into a client for an off-link host.
bool on_interface(const Service& service, std::uint32_t ip, bool exact) {
    ifaddrs* raw = nullptr;
    if (::getifaddrs(&raw) != 0) return false;
    std::unique_ptr<ifaddrs, decltype(&freeifaddrs)> entries(raw, freeifaddrs);
    for (auto* it = raw; it; it = it->ifa_next) {
        if (service.interface != it->ifa_name || !(it->ifa_flags & IFF_UP) ||
            !it->ifa_addr || it->ifa_addr->sa_family != AF_INET || !it->ifa_netmask) continue;
        auto own = reinterpret_cast<sockaddr_in*>(it->ifa_addr)->sin_addr.s_addr;
        auto mask = reinterpret_cast<sockaddr_in*>(it->ifa_netmask)->sin_addr.s_addr;
        if (exact ? own == ip : (own & mask) == (ip & mask)) return true;
    }
    return false;
}

// Use an embedded Avahi event loop, independent of a machine-wide daemon.
// Only the worker thread touches its poll objects after construction.
struct Loop {
    Service service;
    std::string type;
    int index;
    std::unique_ptr<AvahiSimplePoll, decltype(&avahi_simple_poll_free)> poll{
        avahi_simple_poll_new(), avahi_simple_poll_free};
    std::unique_ptr<AvahiServer, decltype(&avahi_server_free)> server{nullptr, avahi_server_free};

    explicit Loop(Service spec) : service(std::move(spec)) {
        validate_service(service);
        // Avahi takes the service type and local domain separately.
        type = service.service.substr(0, service.service.size() - std::string_view(".local.").size());
        index = static_cast<int>(::if_nametoindex(service.interface.c_str()));
        if (!index) throw std::invalid_argument("unknown mDNS interface");
        if (!poll) throw std::runtime_error("cannot allocate mDNS poll");
        open_server();
    }
    void open_server() {
        AvahiServerConfig config;
        avahi_server_config_init(&config);
        config.use_ipv6 = config.publish_hinfo = config.publish_addresses = 0;
        config.publish_workstation = config.publish_domain = config.add_service_cookie = 0;
        config.enable_reflector = config.enable_wide_area = 0;
        config.allow_interfaces = avahi_string_list_new(service.interface.c_str(), nullptr);
        if (!config.allow_interfaces) {
            avahi_server_config_free(&config);
            throw std::bad_alloc();
        }
        int error{};
        server.reset(avahi_server_new(avahi_simple_poll_get(poll.get()), &config, nullptr, nullptr, &error));
        avahi_server_config_free(&config);
        if (!server) check(error);
        if (!server) throw std::runtime_error("mDNS initialization failed");
    }
    bool step() { return avahi_simple_poll_iterate(poll.get(), 50) == 0; }
};

// Validate binary TXT lengths, exact protocol and a unique component name.
// Ignore unrelated TXT metadata.
bool compatible(AvahiStringList* txt, const std::string& name) {
    bool component = false, version = false;
    for (; txt; txt = txt->next) {
        std::string_view field(reinterpret_cast<const char*>(txt->text), txt->size);
        if (field.starts_with("component=")) {
            if (component || field.substr(10) != name) return false;
            component = true;
        } else if (field.starts_with("protocol=")) {
            if (version || field != protocol) return false;
            version = true;
        }
    }
    return component && version;
}
}  // namespace

struct Announcer::State : Loop {
    AvahiSEntryGroup* group;
    std::jthread worker;
    State(Service spec, const std::string& target) : Loop(std::move(spec)) {
        bulk::Config cfg{.transport = bulk::Transport::grpc, .target = target};
        bulk::validate(cfg);
        auto colon = target.find(':');
        AvahiAddress ip{};
        if (!avahi_address_parse(target.substr(0, colon).c_str(), AVAHI_PROTO_INET, &ip) ||
            !on_interface(service, ip.data.ipv4.address, true))
            throw std::invalid_argument("mDNS target is not assigned to the configured interface");
        auto port = static_cast<std::uint16_t>(std::stoul(target.substr(colon + 1)));
        auto host = service.name + ".local";
        auto component = "component=" + service.name;
        group = avahi_s_entry_group_new(server.get(), nullptr, nullptr);
        if (!group) throw std::runtime_error("cannot allocate mDNS group");
        check(avahi_server_add_address(server.get(), group, index, AVAHI_PROTO_INET,
                                      AVAHI_PUBLISH_NO_REVERSE, host.c_str(), &ip));
        check(avahi_server_add_service(server.get(), group, index, AVAHI_PROTO_INET,
                                      AVAHI_PUBLISH_USE_MULTICAST, service.name.c_str(), type.c_str(),
                                      domain, host.c_str(), port, component.c_str(), protocol, nullptr));
        check(avahi_s_entry_group_commit(group));
        auto deadline = steady_clock::now() + seconds(4);
        while (avahi_s_entry_group_get_state(group) != AVAHI_ENTRY_GROUP_ESTABLISHED) {
            if (avahi_s_entry_group_get_state(group) != AVAHI_ENTRY_GROUP_REGISTERING ||
                steady_clock::now() >= deadline || !step())
                throw std::runtime_error("mDNS registration failed or name already taken");
        }
        worker = std::jthread([this](std::stop_token stop) {
            while (!stop.stop_requested() && step()) {}
            avahi_s_entry_group_free(group);
            // Flush the TTL-zero goodbye before releasing the multicast socket.
            auto until = steady_clock::now() + milliseconds(150);
            while (steady_clock::now() < until && step()) {}
        });
    }
};

struct Watcher::State : Loop {
    // The service resolver retains the first SRV until its TTL expires. Watch
    // the records separately so a replacement can arrive before the removal
    // of its predecessor, including during the mDNS cache-flush grace period.
    struct Record {
        const std::uint16_t kind;
        std::unique_ptr<AvahiSRecordBrowser, decltype(&avahi_s_record_browser_free)> query{
            nullptr, avahi_s_record_browser_free};
        std::unique_ptr<AvahiRecord, decltype(&avahi_record_unref)> value{nullptr, avahi_record_unref};

        void clear() {
            query.reset();
            value.reset();
        }
        void start(State& state, const char* name) {
            clear();
            auto* key = avahi_key_new(name, AVAHI_DNS_CLASS_IN, kind);
            if (!key) return;
            query.reset(avahi_s_record_browser_new(state.server.get(), state.index, AVAHI_PROTO_INET,
                key, AVAHI_LOOKUP_USE_MULTICAST, update, &state));
            avahi_key_unref(key);
        }
    };
    Changed changed;
    std::optional<std::string> current;
    std::string instance = service.name + "." + type + "." + domain;
    AvahiSServiceBrowser* browser = nullptr;
    Record srv{AVAHI_DNS_TYPE_SRV}, txt{AVAHI_DNS_TYPE_TXT}, address{AVAHI_DNS_TYPE_A};
    bool dirty = false;
    std::optional<steady_clock::time_point> requery_at;
    std::jthread worker;

    void browse_service() {
        browser = avahi_s_service_browser_new(server.get(), index, AVAHI_PROTO_INET,
            type.c_str(), domain, AVAHI_LOOKUP_USE_MULTICAST, browse, this);
        if (!browser) throw std::runtime_error("cannot start mDNS browser");
    }
    void clear_records() {
        srv.clear();
        txt.clear();
        address.clear();
        dirty = false;
        requery_at.reset();
    }
    // Avahi emits NEW for an insertion but silently refreshes an existing
    // entry. With both X and Y still cached, X -> Y -> X can therefore leave
    // a watcher stuck on Y. A new browser alone would replay the same cache.
    // Requery in a fresh server generation, outside the Avahi callback.
    void requery() {
        clear_records();
        avahi_s_service_browser_free(browser);
        browser = nullptr;
        server.reset();
        open_server();
        browse_service();
    }
    State(Service spec, Changed callback) : Loop(std::move(spec)), changed(std::move(callback)) {
        if (!changed) throw std::invalid_argument("mDNS callback required");
        browse_service();
        worker = std::jthread([this](std::stop_token stop) {
            while (!stop.stop_requested() && step()) {
                // Apply the SRV, TXT and A changes from a packet together.
                if (dirty) refresh();
                if (requery_at && steady_clock::now() >= *requery_at) {
                    try { requery(); } catch (...) { break; }
                }
            }
            if (!stop.stop_requested()) report({});
            if (browser) avahi_s_service_browser_free(browser);
        });
    }

    void report(std::optional<std::string> next) noexcept {
        if (next == current) return;
        current = std::move(next);
        try { changed(current); } catch (...) { /* Never unwind through Avahi. */ }
    }
    static void browse(AvahiSServiceBrowser*, AvahiIfIndex, AvahiProtocol, AvahiBrowserEvent event,
                       const char* name, const char*, const char*, AvahiLookupResultFlags,
                       void* data) noexcept {
        auto& s = *static_cast<State*>(data);
        if (event != AVAHI_BROWSER_FAILURE && (!name || name != s.service.name)) return;
        if (event == AVAHI_BROWSER_NEW) {
            if (!s.srv.query) s.srv.start(s, s.instance.c_str());
            if (!s.txt.query) s.txt.start(s, s.instance.c_str());
        } else if (event == AVAHI_BROWSER_REMOVE || event == AVAHI_BROWSER_FAILURE) {
            s.clear_records();
            s.report({});
        }
    }
    static void update(AvahiSRecordBrowser* query, AvahiIfIndex index, AvahiProtocol,
                       AvahiBrowserEvent event, AvahiRecord* rr, AvahiLookupResultFlags,
                       void* data) noexcept {
        auto& s = *static_cast<State*>(data);
        auto* record = query == s.srv.query.get() ? &s.srv :
                       query == s.txt.query.get() ? &s.txt :
                       query == s.address.query.get() ? &s.address : nullptr;
        if (!record || (rr && rr->key->type != record->kind)) return;
        auto& value = record->value;
        if (event == AVAHI_BROWSER_FAILURE) {
            value.reset();
        } else if (index == s.index && rr && event == AVAHI_BROWSER_NEW) {
            // Only changes to the service identity matter. A host may have
            // several A records, and optional TXT metadata can change freely.
            const bool moved = record == &s.srv && value &&
                (value->data.srv.port != rr->data.srv.port ||
                 !avahi_domain_equal(value->data.srv.name, rr->data.srv.name));
            const bool protocol_changed = record == &s.txt && value &&
                compatible(value->data.txt.string_list, s.service.name) !=
                compatible(rr->data.txt.string_list, s.service.name);
            if (moved || protocol_changed) {
                // Revoke immediately. Coalesce conflicts within the mDNS
                // cache-flush grace period without blocking the poll loop.
                s.report({});
                if (!s.requery_at) s.requery_at = steady_clock::now() + seconds(1);
            }
            if (record == &s.srv &&
                (!value || !avahi_domain_equal(value->data.srv.name, rr->data.srv.name))) {
                s.address.start(s, rr->data.srv.name);
            }
            value.reset(avahi_record_ref(rr));
        } else if (index == s.index && rr && event == AVAHI_BROWSER_REMOVE &&
                   value && avahi_record_equal_no_ttl(value.get(), rr)) {
            value.reset();
        } else return;
        if (!s.srv.value) s.address.clear();
        s.dirty = true;
    }
    void refresh() noexcept {
        dirty = false;
        try {
            char ip[INET_ADDRSTRLEN];
            if (requery_at || !srv.value || !srv.value->data.srv.port || !address.value || !txt.value ||
                !compatible(txt.value->data.txt.string_list, service.name))
                return report({});
            auto raw = address.value->data.a.address.address;
            if (!on_interface(service, raw, false) || !inet_ntop(AF_INET, &raw, ip, sizeof(ip)))
                return report({});
            report(std::string(ip) + ":" + std::to_string(srv.value->data.srv.port));
        } catch (...) { report({}); }
    }
};

Announcer::Announcer(Service spec, const std::string& target)
    : state_(std::make_unique<State>(std::move(spec), target)) {}
Watcher::Watcher(Service spec, Changed changed)
    : state_(std::make_unique<State>(std::move(spec), std::move(changed))) {}
#else
namespace axon::discovery {
struct Announcer::State {};
struct Watcher::State {};
Announcer::Announcer(Service, const std::string&) { throw std::runtime_error("mDNS not built"); }
Watcher::Watcher(Service, Changed) { throw std::runtime_error("mDNS not built"); }
#endif
Announcer::~Announcer() = default;
Watcher::~Watcher() = default;
}  // namespace axon::discovery
