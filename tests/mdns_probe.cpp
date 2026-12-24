// Small CLI for the Python Zeroconf interoperability test. Never leave lo.
#include <axon/discovery.hpp>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    axon::discovery::Service service{argv[2], "lo"};
    if (std::string_view(argv[1]) == "announce" && argc == 4) {
        axon::discovery::Announcer announce(service, argv[3]);
        std::cout << "READY" << std::endl;
        std::cin.get();
    } else if (std::string_view(argv[1]) == "browse" && argc == 3) {
        axon::discovery::Watcher watch(service, [](const auto& address) {
            std::cout << (address ? "UP " + *address : "DOWN") << std::endl;
        });
        std::cin.get();
    } else return 2;
}
