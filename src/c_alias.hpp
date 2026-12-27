#pragma once

// GCC and Clang ELF aliases export both names at the same address. Declaring
// the public symbol with the target's function type also checks its header.
#define AXON_C_ALIAS(name, target) \
    extern "C" decltype(target) name __attribute__((alias(#target)))
