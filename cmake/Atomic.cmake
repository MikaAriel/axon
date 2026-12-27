# Public task templates, LocalPeer and the runtime use 64-bit atomics.
# Some 32-bit targets lower them to calls into libatomic. Probe with the
# selected target compiler and ABI, without executing anything on the host.
set(AXON_LIBATOMIC AUTO CACHE STRING "64-bit atomic support (AUTO, ON, OFF)")
set_property(CACHE AXON_LIBATOMIC PROPERTY STRINGS AUTO ON OFF)
if(NOT AXON_LIBATOMIC MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "AXON_LIBATOMIC must be AUTO, ON or OFF")
endif()

function(axon_check_atomic)
    include(CMakePushCheckState)
    include(CheckCXXSourceCompiles)
    cmake_push_check_state(RESET)
    # A static archive cannot detect unresolved atomic symbols. Keep this
    # override local even if the cross toolchain normally probes archives.
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    if(CMAKE_BUILD_TYPE)
        set(CMAKE_TRY_COMPILE_CONFIGURATION "${CMAKE_BUILD_TYPE}")
    endif()
    set(probe [=[
        #include <atomic>
        #include <cstdint>
        std::atomic<std::uint64_t> value{};
        int main(int argc, char**) {
            auto old = value.load();
            value.store(static_cast<std::uint64_t>(argc));
            value.fetch_add(1);
            value.fetch_sub(1);
            return value.compare_exchange_strong(old, 0) || value.is_lock_free();
        }
    ]=])
    # Recheck on reconfigure. Changing the target ISA can change the result
    # even if the same compiler, sysroot and toolchain file are used.
    unset(AXON_ATOMIC_NATIVE CACHE)
    unset(AXON_ATOMIC_LIBRARY CACHE)
    check_cxx_source_compiles("${probe}" AXON_ATOMIC_NATIVE)
    if(NOT AXON_ATOMIC_NATIVE)
        set(CMAKE_REQUIRED_LIBRARIES atomic)
        check_cxx_source_compiles("${probe}" AXON_ATOMIC_LIBRARY)
        if(NOT AXON_ATOMIC_LIBRARY)
            message(FATAL_ERROR "Cannot link 64-bit atomic operations with or without libatomic. "
                "Check the target ABI, sysroot and CMake configure log. If the toolchain cannot "
                "link probe executables, set AXON_LIBATOMIC=ON or OFF and verify the installed SDK.")
        endif()
        target_link_libraries(axon_task INTERFACE atomic)
    endif()
    cmake_pop_check_state()
endfunction()

if(AXON_LIBATOMIC STREQUAL "AUTO")
    axon_check_atomic()
elseif(AXON_LIBATOMIC STREQUAL "ON")
    target_link_libraries(axon_task INTERFACE atomic)
endif()
