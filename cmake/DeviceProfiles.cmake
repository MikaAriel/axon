# Only reviewed hints are compiled. Benchmark records and private runtime
# caches are never discovered or loaded as configuration.
file(GLOB device_profiles CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/profiles/devices/*.json")
set(device_rules "")
if(device_profiles)
    # The optional developer catalogue has an offline evidence gate. The
    # default build and installed SDK do not need a JSON or Python runtime.
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    file(GLOB evidence CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/devices/*/*.json")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        ${evidence} "${CMAKE_CURRENT_SOURCE_DIR}/tools/device_profile.py")
endif()
foreach(input IN LISTS device_profiles)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
    execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tools/device_profile.py"
        review "${input}" "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/devices" COMMAND_ERROR_IS_FATAL ANY)
    file(READ "${input}" doc)
    foreach(id runtime_build math_build)
        string(JSON ${id} GET "${doc}" ${id})
        if(NOT "${${id}}" MATCHES "^[a-f0-9]+-[A-Za-z0-9_]*$")
            message(FATAL_ERROR "Invalid build identity in ${input}")
        endif()
    endforeach()
    string(JSON schema GET "${doc}" schema)
    string(JSON target GET "${doc}" target)
    string(JSON key GET "${doc}" hardware_key)
    string(LENGTH "${key}" key_length)
    get_filename_component(filename "${input}" NAME_WE)
    string(JSON count LENGTH "${doc}" rules)
    if(NOT schema STREQUAL "axon.device-rules.v1" OR NOT target MATCHES "^[a-z0-9-]+$"
       OR NOT filename STREQUAL target OR NOT key MATCHES "^[0-9a-f]+$" OR NOT key_length EQUAL 16
       OR count LESS 1 OR count GREATER 256)
        message(FATAL_ERROR "Invalid device profile: ${input}")
    endif()
    math(EXPR last "${count} - 1")
    foreach(i RANGE 0 ${last})
        string(JSON rule GET "${doc}" rules ${i})
        foreach(name profile precision side depth queue)
            string(JSON ${name} GET "${rule}" ${name})
        endforeach()
        if(NOT profile MATCHES "^(throughput|latency)$" OR NOT precision MATCHES "^(32|64)$"
           OR NOT side MATCHES "^(16|32|64)$" OR NOT depth MATCHES "^(1|4|8)$"
           OR NOT queue MATCHES "^(1|4|8|32)$" OR queue LESS depth)
            message(FATAL_ERROR "Invalid rule in ${input}")
        endif()
        string(APPEND device_rules "{\"${target}\",\"${key}\", Profile::${profile},${precision},${side},${depth},${queue},\"${runtime_build}\",\"${math_build}\"},\n")
    endforeach()
endforeach()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/device_rules.inc" CONTENT "${device_rules}" @ONLY)
target_sources(axon_runtime PRIVATE src/device.cpp)
target_include_directories(axon_runtime PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
