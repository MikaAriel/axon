# Called after all optional components have registered their tests.
if(NOT BUILD_TESTING OR NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    return()
endif()

add_executable(axon_first_result_test tests/first_result_test.cpp)
target_link_libraries(axon_first_result_test PRIVATE axon_task)
add_test(NAME first_result COMMAND axon_first_result_test)
set_tests_properties(first_result PROPERTIES TIMEOUT 30)
add_executable(axon_periodic_recovery_bench tests/periodic_recovery_bench.cpp)
target_link_libraries(axon_periodic_recovery_bench PRIVATE axon_runtime)
target_compile_options(axon_periodic_recovery_bench PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME periodic_recovery COMMAND axon_periodic_recovery_bench --iterations 300
    --backup-us 250 --omit-primary-every 7 --window 64 --trace)
add_test(NAME periodic_backup_only COMMAND axon_periodic_recovery_bench --iterations 200
    --backup-us 50 --omit-primary-every 1 --window 64)
set_tests_properties(periodic_recovery periodic_backup_only PROPERTIES TIMEOUT 20 SKIP_RETURN_CODE 77)
add_test(NAME periodic_recovery_budget COMMAND axon_periodic_recovery_bench --iterations 2000 --budget-mib 1)
set_tests_properties(periodic_recovery_budget PROPERTIES WILL_FAIL TRUE TIMEOUT 10)
add_executable(axon_periodic_bench tests/periodic_bench.cpp)
target_link_libraries(axon_periodic_bench PRIVATE axon_runtime)
target_compile_options(axon_periodic_bench PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME periodic_inline COMMAND axon_periodic_bench --iterations 100 --guard-us 50)
add_test(NAME periodic_slot COMMAND axon_periodic_bench --iterations 100 --slot)
set_tests_properties(periodic_slot PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 20)
add_test(NAME periodic_invalid_guard COMMAND axon_periodic_bench --guard-us 1000)
add_test(NAME periodic_expired_origin COMMAND axon_periodic_bench --origin-ns 1)
set_tests_properties(periodic_invalid_guard periodic_expired_origin PROPERTIES WILL_FAIL TRUE TIMEOUT 20)
set_tests_properties(periodic_inline PROPERTIES TIMEOUT 20)
find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME rt_network COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/rt_network_test.py)
    add_test(NAME rt_vm COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/rt_vm_test.py)
    add_test(NAME rt_scaling COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/rt_scaling_test.py)
    set_tests_properties(rt_network rt_vm rt_scaling PROPERTIES TIMEOUT 10)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/rt-scaling/INDEX.md")
        add_test(NAME rt_scaling_profiles COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tools/rt_scaling.py index
            ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/rt-scaling --check)
    endif()
endif()

function(axon_label label)
    foreach(case IN LISTS ARGN)
        if(TEST ${case})
            set_property(TEST ${case} APPEND PROPERTY LABELS ${label})
        endif()
    endforeach()
endfunction()

axon_label(task channel completion thread_affinity slot_worker
    realtime periodic periodic_inline periodic_slot periodic_invalid_guard periodic_expired_origin first_result
    periodic_recovery periodic_backup_only periodic_recovery_budget local_peer pipeline numeric_worker)
axon_label(profile profile rt_network rt_vm rt_scaling rt_scaling_profiles
    profile_numeric profile_required profile_invalid_shape profile_mixed
    profile_example hardware counters counters_cli calibration numeric_calibration)
