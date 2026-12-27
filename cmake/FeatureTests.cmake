# Called after all optional components have registered their tests.
if(NOT BUILD_TESTING OR NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    return()
endif()

function(axon_feature_cases suite)
    add_executable(axon_${suite}_features tests/${suite}_features.cpp)
    target_link_libraries(axon_${suite}_features PRIVATE axon_runtime)
    target_compile_options(axon_${suite}_features PRIVATE -Wall -Wextra -Wpedantic)
    foreach(case IN LISTS ARGN)
        add_test(NAME ${case} COMMAND axon_${suite}_features ${case})
        set_tests_properties(${case} PROPERTIES TIMEOUT 20)
    endforeach()
endfunction()

axon_feature_cases(runtime pool_lock_rollback pool_remote_reuse slot_close_drain slot_budget_recovery)
axon_feature_cases(numeric array_lease array_matmul array_spectrum array_graph)
add_executable(axon_pool_scaling_bench tests/pool_scaling_bench.cpp)
target_link_libraries(axon_pool_scaling_bench PRIVATE axon::memory axon::hardware)
target_compile_options(axon_pool_scaling_bench PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME pool_scaling COMMAND axon_pool_scaling_bench --check)
add_test(NAME pool_scaling_invalid COMMAND axon_pool_scaling_bench --iterations 0)
set_tests_properties(pool_scaling PROPERTIES TIMEOUT 30)
set_tests_properties(pool_scaling_invalid PROPERTIES WILL_FAIL TRUE)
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
add_test(NAME periodic_gemm_f32 COMMAND axon_periodic_bench --gemm 16 --iterations 50)
add_test(NAME periodic_gemm_f64 COMMAND axon_periodic_bench --gemm 32 --precision 64 --iterations 50 --period-us 2000)
add_test(NAME periodic_gemm_invalid COMMAND axon_periodic_bench --gemm 63)
set_tests_properties(periodic_gemm_f32 periodic_gemm_f64 PROPERTIES TIMEOUT 20
    PASS_REGULAR_EXPRESSION "\"operation\":\"gemm\".*\"cpp_allocations\":0,.*\"provider\":\"axon\"")
set_tests_properties(periodic_gemm_invalid PROPERTIES WILL_FAIL TRUE TIMEOUT 10)
add_test(NAME periodic_slot COMMAND axon_periodic_bench --iterations 100 --slot)
set_tests_properties(periodic_slot PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 20)
add_test(NAME periodic_invalid_guard COMMAND axon_periodic_bench --guard-us 1000)
add_test(NAME periodic_expired_origin COMMAND axon_periodic_bench --origin-ns 1)
set_tests_properties(periodic_invalid_guard periodic_expired_origin PROPERTIES WILL_FAIL TRUE TIMEOUT 20)
set_tests_properties(periodic_inline PROPERTIES TIMEOUT 20)
find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME batch_regression COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/batch_regression_test.py)
    add_test(NAME profile_catalog COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/profile_catalog_test.py)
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
if(TARGET axon_bulk)
    add_test(NAME network_policy COMMAND axon_runtime_features network_policy)
    add_executable(axon_bulk_network_bench tests/bulk_network_bench.cpp)
    target_link_libraries(axon_bulk_network_bench PRIVATE axon_bulk)
    target_compile_options(axon_bulk_network_bench PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME bulk_network COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/run.sh
        $<TARGET_FILE:axon_bulk_network_bench> ${CMAKE_CURRENT_SOURCE_DIR}/bulk.example.yaml)
    add_test(NAME parallel_peer COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/run.sh
        $<TARGET_FILE:axon_bulk_network_bench> ${CMAKE_CURRENT_SOURCE_DIR}/bulk.example.yaml parallel)
    set_tests_properties(bulk_network parallel_peer PROPERTIES TIMEOUT 60)
endif()

function(axon_label label)
    foreach(case IN LISTS ARGN)
        if(TEST ${case})
            set_property(TEST ${case} APPEND PROPERTY LABELS ${label})
        endif()
    endforeach()
endfunction()

axon_label(memory memory memory_io pool pool_allocations budget local_pool pool_lock_rollback pool_remote_reuse
    pool_scaling pool_scaling_invalid)
axon_label(task channel completion thread_affinity slot_worker slot_close_drain slot_budget_recovery
    realtime periodic periodic_inline periodic_slot periodic_invalid_guard periodic_expired_origin first_result
    periodic_gemm_f32 periodic_gemm_f64 periodic_gemm_invalid
    periodic_recovery periodic_backup_only periodic_recovery_budget local_peer pipeline numeric_worker)
axon_label(runtime runtime runtime_config managed_runtime runtime_allocations resources batch batch_regression network_policy)
axon_label(profile profile profile_catalog rt_network rt_vm rt_scaling rt_scaling_profiles
    profile_numeric profile_required profile_invalid_shape profile_mixed
    profile_example hardware counters counters_cli counters_chase counters_gemm counters_gemv calibration numeric_calibration)
axon_label(math math matmul fft numeric numeric_runtime numeric_loader kernel)
axon_label(array array graph array_lease array_matmul array_spectrum array_graph)
axon_label(transport config protocol request_pool request_allocations integration bulk_network parallel_peer
    rdma rdma_hardware rdma_e2e mdns_live mdns_interop)
axon_label(ipc shm shm_slots slot_hub)
axon_label(storage db)
axon_label(sdk c_api sdk_consumer sdk_installed public_api runtime_c)
axon_label(cuda cuda_engine cuda_green array_graph_cuda cuda_pipeline)

# Only build the optional instruments. Never start a benchmark or network listener at build time.
add_custom_target(axon_benchmarks)
add_dependencies(axon_benchmarks axon_profile axon_rt_profile axon_counters)
if(TARGET axon_python)
    add_dependencies(axon_benchmarks axon_python)
    if(TARGET axon_runtime_c AND AXON_WITH_CUDA)
        add_dependencies(axon_benchmarks axon_runtime_c)
    endif()
endif()
foreach(name pool local_pool pool_scaling memory slot_worker batch array numeric numeric_provider realtime periodic periodic_recovery
        pool_peer bulk_network cuda_mixed cuda_pipeline)
    if(TARGET axon_${name}_bench)
        add_dependencies(axon_benchmarks axon_${name}_bench)
    endif()
endforeach()
if(TARGET axon_request_timing)
    add_dependencies(axon_benchmarks axon_request_timing integration)
endif()

# Interpose on the static test target only. Keep driver errors reproducible
# without fault injection hooks in the installed library.
if(TARGET axon_cuda_pipeline_test AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    get_target_property(_runtime_kind axon_runtime TYPE)
    if(_runtime_kind STREQUAL "STATIC_LIBRARY")
        add_executable(axon_cuda_pipeline_faults tests/cuda_pipeline_faults.cpp)
        target_link_libraries(axon_cuda_pipeline_faults PRIVATE axon_runtime)
        target_include_directories(axon_cuda_pipeline_faults SYSTEM PRIVATE
            "$<TARGET_PROPERTY:axon_cuda_pipeline_test,INCLUDE_DIRECTORIES>")
        target_compile_options(axon_cuda_pipeline_faults PRIVATE -Wall -Wextra -Wpedantic)
        foreach(symbol cuEventRecord cuStreamSynchronize cuMemHostAlloc cuMemFreeHost)
            target_link_options(axon_cuda_pipeline_faults PRIVATE "LINKER:--wrap=${symbol}")
        endforeach()
        add_test(NAME cuda_pipeline_faults COMMAND axon_cuda_pipeline_faults)
        set_tests_properties(cuda_pipeline_faults PROPERTIES SKIP_RETURN_CODE 77
            LABELS cuda RESOURCE_LOCK axon_cuda TIMEOUT 30)
    endif()
endif()
