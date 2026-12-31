option(AXON_WITH_PYTHON "Build the native CPython and NumPy extension" OFF)
if(NOT AXON_WITH_PYTHON)
    return()
endif()

find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter Development.Module NumPy)
Python3_add_library(axon_python MODULE WITH_SOABI src/python.cpp src/python_pool.cpp src/python_fft.cpp src/workload_trace.cpp)
set(axon_python_helpers python/_axon_runtime.py python/axon_frames.py python/_axon_streaming.py python/_axon_transfer.py python/_axon_policy.py python/_axon_planner.py python/_axon_panels.py python/_axon_resident.py python/_axon_gpu.py python/_axon_environment.py python/axon_execution.py python/axon_adaptive.py python/axon_duplex.py python/axon_export.py python/axon_packed.py python/axon_tensor.py)
# Regenerate staged modules when a Python helper changes between builds.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${axon_python_helpers})
foreach(helper IN LISTS axon_python_helpers)
    get_filename_component(filename "${helper}" NAME)
    file(GENERATE OUTPUT "$<TARGET_FILE_DIR:axon_python>/${filename}"
        INPUT "${CMAKE_CURRENT_SOURCE_DIR}/${helper}")
endforeach()
target_link_libraries(axon_python PRIVATE axon_runtime Python3::NumPy)
if(TARGET axon_inference)
    target_sources(axon_python PRIVATE src/python_inference.cpp)
    target_link_libraries(axon_python PRIVATE axon_inference)
    if(BUILD_TESTING)
        add_test(NAME python_inference COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/python_inference_test.py")
        set_tests_properties(python_inference PROPERTIES LABELS "inference;python" ENVIRONMENT
            "PYTHONPATH=$<TARGET_FILE_DIR:axon_python>;CUDA_VISIBLE_DEVICES=;OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endif()
endif()
if(TARGET axon_openblas OR TARGET axon_onemkl)
    target_compile_definitions(axon_python PRIVATE AXON_PY_CPU_BLAS=1)
endif()
if(AXON_WITH_CUDA)
    target_compile_definitions(axon_python PRIVATE AXON_PY_CUDA_BATCH=1)
endif()
target_compile_definitions(axon_python PRIVATE
    NPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION
    AXON_MATH_BUILD_ID="${math_id}-$<CONFIG>")
target_compile_options(axon_python PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(axon_python PROPERTIES OUTPUT_NAME axon
    BUILD_RPATH_USE_ORIGIN ON INSTALL_RPATH "$ORIGIN" CXX_VISIBILITY_PRESET hidden)

if(SKBUILD AND CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    # Install only the extension, its matching math library and helpers.
    # The board SDK keeps its own libdir layout and components.
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR AXON_WITH_CUDA OR AXON_WITH_BULK
       OR TARGET axon_openblas OR TARGET axon_onemkl OR TARGET axon_tbb)
        message(FATAL_ERROR "The Python wheel targets Linux with built-in CPU kernels only")
    endif()
    install(TARGETS axon_python axon_math LIBRARY DESTINATION . COMPONENT python)
    install(FILES ${axon_python_helpers} DESTINATION . COMPONENT python)
endif()

if(BUILD_TESTING AND CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR AND NOT CMAKE_CROSSCOMPILING)
    if(TARGET axon_adaptive_total_replay)
        add_test(NAME adaptive_total_parity COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=$<TARGET_FILE_DIR:axon_python>"
            "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/adaptive_total_test.py"
            --binary "$<TARGET_FILE:axon_adaptive_total_replay>"
            --replay "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/adaptive-20261228")
    endif()
    add_test(NAME python_pcie_evidence COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_verify_pcie.py")
    foreach(suite python python_constant_native python_auto python_resident python_gpu_policy python_gpu_reuse python_gpu_async trace_gpu_plan python_pool python_fft python_fft_competition python_execution python_descriptor python_boundary python_tile python_frames python_streaming python_transfer_profile python_sensor python_benchmark python_workloads python_profile python_device python_total python_plans execution_profile adaptive_policy adaptive_total adaptive_runtime adaptive_duplex)
        add_test(NAME ${suite} COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=$<TARGET_FILE_DIR:axon_python>"
            "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/${suite}_test.py")
        set_tests_properties(${suite} PROPERTIES TIMEOUT 60 LABELS python)
    endforeach()
    if(AXON_WITH_CUDA)
        add_test(NAME python_cuda_batch COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=$<TARGET_FILE_DIR:axon_python>"
            "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/python_cuda_batch_test.py")
        set_tests_properties(python_cuda_batch PROPERTIES TIMEOUT 90 RESOURCE_LOCK axon_cuda LABELS "python;cuda")
    endif()
    set_tests_properties(python_execution python_streaming python_resident PROPERTIES RESOURCE_LOCK axon_cuda)
    set_tests_properties(python_gpu_policy PROPERTIES RESOURCE_LOCK axon_cuda
        ENVIRONMENT "AXON_TEST_CUDA_OPS=$<BOOL:${AXON_WITH_CUDA_OPS}>")
endif()
