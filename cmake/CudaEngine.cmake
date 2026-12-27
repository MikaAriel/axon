# This module uses host C++ and vendor libraries. No CUDA language compiler
# or toolkit discovery runs for CPU-only consumers.
option(AXON_WITH_CUDA "Build the CUDA Driver, cuBLAS and cuFFT engine" OFF)
option(AXON_WITH_CUDA_OPS "Embed CUDA row operators using build-time NVRTC" OFF)
if(AXON_WITH_CUDA_OPS AND NOT AXON_WITH_CUDA)
    message(FATAL_ERROR "AXON_WITH_CUDA_OPS requires AXON_WITH_CUDA")
endif()
if(NOT AXON_WITH_CUDA)
    return()
endif()
set(AXON_CUDA_ROOT "" CACHE PATH "CUDA toolkit prefix or NVIDIA wheel directory")
set(AXON_CUDA_HEADERS "" CACHE PATH "Optional separate NVIDIA CRT and CCCL header prefix")
set(AXON_CUDA_EVENT_POLLS "0" CACHE STRING "CUDA event queries before blocking (0-256)")
if(NOT AXON_CUDA_EVENT_POLLS MATCHES "^(0|[1-9][0-9]?[0-9]?)$" OR AXON_CUDA_EVENT_POLLS GREATER 256)
    message(FATAL_ERROR "AXON_CUDA_EVENT_POLLS must be a decimal integer from 0 to 256")
endif()
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "AXON CUDA requires 64-bit Linux")
endif()

function(axon_cuda_engine)
    if(AXON_CUDA_ROOT)
        set(paths PATHS "${AXON_CUDA_ROOT}" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
    else()
        set(paths HINTS ENV CUDA_HOME ENV CUDA_PATH /usr/local/cuda)
    endif()
    set(headers ${paths})
    if(AXON_CUDA_HEADERS)
        list(PREPEND headers HINTS "${AXON_CUDA_HEADERS}")
    endif()
    # Refresh the prefix selection when reconfiguring an existing build.
    foreach(component runtime blas fft crt cccl driver blas_lib fft_lib)
        unset(_axon_cuda_${component} CACHE)
    endforeach()
    find_path(_axon_cuda_runtime cuda.h ${paths} PATH_SUFFIXES include cuda_runtime/include REQUIRED)
    find_path(_axon_cuda_blas cublas_v2.h ${paths} PATH_SUFFIXES include cublas/include REQUIRED)
    find_path(_axon_cuda_fft cufft.h ${paths} PATH_SUFFIXES include cufft/include REQUIRED)
    find_path(_axon_cuda_crt crt/host_defines.h ${headers}
              PATH_SUFFIXES include cuda_nvcc/include REQUIRED)
    find_path(_axon_cuda_cccl nv/target ${headers}
              PATH_SUFFIXES include include/cccl cuda_cccl/include REQUIRED)
    find_library(_axon_cuda_blas_lib NAMES cublas libcublas.so.12 libcublas.so.13
                 ${paths} PATH_SUFFIXES lib64 lib cublas/lib REQUIRED)
    find_library(_axon_cuda_fft_lib NAMES cufft libcufft.so.11 libcufft.so.12
                 ${paths} PATH_SUFFIXES lib64 lib cufft/lib REQUIRED)
    # The driver comes from the machine, not the toolkit's stubs directory.
    find_library(_axon_cuda_driver NAMES cuda libcuda.so.1 REQUIRED)
    target_sources(axon_runtime PRIVATE src/cuda_engine.cpp)
    if(AXON_WITH_CUDA_OPS)
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        if(NOT AXON_NVRTC)
            unset(_axon_cuda_nvrtc CACHE)
            find_library(_axon_cuda_nvrtc NAMES nvrtc libnvrtc.so.12 libnvrtc.so.13
                         ${paths} PATH_SUFFIXES lib64 lib cuda_nvrtc/lib REQUIRED)
            set(AXON_NVRTC "${_axon_cuda_nvrtc}")
        endif()
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${AXON_NVRTC}")
        set(AXON_NVRTC "${AXON_NVRTC}" PARENT_SCOPE)
        set(ptx "${CMAKE_CURRENT_BINARY_DIR}/axon_cuda_ops.inc")
        add_custom_command(OUTPUT "${ptx}"
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/compile_cuda_ops.py"
                "${AXON_NVRTC}" "${CMAKE_CURRENT_SOURCE_DIR}/include/axon/abi/operators.h"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_ops.cu" "${ptx}"
            DEPENDS tools/compile_cuda_ops.py src/cuda_ops.cu include/axon/abi/operators.h "${AXON_NVRTC}"
            VERBATIM)
        target_sources(axon_runtime PRIVATE "${ptx}")
        target_include_directories(axon_runtime PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
        target_compile_definitions(axon_runtime PRIVATE AXON_HAS_CUDA_OPS=1)
    endif()
    target_compile_definitions(axon_runtime PRIVATE AXON_HAS_CUDA=1
        AXON_CUDA_EVENT_POLLS=${AXON_CUDA_EVENT_POLLS})
    target_include_directories(axon_runtime SYSTEM PRIVATE
        "${_axon_cuda_runtime}" "${_axon_cuda_blas}" "${_axon_cuda_fft}"
        "${_axon_cuda_crt}" "${_axon_cuda_cccl}")
    foreach(lib driver blas_lib fft_lib)
        target_link_libraries(axon_runtime PRIVATE
            "$<BUILD_INTERFACE:${_axon_cuda_${lib}}>"
            "$<INSTALL_INTERFACE:axon::cuda_${lib}>")
    endforeach()
    message(STATUS "AXON CUDA engine enabled (${_axon_cuda_runtime})")
    if(BUILD_TESTING AND CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
        add_executable(axon_cuda_engine_test tests/cuda_engine_test.cpp)
        target_link_libraries(axon_cuda_engine_test PRIVATE axon_runtime)
        target_include_directories(axon_cuda_engine_test SYSTEM PRIVATE "${_axon_cuda_runtime}")
        target_compile_options(axon_cuda_engine_test PRIVATE -Wall -Wextra -Wpedantic)
        add_test(NAME cuda_engine COMMAND axon_cuda_engine_test)
        add_test(NAME cuda_green COMMAND axon_cuda_engine_test --green)
        add_executable(axon_array_graph_cuda_test tests/array_graph_cuda_test.cpp)
        target_link_libraries(axon_array_graph_cuda_test PRIVATE axon_runtime)
        target_include_directories(axon_array_graph_cuda_test SYSTEM PRIVATE "${_axon_cuda_runtime}")
        target_compile_options(axon_array_graph_cuda_test PRIVATE -Wall -Wextra -Wpedantic)
        if(AXON_WITH_CUDA_OPS)
            target_compile_definitions(axon_array_graph_cuda_test PRIVATE AXON_HAS_CUDA_OPS=1)
        endif()
        add_test(NAME array_graph_cuda COMMAND axon_array_graph_cuda_test)
        set_tests_properties(cuda_engine cuda_green array_graph_cuda PROPERTIES
            SKIP_RETURN_CODE 77 RESOURCE_LOCK axon_cuda TIMEOUT 60)
        add_executable(axon_array_graph_bench EXCLUDE_FROM_ALL tests/array_graph_bench.cpp)
        target_link_libraries(axon_array_graph_bench PRIVATE axon_runtime)
        target_compile_options(axon_array_graph_bench PRIVATE -Wall -Wextra -Wpedantic)
        add_executable(axon_cuda_mixed_bench EXCLUDE_FROM_ALL tests/cuda_mixed_bench.cpp)
        target_link_libraries(axon_cuda_mixed_bench PRIVATE axon_runtime)
        target_compile_options(axon_cuda_mixed_bench PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()
axon_cuda_engine()
