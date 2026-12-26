# This module uses host C++ and vendor libraries. No CUDA language compiler
# or toolkit discovery runs for CPU-only consumers.
option(AXON_WITH_CUDA "Build the CUDA Driver, cuBLAS and cuFFT engine" OFF)
if(NOT AXON_WITH_CUDA)
    return()
endif()
set(AXON_CUDA_ROOT "" CACHE PATH "CUDA toolkit prefix or NVIDIA wheel directory")
set(AXON_CUDA_HEADERS "" CACHE PATH "Optional separate NVIDIA CRT and CCCL header prefix")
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
    target_compile_definitions(axon_runtime PRIVATE AXON_HAS_CUDA=1)
    target_include_directories(axon_runtime SYSTEM PRIVATE
        "${_axon_cuda_runtime}" "${_axon_cuda_blas}" "${_axon_cuda_fft}"
        "${_axon_cuda_crt}" "${_axon_cuda_cccl}")
    target_link_libraries(axon_runtime PRIVATE
        "${_axon_cuda_driver}" "${_axon_cuda_blas_lib}" "${_axon_cuda_fft_lib}")
    message(STATUS "AXON CUDA engine enabled (${_axon_cuda_runtime})")
    if(BUILD_TESTING AND CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
        add_executable(axon_cuda_engine_test tests/cuda_engine_test.cpp)
        target_link_libraries(axon_cuda_engine_test PRIVATE axon_runtime)
        target_include_directories(axon_cuda_engine_test SYSTEM PRIVATE "${_axon_cuda_runtime}")
        target_compile_options(axon_cuda_engine_test PRIVATE -Wall -Wextra -Wpedantic)
        add_test(NAME cuda_engine COMMAND axon_cuda_engine_test)
        add_test(NAME cuda_green COMMAND axon_cuda_engine_test --green)
        set_tests_properties(cuda_engine cuda_green PROPERTIES
            SKIP_RETURN_CODE 77 RESOURCE_LOCK axon_cuda TIMEOUT 60)
        add_executable(axon_cuda_mixed_bench EXCLUDE_FROM_ALL tests/cuda_mixed_bench.cpp)
        target_link_libraries(axon_cuda_mixed_bench PRIVATE axon_runtime)
        target_compile_options(axon_cuda_mixed_bench PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()
axon_cuda_engine()
