# Optional host C++ SDKs. No CUDA compiler, discovery, device or network
# initialization is required for the default fabric build.
option(AXON_FABRIC_WITH_UCX "Enable the UCP tag adapter (UCX 1.13+)" OFF)
option(AXON_FABRIC_WITH_NCCL "Enable grouped NCCL exchange and reduction" OFF)
set(AXON_UCX_ROOT "" CACHE PATH "UCX development prefix")
set(AXON_NCCL_ROOT "" CACHE PATH "NCCL development prefix or NVIDIA wheel root")
set(AXON_CUDART_ROOT "" CACHE PATH "CUDA runtime prefix or NVIDIA wheel root")

target_sources(axon_fabric PRIVATE src/fabric_vendor.cpp)
set(vendor_targets axon_fabric)
if(BUILD_TESTING AND CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    add_executable(axon_fabric_vendor_test tests/fabric_vendor_test.cpp)
    target_link_libraries(axon_fabric_vendor_test PRIVATE axon_fabric)
    target_compile_options(axon_fabric_vendor_test PRIVATE -Wall -Wextra -Wpedantic)
    list(APPEND vendor_targets axon_fabric_vendor_test)
    add_test(NAME fabric_vendor COMMAND axon_fabric_vendor_test)
    find_package(Python3 3.10 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME fabric_vendor_python COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/fabric_vendor_test.py")
    endif()
endif()

if(AXON_FABRIC_WITH_UCX)
    find_path(AXON_UCP_INCLUDE_DIR ucp/api/ucp.h HINTS "${AXON_UCX_ROOT}" PATH_SUFFIXES include)
    find_library(AXON_UCP_LIBRARY NAMES ucp libucp.so.0 HINTS "${AXON_UCX_ROOT}" PATH_SUFFIXES lib lib64)
    find_library(AXON_UCS_LIBRARY NAMES ucs libucs.so.0 HINTS "${AXON_UCX_ROOT}" PATH_SUFFIXES lib lib64)
    if(AXON_UCP_INCLUDE_DIR AND
       AXON_UCP_LIBRARY AND
       AXON_UCS_LIBRARY)
        foreach(t IN LISTS vendor_targets)
            target_compile_definitions(${t} PRIVATE AXON_FABRIC_UCX=1)
            target_include_directories(${t} SYSTEM PRIVATE "${AXON_UCP_INCLUDE_DIR}")
            target_link_libraries(${t} PRIVATE "${AXON_UCP_LIBRARY}" "${AXON_UCS_LIBRARY}")
        endforeach()
    else()
        message(WARNING "AXON Fabric UCX SDK incomplete. Adapter reports unavailable.")
    endif()
endif()

if(AXON_FABRIC_WITH_NCCL)
    set(vendor_cuda "${AXON_CUDART_ROOT}" "${AXON_CUDA_ROOT}" ENV CUDA_HOME ENV CUDA_PATH /usr/local/cuda)
    find_path(AXON_NCCL_INCLUDE_DIR nccl.h HINTS "${AXON_NCCL_ROOT}" ${vendor_cuda}
              PATH_SUFFIXES include nccl/include)
    find_library(AXON_NCCL_LIBRARY NAMES nccl libnccl.so.2 HINTS "${AXON_NCCL_ROOT}" ${vendor_cuda}
                 PATH_SUFFIXES lib lib64 nccl/lib)
    find_path(AXON_CUDART_INCLUDE_DIR cuda_runtime_api.h HINTS ${vendor_cuda}
              PATH_SUFFIXES include cuda_runtime/include)
    find_library(AXON_CUDART_LIBRARY NAMES cudart libcudart.so.12 libcudart.so.13
                 HINTS ${vendor_cuda} PATH_SUFFIXES lib lib64 cuda_runtime/lib)
    find_path(AXON_FABRIC_CRT_INCLUDE_DIR crt/host_defines.h
              HINTS "${_axon_cuda_crt}" "${AXON_CUDA_HEADERS}" ${vendor_cuda}
              PATH_SUFFIXES include cuda_nvcc/include)
    find_path(AXON_FABRIC_CCCL_INCLUDE_DIR nv/target
              HINTS "${_axon_cuda_cccl}" "${AXON_CUDA_HEADERS}" ${vendor_cuda}
              PATH_SUFFIXES include include/cccl cuda_cccl/include)
    if(AXON_NCCL_INCLUDE_DIR AND
       AXON_NCCL_LIBRARY AND
       AXON_CUDART_INCLUDE_DIR AND
       AXON_CUDART_LIBRARY AND
       AXON_FABRIC_CRT_INCLUDE_DIR AND
       AXON_FABRIC_CCCL_INCLUDE_DIR)
        foreach(t IN LISTS vendor_targets)
            target_compile_definitions(${t} PRIVATE AXON_FABRIC_NCCL=1)
            target_include_directories(${t} SYSTEM PRIVATE "${AXON_NCCL_INCLUDE_DIR}"
                "${AXON_CUDART_INCLUDE_DIR}" "${AXON_FABRIC_CRT_INCLUDE_DIR}" "${AXON_FABRIC_CCCL_INCLUDE_DIR}")
            target_link_libraries(${t} PRIVATE "${AXON_NCCL_LIBRARY}" "${AXON_CUDART_LIBRARY}")
        endforeach()
    else()
        message(WARNING "AXON Fabric NCCL SDK incomplete. Adapter reports unavailable.")
    endif()
endif()
unset(vendor_targets)
unset(vendor_cuda)
