option(AXON_ADAPTIVE_WITH_CUPTI "Build explicit process-wide CUPTI activity diagnostics" OFF)
set(AXON_CUPTI_ROOT "" CACHE PATH "CUPTI toolkit or cuda_cupti wheel prefix")
add_library(axon_adaptive_activity STATIC src/adaptive_activity.cpp)
add_library(axon::adaptive_activity ALIAS axon_adaptive_activity)
target_link_libraries(axon_adaptive_activity PUBLIC axon_core PRIVATE ${CMAKE_DL_LIBS})
target_compile_options(axon_adaptive_activity PRIVATE -Wall -Wextra -Wpedantic)

if(AXON_ADAPTIVE_WITH_CUPTI)
    find_path(AXON_CUPTI_INCLUDE_DIR cupti_activity.h HINTS "${AXON_CUPTI_ROOT}" "${AXON_CUDA_ROOT}"
        ENV CUDA_HOME ENV CUDA_PATH /usr/local/cuda
        PATH_SUFFIXES include cuda_cupti/include extras/CUPTI/include)
    find_path(AXON_ACTIVITY_CUDA_INCLUDE cuda.h HINTS "${_axon_cuda_runtime}" "${AXON_CUDA_ROOT}"
        ENV CUDA_HOME ENV CUDA_PATH /usr/local/cuda PATH_SUFFIXES include cuda_runtime/include)
    find_path(AXON_ACTIVITY_CRT_INCLUDE crt/host_defines.h HINTS "${_axon_cuda_crt}" "${AXON_CUDA_HEADERS}"
        "${AXON_CUDA_ROOT}" ENV CUDA_HOME ENV CUDA_PATH /usr/local/cuda PATH_SUFFIXES include cuda_nvcc/include)
    if(AXON_CUPTI_INCLUDE_DIR AND AXON_ACTIVITY_CUDA_INCLUDE AND AXON_ACTIVITY_CRT_INCLUDE)
        # The installed SDK chooses the activity record ABI. The loader requires
        # exactly this CUPTI API version before registering any callback.
        foreach(kind Memcpy Kernel)
            unset(_axon_record_${kind})
            file(STRINGS "${AXON_CUPTI_INCLUDE_DIR}/cupti_activity.h" _axon_activity_decl
                 REGEX "^} CUpti_Activity${kind}[0-9]+;")
            if(_axon_activity_decl MATCHES "^} (CUpti_Activity${kind}[0-9]+)")
                set(_axon_record_${kind} "${CMAKE_MATCH_1}")
            endif()
        endforeach()
    endif()
    if(_axon_record_Memcpy AND _axon_record_Kernel)
        target_compile_definitions(axon_adaptive_activity PRIVATE AXON_HAS_CUPTI_ACTIVITY=1
            AXON_ACTIVITY_COPY=${_axon_record_Memcpy} AXON_ACTIVITY_KERNEL=${_axon_record_Kernel})
        target_include_directories(axon_adaptive_activity SYSTEM PRIVATE "${AXON_CUPTI_INCLUDE_DIR}"
            "${AXON_ACTIVITY_CUDA_INCLUDE}" "${AXON_ACTIVITY_CRT_INCLUDE}")
        message(STATUS "AXON CUPTI diagnostic adapter: ${_axon_record_Memcpy}, ${_axon_record_Kernel}")
    else()
        message(WARNING "AXON CUPTI headers unavailable or unsupported. Activity adapter disabled.")
    endif()
endif()

if(BUILD_TESTING AND CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    add_executable(axon_adaptive_activity_test tests/adaptive_activity_test.cpp)
    target_link_libraries(axon_adaptive_activity_test PRIVATE axon_adaptive_activity)
    target_compile_options(axon_adaptive_activity_test PRIVATE -Wall -Wextra -Wpedantic)
    if(AXON_WITH_CUDA AND TARGET axon_heterogeneous)
        target_link_libraries(axon_adaptive_activity_test PRIVATE axon_heterogeneous)
        target_compile_definitions(axon_adaptive_activity_test PRIVATE AXON_ACTIVITY_GPU_TEST=1)
    endif()
    add_test(NAME adaptive_activity COMMAND axon_adaptive_activity_test)
endif()
