# Relocatable C++ SDK and C/Python bridge for Linux. Keep optional
# vendor DSOs in their existing separate deployment/redistribution workflow.
if(SKBUILD OR NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    return()
endif()
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set(board_targets axon_core axon_task axon_math axon_memory axon_memory_c
                  axon_hardware axon_runtime axon_all)
# A Bulk-only build embeds the frame objects in axon_bulk. Also produce the
# standalone archive for installed applications that link axon::memory.
set_target_properties(axon_memory PROPERTIES EXCLUDE_FROM_ALL OFF)
foreach(component attention inference tensorrt runtime_c local shm_slots db db_array db_worker db_inference wire bulk)
    if(TARGET axon_${component})
        list(APPEND board_targets axon_${component})
    endif()
endforeach()
foreach(target IN LISTS board_targets)
    string(REGEX REPLACE "^axon_" "" exported "${target}")
    set_target_properties(${target} PROPERTIES EXPORT_NAME "${exported}")
endforeach()
set_target_properties(axon_all PROPERTIES EXPORT_NAME axon)
set(board_tools axon_profile axon_rt_profile axon_counters)
if(TARGET axon_infer_trt)
    list(APPEND board_tools axon_infer_trt)
endif()
if(TARGET axon_infer)
    list(APPEND board_tools axon_infer axon_infer_latency axon_infer_session axon_infer_total)
    install(FILES python/axon_export.py python/axon_packed.py python/axon_tensor.py python/axon_adaptive.py python/axon_execution.py
            python/axon_session_profile.py python/axon_session_total.py DESTINATION "${CMAKE_INSTALL_DATADIR}/axon" COMPONENT sdk)
endif()
if(TARGET axon_db_path_profile)
    list(APPEND board_tools axon_db_path_profile)
    install(FILES python/axon_db_path.py DESTINATION "${CMAKE_INSTALL_DATADIR}/axon" COMPONENT sdk)
endif()
if(TARGET axon_db_profile)
    list(APPEND board_tools axon_db_profile)
endif()
file(RELATIVE_PATH sdk_libdir "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_FULL_LIBDIR}")
set_target_properties(${board_tools} PROPERTIES INSTALL_RPATH "$ORIGIN/${sdk_libdir}")
install(TARGETS ${board_targets} EXPORT axonTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT sdk
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT sdk
    INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(TARGETS ${board_tools} RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT sdk)
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/axon" COMPONENT sdk)
if(TARGET axon_python)
    # Keep the extension and its matching math DSO together in relocatable SDKs.
    install(TARGETS axon_python LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT sdk)
    install(FILES ${axon_python_helpers} DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT sdk)
endif()
install(DIRECTORY include/axon DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT sdk
    PATTERN "features.hpp" EXCLUDE
    PATTERN "workload_trace.hpp" EXCLUDE
    PATTERN "adaptive_*.hpp" EXCLUDE
    PATTERN "fabric_*.hpp" EXCLUDE) # Source-only experimental targets.
# With plain -I the full SDK is visible. With CMake each target instead
# supplies only its own capabilities and those of its public dependencies.
set(AXON_HAS_LOCAL ${AXON_WITH_LOCAL})
set(AXON_HAS_BULK ${AXON_WITH_BULK})
set(AXON_HAS_SHM_SLOTS ${AXON_WITH_SHM_SLOTS})
set(AXON_NO_BULK OFF)
if(NOT AXON_HAS_BULK)
    set(AXON_NO_BULK ON)
endif()
set(AXON_HAS_DB OFF)
if(TARGET axon_db)
    set(AXON_HAS_DB ON)
endif()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/features.hpp" CONTENT [=[
#pragma once
#ifndef AXON_TARGET_FEATURES
#cmakedefine AXON_NO_BULK 1
#cmakedefine AXON_HAS_BULK 1
#cmakedefine AXON_HAS_LOCAL 1
#cmakedefine AXON_HAS_SHM_SLOTS 1
#cmakedefine AXON_HAS_DB 1
#endif
]=])
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/features.hpp" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/axon/net" COMPONENT sdk)
set(sdk "${CMAKE_INSTALL_LIBDIR}/cmake/axon")
install(EXPORT axonTargets NAMESPACE axon:: DESTINATION "${sdk}" COMPONENT sdk)
configure_package_config_file("${CMAKE_CURRENT_LIST_DIR}/axonConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/axonConfig.cmake" INSTALL_DESTINATION "${sdk}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/axonConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY ExactVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/axonConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/axonConfigVersion.cmake" DESTINATION "${sdk}" COMPONENT sdk)

if(BUILD_TESTING)
    set(python_test_args "")
    if(TARGET axon_python)
        list(APPEND python_test_args "-Dpython=${Python3_EXECUTABLE}"
            "-Dextension=${CMAKE_INSTALL_LIBDIR}/$<TARGET_FILE_NAME:axon_python>")
    endif()
    # Allow system dependencies staged in nonstandard prefixes, excluding
    # AXON's build tree from the dynamic library search path.
    set(sdk_libs "")
    if(AXON_WITH_BULK)
        list(APPEND sdk_libs ${AXON_WIRE_LIBRARY_DIRS} ${AXON_YAML_LIBRARY_DIRS})
        if(AXON_WITH_MDNS)
            list(APPEND sdk_libs ${AXON_AVAHI_LIBRARY_DIRS})
        endif()
        if(AXON_WITH_RDMA)
            get_filename_component(rdma_dir "${RDMA_CM}" DIRECTORY)
            list(APPEND sdk_libs "${rdma_dir}")
        endif()
    endif()
    if(AXON_WITH_CUDA)
        foreach(library _axon_cuda_driver _axon_cuda_blas_lib _axon_cuda_fft_lib)
            get_filename_component(lib_dir "${${library}}" DIRECTORY)
            list(APPEND sdk_libs "${lib_dir}")
        endforeach()
    endif()
    list(REMOVE_DUPLICATES sdk_libs)
    list(JOIN sdk_libs ":" sdk_libs)
    add_test(NAME sdk_installed COMMAND "${CMAKE_COMMAND}"
        ${python_test_args}
        "-Dbuild=${CMAKE_CURRENT_BINARY_DIR}" "-Dsdk=${sdk}" "-Dconfig=$<CONFIG>"
        "-Dlocal=$<BOOL:${AXON_WITH_LOCAL}>" "-Dgenerator=${CMAKE_GENERATOR}"
        "-Dbulk=$<BOOL:${AXON_WITH_BULK}>" "-Dshm=$<BOOL:${AXON_WITH_SHM_SLOTS}>"
        "-Ddb=$<BOOL:${AXON_HAS_DB}>" "-Dcuda_root=${AXON_CUDA_ROOT}" "-Dlibs=${sdk_libs}"
        "-Dcompiler=${CMAKE_CXX_COMPILER}" "-Dtoolchain=${CMAKE_TOOLCHAIN_FILE}"
        "-Dsysroot=${CMAKE_SYSROOT}" "-Dprocessor=${CMAKE_SYSTEM_PROCESSOR}"
        "-Dtarget_flags=${CMAKE_CXX_FLAGS}" "-Dsystem=${CMAKE_SYSTEM_NAME}"
        "-Dprofile=${CMAKE_INSTALL_BINDIR}/$<TARGET_FILE_NAME:axon_profile>"
        "-Dmath=${CMAKE_INSTALL_LIBDIR}/$<TARGET_FILE_NAME:axon_math>"
        "-Dcross=${CMAKE_CROSSCOMPILING}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk_consumer/install.cmake")
    set(sdk_timeout 180)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^armv6")
        set(sdk_timeout 600)
    endif()
    set(AXON_SDK_TEST_TIMEOUT "${sdk_timeout}" CACHE STRING "SDK install/consumer test timeout (seconds)")
    if(NOT AXON_SDK_TEST_TIMEOUT MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR "AXON_SDK_TEST_TIMEOUT must be a positive integer")
    endif()
    set_tests_properties(sdk_installed PROPERTIES TIMEOUT "${AXON_SDK_TEST_TIMEOUT}")
endif()
