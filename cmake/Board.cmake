# Relocatable C++ SDK and C/Python bridge for Linux boards. Keep optional
# vendor DSOs in their existing separate deployment/redistribution workflow.
if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    return()
endif()
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set(board_targets axon_core axon_task axon_math axon_memory axon_memory_c
                  axon_hardware axon_runtime axon_all)
foreach(component runtime_c local shm_slots db db_array db_worker)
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
if(TARGET axon_db_profile)
    list(APPEND board_tools axon_db_profile)
endif()
set_target_properties(${board_tools} PROPERTIES
    INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
install(TARGETS ${board_targets} EXPORT axonTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(TARGETS ${board_tools} RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
if(TARGET axon_python)
    # Keep the extension and its matching math DSO together in relocatable SDKs.
    install(TARGETS axon_python LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    install(FILES ${axon_python_helpers} DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endif()
install(DIRECTORY include/axon DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" PATTERN "features.hpp" EXCLUDE)
# The installed board SDK also works with a plain -I include path.
set(AXON_HAS_LOCAL ${AXON_WITH_LOCAL})
if(TARGET axon_db)
    set(AXON_HAS_DB ON)
endif()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/features.hpp" CONTENT
    "#pragma once\n#define AXON_NO_BULK 1\n#cmakedefine AXON_HAS_LOCAL 1\n#cmakedefine AXON_HAS_DB 1\n")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/features.hpp" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/axon/net")
set(sdk "${CMAKE_INSTALL_LIBDIR}/cmake/axon")
install(EXPORT axonTargets NAMESPACE axon:: DESTINATION "${sdk}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/axonConfig.cmake"
    "include(CMakeFindDependencyMacro)\nfind_dependency(Threads)\n${db_dependencies}include(\"\${CMAKE_CURRENT_LIST_DIR}/axonTargets.cmake\")\n")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/axonConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY ExactVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/axonConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/axonConfigVersion.cmake" DESTINATION "${sdk}")

if(BUILD_TESTING)
    set(python_test_args "")
    if(TARGET axon_python)
        list(APPEND python_test_args "-Dpython=${Python3_EXECUTABLE}"
            "-Dextension=${CMAKE_INSTALL_LIBDIR}/$<TARGET_FILE_NAME:axon_python>")
        if(AXON_WITH_CUDA)
            # The relocatable SDK does not bundle NVIDIA libraries. Expose only
            # the selected vendor directories to the installed Python smoke test.
            get_filename_component(cublas_dir "${_axon_cuda_blas_lib}" DIRECTORY)
            get_filename_component(cufft_dir "${_axon_cuda_fft_lib}" DIRECTORY)
            list(APPEND python_test_args "-Dcuda_dirs=${cublas_dir}:${cufft_dir}")
        endif()
    endif()
    add_test(NAME sdk_installed COMMAND "${CMAKE_COMMAND}"
        ${python_test_args}
        "-Dbuild=${CMAKE_CURRENT_BINARY_DIR}" "-Dsdk=${sdk}" "-Dconfig=$<CONFIG>"
        "-Dlocal=$<BOOL:${AXON_WITH_LOCAL}>" "-Dgenerator=${CMAKE_GENERATOR}"
        "-Dcompiler=${CMAKE_CXX_COMPILER}" "-Dtoolchain=${CMAKE_TOOLCHAIN_FILE}"
        "-Dprofile=${CMAKE_INSTALL_BINDIR}/$<TARGET_FILE_NAME:axon_profile>"
        "-Dmath=${CMAKE_INSTALL_LIBDIR}/$<TARGET_FILE_NAME:axon_math>"
        "-Dcross=${CMAKE_CROSSCOMPILING}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk_consumer/install.cmake")
    set(sdk_timeout 120)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^armv6")
        set(sdk_timeout 600)
    endif()
    set(AXON_SDK_TEST_TIMEOUT "${sdk_timeout}" CACHE STRING "SDK install/consumer test timeout (seconds)")
    if(NOT AXON_SDK_TEST_TIMEOUT MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR "AXON_SDK_TEST_TIMEOUT must be a positive integer")
    endif()
    set_tests_properties(sdk_installed PROPERTIES TIMEOUT "${AXON_SDK_TEST_TIMEOUT}")
endif()
