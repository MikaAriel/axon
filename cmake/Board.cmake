# Relocatable C++ SDK and C/Python bridge for Linux boards. Keep optional
# vendor DSOs in their existing separate deployment/redistribution workflow.
if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR OR AXON_WITH_POSTGRESQL)
    return()
endif()
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set(board_targets axon_core axon_task axon_math axon_memory axon_memory_c
                  axon_hardware axon_runtime axon_all)
foreach(component runtime_c local shm_slots)
    if(TARGET axon_${component})
        list(APPEND board_targets axon_${component})
    endif()
endforeach()
foreach(target IN LISTS board_targets)
    string(REGEX REPLACE "^axon_" "" exported "${target}")
    set_target_properties(${target} PROPERTIES EXPORT_NAME "${exported}")
endforeach()
set_target_properties(axon_all PROPERTIES EXPORT_NAME axon)
set_target_properties(axon_profile axon_rt_profile axon_counters PROPERTIES
    INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
install(TARGETS ${board_targets} EXPORT axonTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(TARGETS axon_profile axon_rt_profile axon_counters RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(DIRECTORY include/axon DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" PATTERN "features.hpp" EXCLUDE)
# The installed board SDK also works with a plain -I include path.
set(AXON_HAS_LOCAL ${AXON_WITH_LOCAL})
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/features.hpp" CONTENT
    "#pragma once\n#define AXON_NO_BULK 1\n#cmakedefine AXON_HAS_LOCAL 1\n")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/features.hpp" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/axon/net")
set(sdk "${CMAKE_INSTALL_LIBDIR}/cmake/axon")
install(EXPORT axonTargets NAMESPACE axon:: DESTINATION "${sdk}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/axonConfig.cmake"
    "include(CMakeFindDependencyMacro)\nfind_dependency(Threads)\ninclude(\"\${CMAKE_CURRENT_LIST_DIR}/axonTargets.cmake\")\n")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/axonConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY ExactVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/axonConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/axonConfigVersion.cmake" DESTINATION "${sdk}")

if(BUILD_TESTING AND NOT CMAKE_CROSSCOMPILING)
    add_test(NAME sdk_installed COMMAND "${CMAKE_COMMAND}"
        "-Dbuild=${CMAKE_CURRENT_BINARY_DIR}" "-Dsdk=${sdk}" "-Dconfig=$<CONFIG>"
        "-Dlocal=$<BOOL:${AXON_WITH_LOCAL}>" "-Dgenerator=${CMAKE_GENERATOR}"
        "-Dcompiler=${CMAKE_CXX_COMPILER}" "-Dflags=${CMAKE_CXX_FLAGS}"
        "-Dldflags=${CMAKE_EXE_LINKER_FLAGS}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk_consumer/install.cmake")
    set_tests_properties(sdk_installed PROPERTIES TIMEOUT 120)
endif()
