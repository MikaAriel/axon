option(AXON_WITH_PYTHON "Build the native CPython and NumPy extension" OFF)
if(NOT AXON_WITH_PYTHON)
    return()
endif()

find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter Development.Module NumPy)
Python3_add_library(axon_python MODULE WITH_SOABI src/python.cpp src/python_pool.cpp src/python_fft.cpp)
set(axon_python_helpers python/_axon_policy.py python/_axon_environment.py)
foreach(helper IN LISTS axon_python_helpers)
    get_filename_component(filename "${helper}" NAME)
    file(GENERATE OUTPUT "$<TARGET_FILE_DIR:axon_python>/${filename}"
        INPUT "${CMAKE_CURRENT_SOURCE_DIR}/${helper}")
endforeach()
target_link_libraries(axon_python PRIVATE axon_runtime Python3::NumPy)
target_compile_definitions(axon_python PRIVATE
    NPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION
    AXON_MATH_BUILD_ID="${math_id}-$<CONFIG>")
target_compile_options(axon_python PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(axon_python PROPERTIES OUTPUT_NAME axon
    BUILD_RPATH_USE_ORIGIN ON INSTALL_RPATH "$ORIGIN" CXX_VISIBILITY_PRESET hidden)

if(BUILD_TESTING AND CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR AND NOT CMAKE_CROSSCOMPILING)
    foreach(suite python python_pool python_fft python_benchmark python_workloads python_profile python_device)
        add_test(NAME ${suite} COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=$<TARGET_FILE_DIR:axon_python>"
            "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/${suite}_test.py")
        set_tests_properties(${suite} PROPERTIES TIMEOUT 60 LABELS python)
    endforeach()
endif()
