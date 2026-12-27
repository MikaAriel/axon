# Use a private prefix so no development-tree include path can mask SDK errors.
if(NOT IS_ABSOLUTE "${build}" OR NOT EXISTS "${build}/cmake_install.cmake")
    message(FATAL_ERROR "An AXON build directory is required")
endif()
set(prefix "${build}/sdk-test/prefix")
set(client "${build}/sdk-test/client")
# Concurrent CTest processes share this clean-install directory.
file(LOCK "${build}/sdk-test.lock" GUARD PROCESS TIMEOUT 120)
# A previous install, compiler flags or a caller's -latomic workaround must
# not hide missing files or missing transitive link requirements in the SDK.
file(REMOVE_RECURSE "${prefix}" "${client}")
execute_process(COMMAND "${CMAKE_COMMAND}" --install "${build}" --config "${config}" --prefix "${prefix}"
                COMMAND_ERROR_IS_FATAL ANY)
if(toolchain)
    set(target "-DCMAKE_TOOLCHAIN_FILE=${toolchain}")
else()
    set(target "-DCMAKE_CXX_COMPILER=${compiler}")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" -E env --unset=CXXFLAGS --unset=LDFLAGS
                "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_LIST_DIR}" -B "${client}"
                -G "${generator}" "-Daxon_DIR=${prefix}/${sdk}" "-DEXPECT_LOCAL=${local}"
                "${target}" "-DCMAKE_BUILD_TYPE=${config}"
                COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${client}" --config "${config}"
                COMMAND_ERROR_IS_FATAL ANY)
if(cross)
    message(STATUS "Installed SDK consumer linked for the target. Execution requires the target board.")
    return()
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" -E env --unset=LD_LIBRARY_PATH "${prefix}/${profile}" --inspect
                WORKING_DIRECTORY "${prefix}" OUTPUT_VARIABLE report
                COMMAND_ERROR_IS_FATAL ANY)
file(REAL_PATH "${prefix}/${math}" expected)
string(FIND "${report}" "math_library=${expected}\n" found)
if(found EQUAL -1)
    message(FATAL_ERROR "Installed axon_profile did not identify the packaged math library")
endif()
if(extension)
    get_filename_component(python_dir "${prefix}/${extension}" DIRECTORY)
    set(python_libs --unset=LD_LIBRARY_PATH)
    if(cuda_dirs)
        set(python_libs "LD_LIBRARY_PATH=${cuda_dirs}")
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${python_libs} --unset=AXON_PYTHON_PROFILE
        "PYTHONPATH=${python_dir}" "${python}" -B -c
        "import axon, pathlib, sys, numpy as np
if not pathlib.Path(axon.__file__).samefile(sys.argv[1]):
    raise RuntimeError('extension was not imported from the SDK')
a = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
out = axon.BufferPool(8, 1).empty(2)
plan = axon.Runtime().prepare_matmul(a, a[0], out=out, expected_calls=1)
np.testing.assert_array_equal(plan.execute(), [14, 32])"
        "${prefix}/${extension}" WORKING_DIRECTORY "${prefix}" COMMAND_ERROR_IS_FATAL ANY)
endif()
execute_process(COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${client}" -C "${config}" --output-on-failure
                COMMAND_ERROR_IS_FATAL ANY)
