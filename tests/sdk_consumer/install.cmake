# Use a private prefix so no development-tree include path can mask SDK errors.
set(prefix "${build}/sdk-test/prefix")
set(client "${build}/sdk-test/client")
execute_process(COMMAND "${CMAKE_COMMAND}" --install "${build}" --config "${config}" --prefix "${prefix}"
                COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_LIST_DIR}" -B "${client}"
                -G "${generator}" "-Daxon_DIR=${prefix}/${sdk}" "-DEXPECT_LOCAL=${local}"
                "-DCMAKE_CXX_COMPILER=${compiler}" "-DCMAKE_BUILD_TYPE=${config}"
                "-DCMAKE_CXX_FLAGS=${flags}" "-DCMAKE_EXE_LINKER_FLAGS=${ldflags}"
                COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${client}" --config "${config}"
                COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${client}" -C "${config}" --output-on-failure
                COMMAND_ERROR_IS_FATAL ANY)
