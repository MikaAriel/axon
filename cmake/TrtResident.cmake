add_executable(axon_infer_trt_resident benchmarks/inference/trt_resident.cpp)
target_link_libraries(axon_infer_trt_resident PRIVATE axon_tensorrt)
target_compile_options(axon_infer_trt_resident PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off)
