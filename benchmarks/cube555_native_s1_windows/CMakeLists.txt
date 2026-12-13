cmake_minimum_required(VERSION 3.22)

set(DONOR_ROOT "" CACHE PATH "MultiGPUBeamSearch source root")
if(NOT EXISTS "${DONOR_ROOT}/tools/stream1_ensemble_benchmark.cpp")
    message(FATAL_ERROR "Set DONOR_ROOT to the MultiGPUBeamSearch checkout")
endif()

project(cube555_native_s1 LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
find_package(Torch REQUIRED)

add_executable(stream1_ensemble_benchmark
    "${DONOR_ROOT}/tools/stream1_ensemble_benchmark.cpp")
add_executable(cube555_native_key_dump dump_keys.cpp)
target_include_directories(cube555_native_key_dump PRIVATE "${DONOR_ROOT}/tools")

foreach(scorer_target IN ITEMS stream1_ensemble_benchmark cube555_native_key_dump)
    target_sources(${scorer_target} PRIVATE
        "${DONOR_ROOT}/cuda/stream1_ensemble_readout.cu"
        "${DONOR_ROOT}/cuda/stream1_blend_readout.cu")
    target_compile_features(${scorer_target} PRIVATE cxx_std_20)
    set_target_properties(${scorer_target} PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_include_directories(${scorer_target} PRIVATE "${DONOR_ROOT}/src")
    target_compile_definitions(${scorer_target} PRIVATE
        BEAM_STATE_LOGICAL_BYTES=150 BEAM_STATE_PHYSICAL_BYTES=160
        BEAM_STATE_ALIGNMENT=16 BEAM_MOVE_COUNT=30 BEAM_HAS_CUTLASS=0 NOMINMAX)
    target_link_libraries(${scorer_target} PRIVATE ${TORCH_LIBRARIES} CUDA::cudart)
endforeach()
