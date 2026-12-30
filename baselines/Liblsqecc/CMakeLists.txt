# CLI-only build adapted from the Liblsqecc artifact (GPL-3.0).
cmake_minimum_required(VERSION 3.16)
project(SpiderLSLiblsqecc LANGUAGES CXX)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(lsqecc_slicer
    src/lsqecc_slicer_main.cpp
    src/dag/directed_graph.cpp
    src/dag/domain_dags.cpp
    src/gates/parse_gates.cpp
    src/gates/gates.cpp
    src/gates/gate_approximator.cpp
    src/gates/decompose_rotation_stream.cpp
    src/patches/dense_slice.cpp
    src/patches/dense_patch_computation.cpp
    src/patches/patches.cpp
    src/patches/sparse_slice.cpp
    src/layout/dynamic_layouts/edpc_layout.cpp
    src/layout/dynamic_layouts/determine_exposed_operators.cpp
    src/layout/graph_search/boost_based_graph_search.cpp
    src/layout/graph_search/custom_graph_search.cpp
    src/layout/router.cpp
    src/layout/ascii_layout_spec.cpp
    src/layout/layout.cpp
    src/ls_instructions/ls_instructions_from_gates.cpp
    src/ls_instructions/ls_instructions_parse.cpp
    src/ls_instructions/ls_instruction_stream.cpp
    src/ls_instructions/ls_instructions.cpp
    src/ls_instructions/parse_utils.cpp
    src/ls_instructions/catalytic_s_gate_injection_stream.cpp
    src/ls_instructions/local_instructions.cpp
    src/scheduler/wave_scheduler.cpp
)
target_compile_features(lsqecc_slicer PRIVATE cxx_std_20)
set_target_properties(lsqecc_slicer PROPERTIES
    CXX_EXTENSIONS OFF
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/bin"
)
target_include_directories(lsqecc_slicer PRIVATE
    include
    external/include
    external/ordered-map/include
)
if(MSVC)
    target_compile_options(lsqecc_slicer PRIVATE /utf-8 /bigobj /Zc:__cplusplus)
endif()
