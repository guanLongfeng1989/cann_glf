cmake_minimum_required(VERSION 3.16)
project(cpu_add_custom LANGUAGES CXX)

set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
set(INCLUDE_DIR ${ASCEND_PATH}/include)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -Wno-deprecated-declarations")

set(common_compile_definitions
    _GLIBCXX_USE_CXX11_ABI=0
)

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
)
find_package(Torch REQUIRED HINTS ${TORCH_CMAKE_PREFIX_PATH})

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_NPU_PATH
)
set(TORCH_NPU_INCLUDE_DIRS ${TORCH_NPU_PATH}/include)
set(TORCH_NPU_LIBRARIES ${TORCH_NPU_PATH}/lib)

add_library(${PROJECT_NAME} SHARED
    cpu_add_kernel/cpu_add_impl.cpp
    cpu_add_kernel/custom_op.cpp
)

# 固定 .so 名字，与 ascendc_add_custom 保持一致
set_target_properties(${PROJECT_NAME} PROPERTIES
    OUTPUT_NAME cust_opapi
)

target_compile_definitions(${PROJECT_NAME} PRIVATE
    ${common_compile_definitions}
)

target_include_directories(${PROJECT_NAME} PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_NPU_INCLUDE_DIRS}
    ${INCLUDE_DIR}
    ${INCLUDE_DIR}/graph
    ${INCLUDE_DIR}/register
    ${INCLUDE_DIR}/external
    ${INCLUDE_DIR}/experiment
    ${INCLUDE_DIR}/experiment/platform
    ${INCLUDE_DIR}/experiment/runtime
)

target_link_libraries(${PROJECT_NAME} PRIVATE
    -Wl,--no-as-needed
    torch_npu
    Python3::Python
    ascendcl
    ge_compiler
    ge_common
    ge_executor
    ge_runner
    ge_runner_v2
    pthread
    dl
    c10
    torch
    torch_cpu
    -Wl,--as-needed
)

target_link_directories(${PROJECT_NAME} PRIVATE
    ${ASCEND_PATH}/lib64/
    ${TORCH_NPU_LIBRARIES}
)

target_compile_options(${PROJECT_NAME} PRIVATE
    ${TORCH_CXX_FLAGS}
)

set(CUSTOM_INSTALL_PATH ${CMAKE_SOURCE_DIR}/build)

message(STATUS "CUSTOM_INSTALL_PATH: ${CUSTOM_INSTALL_PATH}")

install(
    TARGETS ${PROJECT_NAME}
    DESTINATION ${CUSTOM_INSTALL_PATH}
)

set(MY_PROJECT_NAME ${PROJECT_NAME})
set(MY_CUSTOM_INSTALL_PATH ${CUSTOM_INSTALL_PATH})

install(CODE "
    message(STATUS \"\")
    message(STATUS \"===================================================\")
    message(STATUS \"Installation of ${MY_PROJECT_NAME} completed!\")
    message(STATUS \"Generated files are:\")
    message(STATUS \"  ${MY_CUSTOM_INSTALL_PATH}/libcust_opapi.so\")
    message(STATUS \"Please set environment variables:\")
    message(STATUS \"  export ASCEND_CUSTOM_OPP_PATH=${MY_CUSTOM_INSTALL_PATH}:\$ASCEND_CUSTOM_OPP_PATH\")
")
