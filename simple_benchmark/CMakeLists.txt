cmake_minimum_required(VERSION 3.10)
project(simple_benchmark)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 请根据实际 CANN 安装路径修改
# 常见路径: /usr/local/Ascend/ascend-toolkit/latest、/usr/local/Ascend/nnrt/latest
set(CANN_PATH "/home/developer/Ascend/cann-9.1.0")

include_directories(
    ${CANN_PATH}/include
)

link_directories(
    ${CANN_PATH}/lib64
    ${CMAKE_SOURCE_DIR}/build/api/acl/acl_cblas
)

add_executable(simple_benchmark main.cpp)

target_link_libraries(simple_benchmark
    ascendcl
    acl_rt
    acl_cblas
    nnopbase
    opapi_nn
    dl
    pthread
)
