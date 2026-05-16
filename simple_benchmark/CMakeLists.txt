cmake_minimum_required(VERSION 3.10)
project(simple_benchmark)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 请根据实际 CANN 安装路径修改
# 常见路径: /usr/local/Ascend/ascend-toolkit/latest、/usr/local/Ascend/nnrt/latest
set(CANN_PATH "/usr/local/Ascend/ascend-toolkit/latest")

include_directories(
    ${CANN_PATH}/include
)

link_directories(
    ${CANN_PATH}/lib64
)

add_executable(simple_benchmark main.cpp)

target_link_libraries(simple_benchmark
    aclnn
    acl_runtime
    ascendcl
    dl
    pthread
)
