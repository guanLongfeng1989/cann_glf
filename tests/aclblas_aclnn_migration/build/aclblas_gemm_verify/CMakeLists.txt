cmake_minimum_required(VERSION 3.10)
project(aclblas_gemm_verify)

set(CANN_ROOT "/home/developer/Ascend/cann-9.0.0/aarch64-linux")
set(CANN_INC ${CANN_ROOT}/include)
set(CANN_LIB ${CANN_ROOT}/lib64)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS "-Wall -O2")

add_executable(test_aclblas_gemm test_aclblas_gemm.cpp)

target_include_directories(test_aclblas_gemm PRIVATE ${CANN_INC})
target_link_directories(test_aclblas_gemm PRIVATE ${CANN_LIB})
target_link_libraries(test_aclblas_gemm PRIVATE
    ascendcl
    acl_cblas
    acl_op_executor
    nnopbase
    opapi
    opapi_nn
)
