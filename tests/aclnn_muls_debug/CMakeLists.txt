cmake_minimum_required(VERSION 3.10)
project(aclnn_debug_test)

set(CANN_ROOT "/home/developer/Ascend/cann-9.1.0/aarch64-linux")
set(CANN_INC ${CANN_ROOT}/include)
set(CANN_LIB ${CANN_ROOT}/lib64)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_FLAGS "-Wall -O2")

set(TEST_NAMES
    test_gemm_batch_perf
    test_gemm_fp16
    test_gemm_fp32
    test_gemm_int8
    test_gemm_perf
    test_gemv_fp16
    test_gemv_fp32
    test_gemv_int8
)

foreach(test_name ${TEST_NAMES})
    add_executable(${test_name} ${test_name}.cpp)

    target_include_directories(${test_name} PRIVATE ${CANN_INC})
    target_link_directories(${test_name} PRIVATE ${CANN_LIB})
    target_link_libraries(${test_name} PRIVATE
        ascendcl
        acl_cblas
        acl_op_executor
        nnopbase
        opapi
        opapi_nn
    )
endforeach()
