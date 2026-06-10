cmake_minimum_required(VERSION 3.10)
project(aclblas_aclnn_precision_test)

set(CANN_ROOT "/home/developer/Ascend/cann-9.1.0/aarch64-linux")
set(CANN_INC ${CANN_ROOT}/include)
set(CANN_LIB ${CANN_ROOT}/lib64)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_FLAGS "-Wall -O2")

set(SHARED_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cpu_reference.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../aclblas_aclnn_migration/framework/test_context.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../aclblas_aclnn_migration/utils/tensor_utils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../aclblas_aclnn_migration/utils/data_generator.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../aclblas_aclnn_migration/utils/data_checker.cpp
)

set(TEST_NAMES
    test_gemm_composite
    test_s8gemm_composite
    test_gemv_composite
    test_s8gemv_composite
    test_inplace_gemm_composite
)

foreach(test_name ${TEST_NAMES})
    add_executable(${test_name}
        ${CMAKE_CURRENT_SOURCE_DIR}/src/${test_name}.cpp
        ${SHARED_SRCS}
    )

    target_include_directories(${test_name} PRIVATE
        ${CANN_INC}
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../aclblas_aclnn_migration
    )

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

# Standalone tests (fully self-contained, no shared dependencies)
set(STANDALONE_TESTS
    test_gemm_fp16
    test_gemm_fp32
    test_gemm_int8
    test_gemv_fp16
    test_gemv_fp32
    test_gemv_int8
)

foreach(test_name ${STANDALONE_TESTS})
    add_executable(${test_name}
        ${CMAKE_CURRENT_SOURCE_DIR}/src/${test_name}.cpp
    )

    target_include_directories(${test_name} PRIVATE
        ${CANN_INC}
    )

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
