cmake_minimum_required(VERSION 3.10)
project(aclblas_aclnn_migration_test)

# CANN path
set(CANN_ROOT "/home/developer/Ascend/cann-9.0.0/aarch64-linux")
set(CANN_INC ${CANN_ROOT}/include)
set(CANN_LIB ${CANN_ROOT}/lib64)

# Compile options
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_FLAGS "-Wall -O2")

# Source files (exclude build directory)
file(GLOB_RECURSE SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
)
list(FILTER SOURCES EXCLUDE REGEX "${CMAKE_CURRENT_SOURCE_DIR}/build/.*")

# Executable
add_executable(aclblas_aclnn_test ${SOURCES})

# Include paths
target_include_directories(aclblas_aclnn_test PRIVATE
    ${CANN_INC}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# Link libraries
target_link_directories(aclblas_aclnn_test PRIVATE ${CANN_LIB})
target_link_libraries(aclblas_aclnn_test PRIVATE
    ascendcl
    acl_cblas
    acl_op_executor
    nnopbase
    opapi
    opapi_nn
)
