cmake_minimum_required(VERSION 3.5.1)
project(ACL_SAMPLE_ACL_GEMM_SRC)

add_compile_options(-std=c++17 -Wall -O2)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "../../../out")

set(INC_PATH $ENV{ASCEND_HOME_PATH})
if (NOT DEFINED ENV{ASCEND_HOME_PATH})
  message(WARNING "please source the set_env.sh")
  set(INC_PATH "/usr/local/Ascend/cann")
endif ()

include_directories(${INC_PATH}/include/)
link_directories(${INC_PATH}/lib64 ${INC_PATH}/devlib)

add_executable(main sample_acl_gemm.cpp)
target_link_libraries(main ascendcl acl_cblas acl_op acl_op_executor nnopbase opapi opapi_nn stdc++)