# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.

cmake_minimum_required(VERSION 3.5.1)
project(finalize_and_set_device)

add_compile_options(-std=c++17)

set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")
set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
if (NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif ()

if (DEFINED ENV{ASCEND_HOME_PATH})
  set(ASCEND_INSTALL_PATH $ENV{ASCEND_HOME_PATH})
else ()
  set(ASCEND_INSTALL_PATH "/usr/local/Ascend/ascend-toolkit/latest")
  message(WARNING "ASCEND_HOME_PATH not set, fallback to: ${ASCEND_INSTALL_PATH}")
endif ()
message(STATUS "ASCEND_INSTALL_PATH = ${ASCEND_INSTALL_PATH}")

include_directories(${ASCEND_INSTALL_PATH}/include)

link_directories(
  ${ASCEND_INSTALL_PATH}/devlib
  ${ASCEND_INSTALL_PATH}/lib64
)

add_executable(main main.cpp)

target_link_libraries(main
  ge_runner_v2
  graph
  acl_rt
  ascendcl
  stdc++
)
