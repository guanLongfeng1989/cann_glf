cmake_minimum_required(VERSION 3.14)
project(dynamic_shape_custom_op LANGUAGES CXX)

option(DYN_BUILD_CUSTOM_OP "Build libcust_opapi.so for GE" ON)
option(DYN_BUILD_GRAPH_BUILD "Build graph_build exporter for ATC" ON)
option(DYN_BUILD_MODEL_EXEC "Build OM execution demo" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(COMMON_COMPILE_OPTIONS -Wall -Wextra -Wno-unused-parameter)

set(PROJECT_OUTPUT_DIR "${CMAKE_SOURCE_DIR}/output")
file(MAKE_DIRECTORY "${PROJECT_OUTPUT_DIR}")

if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
  set(OPP_OS_TYPE "windows")
else()
  set(OPP_OS_TYPE "linux")
endif()

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" CMAKE_SYSTEM_PROCESSOR_LOWER)
if(CMAKE_SYSTEM_PROCESSOR_LOWER MATCHES "^(aarch64|arm64)$")
  set(OPP_CPU_TYPE "aarch64")
elseif(CMAKE_SYSTEM_PROCESSOR_LOWER MATCHES "^(x86_64|amd64)$")
  set(OPP_CPU_TYPE "x86_64")
else()
  set(OPP_CPU_TYPE "${CMAKE_SYSTEM_PROCESSOR_LOWER}")
endif()

set(CUSTOM_OP_OUTPUT_DIR "${PROJECT_OUTPUT_DIR}/op_graph/lib/${OPP_OS_TYPE}/${OPP_CPU_TYPE}")
file(MAKE_DIRECTORY "${CUSTOM_OP_OUTPUT_DIR}")
set(CUSTOM_OP_INCLUDE_DIR "${PROJECT_OUTPUT_DIR}/op_graph/include")
file(MAKE_DIRECTORY "${CUSTOM_OP_INCLUDE_DIR}")

set(KERNEL_SOURCE_FILE "${CMAKE_SOURCE_DIR}/ge/add_custom_kernel.cpp")
set(OP_PROTO_HEADER_SOURCE_FILE "${CMAKE_SOURCE_DIR}/ge/add_custom.h")
configure_file("${KERNEL_SOURCE_FILE}" "${CUSTOM_OP_OUTPUT_DIR}/add_custom_kernel.cpp" COPYONLY)
configure_file("${OP_PROTO_HEADER_SOURCE_FILE}" "${CUSTOM_OP_INCLUDE_DIR}/add_custom.h" COPYONLY)

set(ASCEND_HOME_PATH_OVERRIDE "" CACHE PATH "Optional ASCEND_HOME_PATH override")
if(ASCEND_HOME_PATH_OVERRIDE)
  set(ASCEND_HOME_PATH "${ASCEND_HOME_PATH_OVERRIDE}")
else()
  set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
endif()

if(ASCEND_HOME_PATH)
  message(STATUS "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}")
else()
  message(WARNING "ASCEND_HOME_PATH is empty.")
endif()

if(DYN_BUILD_CUSTOM_OP)
  add_library(cust_opapi SHARED
    ge/custom_op.cpp
    ge/utils/compile_utils.cpp
    ge/utils/kernel_binary_map_utils.cpp
  )
  target_compile_options(cust_opapi PRIVATE ${COMMON_COMPILE_OPTIONS})
  target_compile_definitions(cust_opapi PRIVATE _GLIBCXX_USE_CXX11_ABI=0)

  if(ASCEND_HOME_PATH)
    target_include_directories(cust_opapi PRIVATE
      "${ASCEND_HOME_PATH}/include"
      "${ASCEND_HOME_PATH}/include/graph"
      "${ASCEND_HOME_PATH}/include/register"
      "${ASCEND_HOME_PATH}/include/external"
    )
    target_link_directories(cust_opapi PRIVATE "${ASCEND_HOME_PATH}/lib64")
    target_link_libraries(cust_opapi PRIVATE
      -Wl,--no-as-needed
      ascendcl
      acl_rtc
      lowering
      register
      gert
      custom_op_registry_static
      dl
      -Wl,--as-needed
    )
  endif()

  set_target_properties(cust_opapi PROPERTIES
    OUTPUT_NAME "cust_opapi"
    LIBRARY_OUTPUT_DIRECTORY "${CUSTOM_OP_OUTPUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${CUSTOM_OP_OUTPUT_DIR}"
    ARCHIVE_OUTPUT_DIRECTORY "${CUSTOM_OP_OUTPUT_DIR}"
  )

  install(FILES "${KERNEL_SOURCE_FILE}" DESTINATION "${CUSTOM_OP_OUTPUT_DIR}")
  install(FILES "${OP_PROTO_HEADER_SOURCE_FILE}" DESTINATION "${CUSTOM_OP_INCLUDE_DIR}")
endif()

if(DYN_BUILD_GRAPH_BUILD)
  add_executable(dynamic_shape_graph_build graph_build/main.cc)
  target_compile_options(dynamic_shape_graph_build PRIVATE ${COMMON_COMPILE_OPTIONS})
  target_compile_definitions(dynamic_shape_graph_build PRIVATE _GLIBCXX_USE_CXX11_ABI=0)

  if(ASCEND_HOME_PATH)
    target_include_directories(dynamic_shape_graph_build PRIVATE
      "${CUSTOM_OP_INCLUDE_DIR}"
      "${ASCEND_HOME_PATH}/include"
      "${ASCEND_HOME_PATH}/include/graph"
      "${ASCEND_HOME_PATH}/include/ge"
      "${ASCEND_HOME_PATH}/opp/built-in/op_proto/inc"
    )
    target_link_directories(dynamic_shape_graph_build PRIVATE "${ASCEND_HOME_PATH}/lib64")
    target_link_libraries(dynamic_shape_graph_build PRIVATE
      graph
      ge_compiler
      ascendcl
      graph_base
    )
  endif()

  set_target_properties(dynamic_shape_graph_build PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()

if(DYN_BUILD_MODEL_EXEC)
  add_executable(dynamic_shape_model_exec model_exec/main.cc)
  target_compile_options(dynamic_shape_model_exec PRIVATE ${COMMON_COMPILE_OPTIONS})
  target_compile_definitions(dynamic_shape_model_exec PRIVATE _GLIBCXX_USE_CXX11_ABI=0)

  find_library(ES_MATH_LIB NAMES es_math PATHS "${ASCEND_HOME_PATH}/lib64" NO_DEFAULT_PATH REQUIRED)
  find_library(GRAPH_LIB_M NAMES graph PATHS "${ASCEND_HOME_PATH}/lib64" NO_DEFAULT_PATH REQUIRED)
  find_library(GRAPH_BASE_LIB_M NAMES graph_base PATHS "${ASCEND_HOME_PATH}/lib64" NO_DEFAULT_PATH REQUIRED)
  find_library(C_SEC_LIB_M NAMES c_sec PATHS "${ASCEND_HOME_PATH}/lib64" NO_DEFAULT_PATH REQUIRED)
  find_library(GE_COMPILER_LIB NAMES ge_compiler PATHS "${ASCEND_HOME_PATH}/lib64" NO_DEFAULT_PATH REQUIRED)
  find_library(GE_RUNNER_V2_LIB NAMES ge_runner_v2 PATHS "${ASCEND_HOME_PATH}/lib64" NO_DEFAULT_PATH REQUIRED)
  find_library(ACL_RT_LIB_M NAMES acl_rt PATHS "${ASCEND_HOME_PATH}/lib64" NO_DEFAULT_PATH REQUIRED)
  find_library(ACL_MDL_LIB_M NAMES acl_mdl PATHS "${ASCEND_HOME_PATH}/lib64" NO_DEFAULT_PATH REQUIRED)

  if(ASCEND_HOME_PATH)
    target_include_directories(dynamic_shape_model_exec PRIVATE
      "${CUSTOM_OP_INCLUDE_DIR}"
      "${ASCEND_HOME_PATH}/include"
      "${ASCEND_HOME_PATH}/include/graph"
      "${ASCEND_HOME_PATH}/include/ge"
      "${ASCEND_HOME_PATH}/opp/built-in/op_proto/inc"
    )
    target_link_options(dynamic_shape_model_exec PRIVATE -Wl,--no-as-needed)
    target_link_libraries(dynamic_shape_model_exec PRIVATE
      ${GE_RUNNER_V2_LIB}
      ${GE_COMPILER_LIB}
      ${ACL_RT_LIB_M}
      ${ACL_MDL_LIB_M}
      ${GRAPH_LIB_M}
      ${GRAPH_BASE_LIB_M}
      ${C_SEC_LIB_M}
    )
  endif()

  set_target_properties(dynamic_shape_model_exec PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()
