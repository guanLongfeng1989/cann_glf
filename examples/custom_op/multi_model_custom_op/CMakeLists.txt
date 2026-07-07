cmake_minimum_required(VERSION 3.14)
project(multi_model_custom_op LANGUAGES CXX)

option(MULTI_MODEL_BUILD_CUSTOM_OP "Build libcust_opapi.so for GE (both variants)" ON)
option(MULTI_MODEL_BUILD_GRAPH_BUILD "Build graph_build exporter for ATC" ON)
option(MULTI_MODEL_BUILD_MODEL_EXEC "Build OM execution demo" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(COMMON_COMPILE_OPTIONS
  -Wall
  -Wextra
  -Wno-unused-parameter
)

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

set(VARIANT_A_CUSTOM_OP_DIR "${PROJECT_OUTPUT_DIR}/variant_a/op_graph/lib/${OPP_OS_TYPE}/${OPP_CPU_TYPE}")
set(VARIANT_A_INCLUDE_DIR "${PROJECT_OUTPUT_DIR}/variant_a/op_graph/include")
set(VARIANT_B_CUSTOM_OP_DIR "${PROJECT_OUTPUT_DIR}/variant_b/op_graph/lib/${OPP_OS_TYPE}/${OPP_CPU_TYPE}")
set(VARIANT_B_INCLUDE_DIR "${PROJECT_OUTPUT_DIR}/variant_b/op_graph/include")
file(MAKE_DIRECTORY "${VARIANT_A_CUSTOM_OP_DIR}")
file(MAKE_DIRECTORY "${VARIANT_A_INCLUDE_DIR}")
file(MAKE_DIRECTORY "${VARIANT_B_CUSTOM_OP_DIR}")
file(MAKE_DIRECTORY "${VARIANT_B_INCLUDE_DIR}")

set(KERNEL_SOURCE_ADD "${CMAKE_SOURCE_DIR}/ge/add_custom_kernel_add.cpp")
set(KERNEL_SOURCE_DOUBLE_ADD "${CMAKE_SOURCE_DIR}/ge/add_custom_kernel_double_add.cpp")
set(OP_PROTO_HEADER_SOURCE_FILE "${CMAKE_SOURCE_DIR}/ge/add_custom.h")

configure_file("${OP_PROTO_HEADER_SOURCE_FILE}" "${VARIANT_A_INCLUDE_DIR}/add_custom.h" COPYONLY)
configure_file("${OP_PROTO_HEADER_SOURCE_FILE}" "${VARIANT_B_INCLUDE_DIR}/add_custom.h" COPYONLY)
configure_file("${KERNEL_SOURCE_ADD}" "${VARIANT_A_CUSTOM_OP_DIR}/add_custom_kernel_add.cpp" COPYONLY)
configure_file("${KERNEL_SOURCE_DOUBLE_ADD}" "${VARIANT_B_CUSTOM_OP_DIR}/add_custom_kernel_double_add.cpp" COPYONLY)

set(ASCEND_HOME_PATH_OVERRIDE "" CACHE PATH "Optional ASCEND_HOME_PATH override")
if(ASCEND_HOME_PATH_OVERRIDE)
  set(ASCEND_HOME_PATH "${ASCEND_HOME_PATH_OVERRIDE}")
else()
  set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
endif()

if(ASCEND_HOME_PATH)
  message(STATUS "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}")
else()
  message(WARNING "ASCEND_HOME_PATH is empty. Configure succeeds, but compilation requires a valid CANN toolkit path.")
endif()

set(CUSTOM_OP_SOURCES
  ge/custom_op.cpp
  ge/utils/compile_utils.cpp
  ge/utils/kernel_binary_map_utils.cpp
)

set(CUSTOM_OP_LINK_LIBS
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

if(MULTI_MODEL_BUILD_CUSTOM_OP)
  # Variant A: z = x + y
  add_library(cust_opapi_add SHARED ${CUSTOM_OP_SOURCES})
  target_compile_options(cust_opapi_add PRIVATE ${COMMON_COMPILE_OPTIONS})
  target_compile_definitions(cust_opapi_add PRIVATE
    _GLIBCXX_USE_CXX11_ABI=0
    KERNEL_SOURCE_FILENAME="add_custom_kernel_add.cpp"
  )
  if(ASCEND_HOME_PATH)
    target_include_directories(cust_opapi_add PRIVATE
      "${ASCEND_HOME_PATH}/include"
      "${ASCEND_HOME_PATH}/include/graph"
      "${ASCEND_HOME_PATH}/include/register"
      "${ASCEND_HOME_PATH}/include/external"
    )
    target_link_directories(cust_opapi_add PRIVATE "${ASCEND_HOME_PATH}/lib64")
    target_link_libraries(cust_opapi_add PRIVATE ${CUSTOM_OP_LINK_LIBS})
  endif()
  set_target_properties(cust_opapi_add PROPERTIES
    OUTPUT_NAME "cust_opapi"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/variant_a_lib"
  )
  add_custom_command(TARGET cust_opapi_add POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
      "$<TARGET_FILE:cust_opapi_add>"
      "${VARIANT_A_CUSTOM_OP_DIR}/$<TARGET_FILE_NAME:cust_opapi_add>"
    COMMENT "Copying variant A library to OPP directory"
  )

  # Variant B: z = (x + y) + (x + y)
  add_library(cust_opapi_double_add SHARED ${CUSTOM_OP_SOURCES})
  target_compile_options(cust_opapi_double_add PRIVATE ${COMMON_COMPILE_OPTIONS})
  target_compile_definitions(cust_opapi_double_add PRIVATE
    _GLIBCXX_USE_CXX11_ABI=0
    KERNEL_SOURCE_FILENAME="add_custom_kernel_double_add.cpp"
  )
  if(ASCEND_HOME_PATH)
    target_include_directories(cust_opapi_double_add PRIVATE
      "${ASCEND_HOME_PATH}/include"
      "${ASCEND_HOME_PATH}/include/graph"
      "${ASCEND_HOME_PATH}/include/register"
      "${ASCEND_HOME_PATH}/include/external"
    )
    target_link_directories(cust_opapi_double_add PRIVATE "${ASCEND_HOME_PATH}/lib64")
    target_link_libraries(cust_opapi_double_add PRIVATE ${CUSTOM_OP_LINK_LIBS})
  endif()
  set_target_properties(cust_opapi_double_add PROPERTIES
    OUTPUT_NAME "cust_opapi"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/variant_b_lib"
  )
  add_custom_command(TARGET cust_opapi_double_add POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
      "$<TARGET_FILE:cust_opapi_double_add>"
      "${VARIANT_B_CUSTOM_OP_DIR}/$<TARGET_FILE_NAME:cust_opapi_double_add>"
    COMMENT "Copying variant B library to OPP directory"
  )
endif()

if(MULTI_MODEL_BUILD_GRAPH_BUILD)
  add_executable(multi_model_graph_build
    graph_build/main.cc
  )
  target_compile_options(multi_model_graph_build PRIVATE ${COMMON_COMPILE_OPTIONS})
  target_compile_definitions(multi_model_graph_build PRIVATE
    _GLIBCXX_USE_CXX11_ABI=0
  )
  if(ASCEND_HOME_PATH)
    target_include_directories(multi_model_graph_build PRIVATE
      "${VARIANT_A_INCLUDE_DIR}"
      "${ASCEND_HOME_PATH}/include"
      "${ASCEND_HOME_PATH}/include/graph"
      "${ASCEND_HOME_PATH}/include/ge"
      "${ASCEND_HOME_PATH}/opp/built-in/op_proto/inc"
    )
    target_link_directories(multi_model_graph_build PRIVATE "${ASCEND_HOME_PATH}/lib64")
    target_link_libraries(multi_model_graph_build PRIVATE
      graph
      ge_compiler
      ascendcl
      graph_base
    )
  endif()
  set_target_properties(multi_model_graph_build PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()

if(MULTI_MODEL_BUILD_MODEL_EXEC)
  add_executable(multi_model_exec
    model_exec/main.cc
  )
  target_compile_options(multi_model_exec PRIVATE ${COMMON_COMPILE_OPTIONS})
  target_compile_definitions(multi_model_exec PRIVATE _GLIBCXX_USE_CXX11_ABI=0)
  if(ASCEND_HOME_PATH)
    target_include_directories(multi_model_exec PRIVATE
      "${ASCEND_HOME_PATH}/include"
    )
    target_link_directories(multi_model_exec PRIVATE "${ASCEND_HOME_PATH}/lib64")
    target_link_libraries(multi_model_exec PRIVATE
      ascendcl
    )
  endif()
  set_target_properties(multi_model_exec PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()
