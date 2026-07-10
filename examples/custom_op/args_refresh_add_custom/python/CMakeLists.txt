cmake_minimum_required(VERSION 3.14)
project(args_refresh_add_python_custom LANGUAGES CXX)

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
set(CPP_GE_UTILS_DIR "${CMAKE_SOURCE_DIR}/../cpp/ge/utils")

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

add_library(add_python_custom_kernel_loader SHARED
  ge/kernel_loader.cpp
  "${CPP_GE_UTILS_DIR}/rtc_kernel_loader.cpp"
)
target_compile_options(add_python_custom_kernel_loader PRIVATE ${COMMON_COMPILE_OPTIONS})
target_compile_definitions(add_python_custom_kernel_loader PRIVATE _GLIBCXX_USE_CXX11_ABI=0)
target_include_directories(add_python_custom_kernel_loader PRIVATE
  "${CPP_GE_UTILS_DIR}"
)

if(ASCEND_HOME_PATH)
  target_include_directories(add_python_custom_kernel_loader PRIVATE
    "${ASCEND_HOME_PATH}/include"
    "${ASCEND_HOME_PATH}/include/external"
  )
  target_link_directories(add_python_custom_kernel_loader PRIVATE "${ASCEND_HOME_PATH}/lib64")
  target_link_libraries(add_python_custom_kernel_loader PRIVATE
    ascendcl
    acl_rtc
    acl_rt
    pthread
    dl
  )
endif()

set_target_properties(add_python_custom_kernel_loader PROPERTIES
  OUTPUT_NAME "add_python_custom_kernel_loader"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

add_executable(args_refresh_add_python_custom_session_run
  session_run/main.cc
)
target_compile_options(args_refresh_add_python_custom_session_run PRIVATE ${COMMON_COMPILE_OPTIONS})
target_compile_definitions(args_refresh_add_python_custom_session_run PRIVATE _GLIBCXX_USE_CXX11_ABI=0)

if(ASCEND_HOME_PATH)
  target_include_directories(args_refresh_add_python_custom_session_run PRIVATE
    "${CMAKE_SOURCE_DIR}/ge"
    "${ASCEND_HOME_PATH}/include"
    "${ASCEND_HOME_PATH}/include/graph"
    "${ASCEND_HOME_PATH}/include/ge"
    "${ASCEND_HOME_PATH}/include/register"
    "${ASCEND_HOME_PATH}/include/external"
    "${ASCEND_HOME_PATH}/opp/built-in/op_proto/inc"
  )
  target_link_directories(args_refresh_add_python_custom_session_run PRIVATE "${ASCEND_HOME_PATH}/lib64")
  target_link_libraries(args_refresh_add_python_custom_session_run PRIVATE
    graph
    ge_runner
    ge_compiler
    ascendcl
    graph_base
    opp_registry
    register
    ge_common
    pthread
    dl
  )
endif()

set_target_properties(args_refresh_add_python_custom_session_run PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
