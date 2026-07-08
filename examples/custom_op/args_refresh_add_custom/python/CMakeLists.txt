cmake_minimum_required(VERSION 3.14)
find_package(ASC QUIET)
if(ASC_FOUND)
  project(args_refresh_add_python_custom LANGUAGES ASC CXX)
else()
  project(args_refresh_add_python_custom LANGUAGES CXX)
  message(WARNING "ASC CMake package is not found. Configure succeeds, but building the reused Ascend C kernel "
                  "requires a valid CANN toolkit path.")
endif()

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

if(ASC_FOUND)
  get_filename_component(KERNEL_SOURCE_FILE "${CMAKE_SOURCE_DIR}/../cpp/add_custom_kernel/add_custom.asc" ABSOLUTE)
  set(KERNEL_OBJECT_FILE "${CMAKE_BINARY_DIR}/add_custom.o")

  add_library(add_python_custom_kernel OBJECT
    "${KERNEL_SOURCE_FILE}"
  )
  target_compile_options(add_python_custom_kernel PRIVATE $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>)
  if(ASCEND_HOME_PATH)
    target_include_directories(add_python_custom_kernel PRIVATE
      "${ASCEND_HOME_PATH}/include"
      "${ASCEND_HOME_PATH}/include/experiment"
      "${ASCEND_HOME_PATH}/include/experiment/platform"
      "${ASCEND_HOME_PATH}/include/experiment/runtime"
    )
  endif()

  add_custom_command(
    OUTPUT "${KERNEL_OBJECT_FILE}"
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_OBJECTS:add_python_custom_kernel> "${KERNEL_OBJECT_FILE}"
    DEPENDS add_python_custom_kernel
    COMMAND_EXPAND_LISTS
  )
  add_custom_target(add_python_custom_kernel_binary ALL DEPENDS "${KERNEL_OBJECT_FILE}")
endif()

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
    register
    ge_common
    pthread
    dl
  )
endif()

set_target_properties(args_refresh_add_python_custom_session_run PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
