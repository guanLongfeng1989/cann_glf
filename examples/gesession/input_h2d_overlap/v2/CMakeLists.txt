cmake_minimum_required(VERSION 3.16)

project(input_h2d_overlap_v2_sample)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_INSTALL_PATH $ENV{ASCEND_HOME_PATH})
else ()
    set(ASCEND_INSTALL_PATH "/usr/local/Ascend/cann")
endif ()
if (DEFINED ENV{ASCEND_OPP_PATH})
    set(ASCEND_OPP_PATH $ENV{ASCEND_OPP_PATH})
else ()
    set(ASCEND_OPP_PATH "${ASCEND_INSTALL_PATH}/opp")
endif ()
set(ASCEND_LIB_DIR ${ASCEND_INSTALL_PATH}/lib64)

add_compile_definitions(
        _GLIBCXX_USE_CXX11_ABI=0
        google=ascend_private
)

include_directories(${ASCEND_INSTALL_PATH})
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
set(CMAKE_PREFIX_PATH ${ASCEND_LIB_DIR} ${CMAKE_PREFIX_PATH})

list(APPEND CMAKE_MODULE_PATH "${ASCEND_INSTALL_PATH}/include/ge/cmake")
find_package(GenerateEsPackage REQUIRED)

if (NOT EXISTS "${ASCEND_OPP_PATH}/built-in/op_proto")
    message(FATAL_ERROR
            "OPP proto package is required to generate ES operator APIs. "
            "Set ASCEND_OPP_PATH to an OPP package that contains built-in/op_proto.")
endif ()

add_library(opgraph_all INTERFACE)
set_target_properties(opgraph_all PROPERTIES
        INTERFACE_LIBRARY_OUTPUT_DIRECTORY "${ASCEND_OPP_PATH}/built-in/op_proto"
)

add_es_library(
        ES_LINKABLE_AND_ALL_TARGET es_all
        OPP_PROTO_TARGET opgraph_all
        OUTPUT_PATH ${CMAKE_BINARY_DIR}/output
)

add_subdirectory("./src")
