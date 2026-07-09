if (NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../out")
endif ()

if (DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else ()
    set(ASCEND_PATH "/usr/local/Ascend/cann")
endif ()

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" SYSTEM_PROCESSOR_LOWER)
if (SYSTEM_PROCESSOR_LOWER MATCHES "aarch64|arm64")
    set(ASCEND_ARCH "aarch64-linux")
else ()
    set(ASCEND_ARCH "x86_64-linux")
endif ()

include_directories(
        ${ASCEND_PATH}/include
        ${ASCEND_PATH}/${ASCEND_ARCH}/include
)

set(ASCEND_LIB_DIR "${ASCEND_PATH}/lib64")
find_library(ACL_RT NAMES acl_rt PATHS "${ASCEND_LIB_DIR}" REQUIRED NO_DEFAULT_PATH)
find_library(GRAPH NAMES graph PATHS "${ASCEND_LIB_DIR}" REQUIRED NO_DEFAULT_PATH)
find_library(GRAPH_BASE NAMES graph_base PATHS "${ASCEND_LIB_DIR}" REQUIRED NO_DEFAULT_PATH)
find_library(GE_RUNNER_V2 NAMES ge_runner_v2 PATHS "${ASCEND_LIB_DIR}" REQUIRED NO_DEFAULT_PATH)
find_library(C_SEC NAMES c_sec PATHS "${ASCEND_LIB_DIR}" REQUIRED NO_DEFAULT_PATH)

set(V2_COMMON_SRC h2d_overlap_v2_common.cpp)
set(V2_COMMON_LIBS ${ACL_RT} ${GRAPH} ${GRAPH_BASE} ${GE_RUNNER_V2} es_all ${C_SEC})

add_executable(input_h2d_overlap_rungraph rungraph_sample.cpp ${V2_COMMON_SRC})
target_link_options(input_h2d_overlap_rungraph PRIVATE -Wl,--no-as-needed)
target_link_libraries(input_h2d_overlap_rungraph ${V2_COMMON_LIBS})

add_executable(input_h2d_overlap_rungraph_async rungraph_async_sample.cpp ${V2_COMMON_SRC})
target_link_options(input_h2d_overlap_rungraph_async PRIVATE -Wl,--no-as-needed)
target_link_libraries(input_h2d_overlap_rungraph_async ${V2_COMMON_LIBS})

add_executable(input_h2d_overlap_rungraph_async_pipeline
        rungraph_async_pipeline_sample.cpp
        ${V2_COMMON_SRC})
target_link_options(input_h2d_overlap_rungraph_async_pipeline PRIVATE -Wl,--no-as-needed)
target_link_libraries(input_h2d_overlap_rungraph_async_pipeline ${V2_COMMON_LIBS})

add_executable(input_h2d_overlap_rungraph_with_stream_async
        rungraph_with_stream_async_sample.cpp
        ${V2_COMMON_SRC})
target_link_options(input_h2d_overlap_rungraph_with_stream_async PRIVATE -Wl,--no-as-needed)
target_link_libraries(input_h2d_overlap_rungraph_with_stream_async ${V2_COMMON_LIBS})
