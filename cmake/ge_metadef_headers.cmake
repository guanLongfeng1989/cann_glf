# ge_metadef_headers 封装 metadef_headers (外部 IMPORTED 或本地 INTERFACE)
# 并附加 GE 本地头文件路径，保证 GE 本地头文件通过 -I 优先于
# IMPORTED target 的 -isystem 被搜索，避免 auto_fuse 头文件冲突导致编译失败
include_guard(GLOBAL)

if(NOT TARGET ge_metadef_headers)
    add_library(ge_metadef_headers INTERFACE)
    target_link_libraries(ge_metadef_headers INTERFACE metadef_headers)
    target_include_directories(ge_metadef_headers INTERFACE
        $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}>
        $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}/graph>
        $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}/common>
        $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}/exe_graph>
        $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}/external>
        $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}/external/graph>
        $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}/external/exe_graph>
        $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}/external/op_common>
        $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}/graph/utils>
        $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}/register>
        $<BUILD_INTERFACE:${AIR_CODE_DIR}/inc>
        $<BUILD_INTERFACE:${GE_METADEF_DIR}>
        $<BUILD_INTERFACE:${GE_METADEF_DIR}/third_party/transformer>
        $<BUILD_INTERFACE:${GE_METADEF_DIR}/third_party/transformer/inc>
        $<BUILD_INTERFACE:${GE_METADEF_DIR}/third_party/transformer/src>
        $<BUILD_INTERFACE:${GE_METADEF_DIR}/exe_graph>
        $<BUILD_INTERFACE:${GE_METADEF_DIR}/graph>
        $<BUILD_INTERFACE:${GE_METADEF_DIR}/register>
        $<BUILD_INTERFACE:${GE_METADEF_DIR}/register/op_tiling>
    )
endif()
