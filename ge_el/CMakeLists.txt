
add_library(ge_el SHARED ge_el.cc)

target_link_libraries(ge_el PRIVATE
    intf_pub
)