backend_e2e_st_test(floordiv_test
    CODEGEN floordiv_backend_generate.cpp
    KERNEL_SRC
        floordiv_test_kernel.cpp
        floordiv_test_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC test_e2e_floordiv_expect_kernel.cpp)