backend_e2e_st_test(gelu_bf16_test
    CODEGEN gelu_bf16_backend_generate.cpp
    KERNEL_SRC
        gelu_bf16_test_kernel.cpp
        gelu_bf16_test_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC test_e2e_gelu_bf16_expect_kernel.cpp)