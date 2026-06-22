# 背景
aclblas和aclop废弃，使用aclnn接口替代。需要GE提供example。
根据tests/aclnn_muls_debug的示例和docs/superpowers/specs/2026-05-19-aclblas-composite-op-replacement-discussion.md示例。示例位置和内容大概为：
examples
    acl
        4_sample_aclblas_gemm
        5_sample_aclop_gemm
        6_sample_aclnn_gemm

# 目标1
完成三个用例设计和实现

# 目标2
每个用例的格式和形式参考example/acl目录下的其他用例

# 目标3
用例的实现代码参考tests/aclnn_muls_debug

# 目标4
三个用例采用同样的输入，你需要校验他们的执行结果，精度应该一致