#!/usr/bin/env python3
"""
批量添加清理 frames 代码到 TEST_F 函数开头
"""
import os
import re
import sys

cleanup_code = "  while (bg::ValueHolder::PopGraphFrame() != nullptr) {}\n"

def process_file(filepath):
    """处理单个文件，为每个 TEST_F 函数添加清理代码"""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 匹配 TEST_F 函数的开始：TEST_F(TestClass, TestName) {
    pattern = r'(TEST_F\s*\(\s*\w+\s*,\s*\w+\s*\)\s*\{)\n'
    
    def add_cleanup(match):
        test_f_line = match.group(1)
        # 检查下一行是否已经有 PopGraphFrame
        next_line_pos = match.end()
        next_line = content[next_line_pos:next_line_pos + 100]
        if 'PopGraphFrame' in next_line:
            return match.group(0)  # 已有清理代码，不添加
        return test_f_line + '\n' + cleanup_code
    
    new_content = re.sub(pattern, add_cleanup, content)
    
    if new_content != content:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(new_content)
        return True
    return False

# 定义文件列表
file_list = [
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\aipp_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\builtin_subscribers_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\allocator_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\cann_profiler_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\ai_core\aicore_node_converter_stest.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\ai_core\aicore_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\ai_core\ai_kernel_launch_stest.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\ai_core\dsacore\dsacore_kernel_launch_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\ai_core\ffts_plus\ffts_aicore_kernel_stest.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\ai_core\ffts_plus\ffts_plus_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\ai_core\ffts_plus\ffts_subgraph_converter_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\ai_core\ffts_plus\mix_l2_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\ai_core\dsacore\dsacore_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\ai_core\op_def_aicore_unittest.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\autofuse_node_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\assign_weight_mem_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\constplaceholder_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\copy_flow_launch_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\ctrl_ops_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\custom_ops\test_custom_ops.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\dvpp\dvpp_lowering_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\executor_e2e_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\gelocal_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\get_tensor_kernel_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\graceful_exit_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\hccl_dump_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\lowering_compatible_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\lowering_known_shape_graph_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\multi_stream_e2e_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\multi_thread_executor_e2e_systemtest.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\network_lstmp_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\node_with_infer_rule_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\placed_lowering_result_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\priority_execution_systemtest.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\rt_session_e2e_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\so_in_om_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\stars_launch_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\static_compiled_graph_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\stream_executor_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\support_overflow_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\tiling_cache_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\trust_output_tensor_system_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\zero_copy_system_test.cc",
    # aicpu_ops 额外文件
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\aicpu_ops\split_to_sequence_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\aicpu_ops\sequence_length_op_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\aicpu_ops\sequence_insert_op_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\aicpu_ops\sequence_erase_op_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\aicpu_ops\sequence_empty_op_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\aicpu_ops\sequence_construct_op_test.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\aicpu_ops\ffts_plus\aicpu_ffts_args_test.cc",
    # ai_core 额外文件
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\ai_core\ffts_plus\ffts_tiling_legacy_stest.cc",
    r"D:\gitCode\ge\tests\ge\st\testcase\fast_runtime_v2\ai_core\aicore_exe_graph_check.cc",
]

modified_count = 0
total_tests_count = 0

for filepath in file_list:
    if not os.path.exists(filepath):
        print(f"文件不存在: {filepath}")
        continue
    
    if process_file(filepath):
        modified_count += 1
        # 统计 TEST_F 数量
        with open(filepath, 'r', encoding='utf-8') as f:
            test_count = len(re.findall(r'TEST_F\s*\(', f.read()))
        total_tests_count += test_count
        print(f"已处理: {filepath} ({test_count} 个TEST_F)")
    else:
        print(f"跳过（无需修改或已有清理代码）: {filepath}")

print(f"\n修改摘要:")
print(f"- 处理文件数: {modified_count}")
print(f"- 总 TEST_F 数: {total_tests_count}")