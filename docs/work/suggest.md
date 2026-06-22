# CSV列索引硬编码风险
- 设计文档： 列索引硬编码（Op Name(4)、Task Type(8)等）
- 风险： msprof 版本升级可能导致列顺序变化
- 建议： 改为动态列名查找：
int op_name_col = FindColumnIndex(header, "Op Name");
if (op_name_col < 0) { return FAILED; }

# 数据有效性校验缺失
- 缺失校验：
    - task_duration 是否为合理值（负数？超大值？）
    - block_num 是否为合理值（0？超大值？）
    - stream_id 是否有效
- 建议： 补充数据有效性校验章节，说明异常值处理策略

# NodeCost 与 OperatorProfile 字段映射不清晰
- NodeCost 结构：
compute_cycles, memory_usage, bandwidth_usage, 
execution_time, cube_block_num, vec_block_num
- OperatorProfile 结构：
task_duration, block_num, mix_block_num, 
aiv_cores, aic_cores, stream_id
- 缺失： 未说明如何将 OperatorProfile 映射到 NodeCost
- 建议： 不需要使用OperatorProfile，直接使用nodecost即可：
NodeCost cost;
cost.execution_time = profile.task_duration;
cost.cube_block_num = profile.aic_cores;
cost.vec_block_num = profile.aiv_cores

# 不要在bypath阶段处理，在adapt阶段处理即可