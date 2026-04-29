#!/bin/bash

# 自动编译Pass的函数
compile_pass() {
    echo "  Pass未编译，开始自动编译..."
    echo "  预计时间：约10分钟"
    echo ""
    
    # 创建build目录
    cd ..
    if [ ! -d build ]; then
        mkdir -p build
    fi
    cd build
    
    # 执行cmake
    echo "  【执行cmake】"
    cmake .. > /dev/null 2>&1
    if [ $? -ne 0 ]; then
        echo "  ✗ cmake失败"
        cd ../data
        return 1
    fi
    echo "  ✓ cmake成功"
    
    # 执行make
    echo "  【执行make】"
    make -j8 > /dev/null 2>&1
    if [ $? -ne 0 ]; then
        echo "  ✗ make失败"
        cd ../data
        return 1
    fi
    echo "  ✓ make成功"
    
    # 执行make install
    echo "  【执行make install】"
    make install > /dev/null 2>&1
    if [ $? -ne 0 ]; then
        echo "  ✗ make install失败"
        cd ../data
        return 1
    fi
    echo "  ✓ make install成功"
    
    # 检查编译产物
    if [ ! -f libbatch_matmul_flatten_pass.so ]; then
        echo "  ✗ libbatch_matmul_flatten_pass.so未生成"
        cd ../data
        return 1
    fi
    
    if [ ! -f es_output/lib64/libes_all.so ]; then
        echo "  ✗ libes_all.so未生成"
        cd ../data
        return 1
    fi
    
    echo "  ✓ Pass编译完成"
    echo "  ✓ libbatch_matmul_flatten_pass.so已生成"
    echo "  ✓ libes_all.so已生成"
    echo ""
    
    cd ../data
    return 0
}

echo "========================================"
echo "BatchMatMul融合Pass快速验证"
echo "========================================"
echo ""

# 检查Pass是否已编译（步骤0a）
echo "========================================"
echo "步骤0：检查Pass编译状态"
echo "========================================"
echo ""

if [ ! -d ../build ]; then
    compile_pass
    if [ $? -ne 0 ]; then
        echo ""
        echo "  ✗✗✗✗✗✗ Pass自动编译失败"
        echo ""
        echo "  请手动编译Pass："
        echo "    cd cpp && mkdir -p build && cd build"
        echo "    cmake .. && make -j8 && make install"
        echo ""
        exit 1
    fi
elif [ ! -f ../build/es_output/lib64/libes_all.so ]; then
    echo "  build目录存在但libes_all.so缺失"
    compile_pass
    if [ $? -ne 0 ]; then
        echo ""
        echo "  ✗✗✗✗✗✗ Pass自动编译失败"
        echo ""
        echo "  请手动编译Pass："
        echo "    cd cpp && cd build"
        echo "    cmake .. && make -j8 && make install"
        echo ""
        exit 1
    fi
else
    echo "  ✓ build目录存在"
    echo "  ✓ libes_all.so存在"
    echo "  ✓ Pass已编译，可以继续验证"
    echo ""
fi

# 设置LD_LIBRARY_PATH（依赖libes_all.so）
export LD_LIBRARY_PATH=/mnt/workspace/gitCode/cann/ge/examples/fusion_pass/pattern_base_pass/7_batch_matmul_flattern_pass/cpp/build/es_output/lib64:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/home/developer/Ascend/cann-9.0.0/aarch64-linux/lib64:$LD_LIBRARY_PATH

# 默认参数
BATCH=${1:-32}
M=${2:-64}
K=${3:-512}
N=${4:-256}
TEST_ROUNDS=${5:-3}

echo "【测试配置】"
echo "  Shape: batch=$BATCH, m=$M, k=$K, n=$N"
echo "  batch×m=$((BATCH * M))"
echo "  测试轮数: $TEST_ROUNDS轮"
echo "  每轮执行: 预热50次 + 测试1000次"
echo ""
echo "【重要提示】"
echo "  ⚠️ 性能波动极大（30%~33%），无法保证收益"
echo "  ⚠️ 建议多次测试，观察波动范围"
echo "  ⚠️ 结果仅供参考，不可作为可靠依据"
echo ""

# 检查并编译benchmark_model（步骤0b）
echo "========================================"
echo "步骤0b：检查并编译benchmark_model"
echo "========================================"

if [ ! -f benchmark_model ]; then
    echo "  benchmark_model不存在，开始编译..."
    ASCEND_DIR=/home/developer/Ascend/cann-9.0.0/aarch64-linux
    g++ -O3 benchmark_model.cpp -o benchmark_model \
      -I${ASCEND_DIR}/include \
      -L${ASCEND_DIR}/lib64 \
      -lascendcl \
      -Wl,-rpath=${ASCEND_DIR}/lib64
    
    if [ -f benchmark_model ]; then
        echo "  ✓ benchmark_model编译成功"
        ls -lh benchmark_model
    else
        echo "  ✗ benchmark_model编译失败"
        exit 1
    fi
else
    echo "  ✓ benchmark_model已存在"
fi
echo ""

# 生成ONNX模型
echo "========================================"
echo "步骤1：生成ONNX模型"
echo "========================================"

python3 << PYTHON
from onnx import helper, TensorProto
import onnx

batch=$BATCH; m=$M; k=$K; n=$N
x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [batch, m, k])
w = helper.make_tensor_value_info('w', TensorProto.FLOAT, [k, n])
y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [batch, m, n])

matmul_node = helper.make_node('MatMul', inputs=['x', 'w'], outputs=['y'], name='batch_matmul')
graph = helper.make_graph([matmul_node], 'BatchMatMulModel', [x, w], [y])
model = helper.make_model(graph, producer_name='quick_verify')
model.opset_import[0].version = 11

onnx.checker.check_model(model)
onnx.save(model, 'model.onnx')
print(f"✓ ONNX模型已生成: x=[{batch},{m},{k}], w=[{k},{n}], y=[{batch},{m},{n}]")
print(f"  总计算量: {batch * m * k * n * 2 / 1e9:.2f} GFLOPs")
PYTHON

# 检查ONNX模型是否生成
if [ ! -f model.onnx ]; then
    echo "  ✗ ONNX模型生成失败"
    exit 1
fi
echo ""

echo "========================================"
echo "步骤2：编译OM模型"
echo "========================================"

rm -f *.om

echo "  禁用融合..."
export DUMP_GE_GRAPH=1
export BATCH_MATMUL_FUSION_ENABLE=0
atc --model=model.onnx --framework=5 --output=model_no_fusion --soc_version=Ascend910B3 2>&1 | grep -E "success|fail|Error" | tail -3

# 检查OM模型是否生成
if [ ! -f model_no_fusion.om ]; then
    echo "  ✗ 禁用融合OM模型编译失败"
    echo "  请检查ATC日志"
    exit 1
fi
echo "  ✓ model_no_fusion.om已生成"

echo ""
echo "  启用融合..."
export BATCH_MATMUL_FUSION_ENABLE=1
atc --model=model.onnx --framework=5 --output=model_with_fusion --soc_version=Ascend910B3 2>&1 | grep -E "success|fail|Error|Created node" | tail -5

# 检查OM模型是否生成
if [ ! -f model_with_fusion.om ]; then
    echo "  ✗ 启用融合OM模型编译失败"
    echo "  请检查ATC日志"
    exit 1
fi
echo "  ✓ model_with_fusion.om已生成"

echo ""
echo "========================================"
echo "步骤3：运行性能测试（$TEST_ROUNDS轮）"
echo "========================================"
echo ""

results_file="/tmp/quick_verify_results.txt"
echo "" > $results_file

for round in $(seq 1 $TEST_ROUNDS); do
    echo "【第${round}轮测试】"
    
    rm -rf profiling_result
    msprof --output=profiling_result ./benchmark_model > /dev/null 2>&1
    
    csv_file=$(find profiling_result -name "op_summary_*.csv" | head -1)
    
    if [ -f "$csv_file" ]; then
        batch_matmul=$(awk -F',' 'NR>1 && $2=="1" && $6=="BatchMatMulV2" {sum+=$10} END {print sum}' "$csv_file")
        matmul=$(awk -F',' 'NR>1 && $2=="2" && $6=="MatMulV2" {sum+=$10} END {print sum}' "$csv_file")
        
        if [ -n "$batch_matmul" ] && [ -n "$matmul" ]; then
            python3 << PYTHON
bm=$batch_matmul; m=$matmul; round=$round
speedup = (bm - m) / bm * 100
print(f"  ✓ BatchMatMulV2={bm:.2f}us")
print(f"  ✓ MatMulV2={m:.2f}us")
print(f"  ✓ 性能差异={speedup:+.2f}%")

with open('/tmp/quick_verify_results.txt', 'a') as f:
    f.write(f"{round}:{bm:.2f}:{m:.2f}:{speedup:.2f}\n")
PYTHON
        else
            echo "  ✗ 数据解析失败"
        fi
    else
        echo "  ✗ profiling数据未生成"
    fi
    
    rm -rf profiling_result
    echo ""
done

echo "========================================"
echo "步骤4：性能对比总结"
echo "========================================"
echo ""

if [ -f "$results_file" ]; then
    python3 << PYTHON
import numpy as np

# 读取结果
results = []
with open('/tmp/quick_verify_results.txt', 'r') as f:
    for line in f:
        parts = line.strip().split(':')
        if len(parts) >= 4:
            results.append({
                'round': int(parts[0]),
                'bm': float(parts[1]),
                'matmul': float(parts[2]),
                'speedup': float(parts[3])
            })

if len(results) > 0:
    print("【完整对比表】")
    print()
    print("| 轮次 | BatchMatMulV2 | MatMulV2 | 性能差异 |")
    print("|------|---------------|--------|---------|")
    
    for r in results:
        print(f"| 第{r['round']}轮 | {r['bm']:.2f}us | {r['matmul']:.2f}us | **{r['speedup']:+.2f}%** |")
    
    print()
    
    # 统计分析
    speedups = [r['speedup'] for r in results]
    avg = np.mean(speedups)
    std = np.std(speedups)
    min_s = np.min(speedups)
    max_s = np.max(speedups)
    range_s = max_s - min_s
    
    print("【统计分析】")
    print(f"  平均性能差异: {avg:+.2f}%")
    print(f"  标准差: {std:.2f}%")
    print(f"  波动范围: {min_s:+.2f}% ~ {max_s:+.2f}%（相差{range_s:.2f}%）")
    print()
    
    # 趋势判断
    all_positive = all([s > 0 for s in speedups])
    all_negative = all([s < 0 for s in speedups])
    
    if all_positive:
        print("  趋势: 一致（全正收益）✓")
        print("  建议: 可考虑启用Pass")
    elif all_negative:
        print("  趨势: 一致（全负收益）✓")
        print("  建议: 不推荐启用Pass")
    else:
        positive_count = sum([1 for s in speedups if s > 0])
        negative_count = sum([1 for s in speedups if s < 0])
        print(f"  趋势: 不一致（{positive_count}轮正收益，{negative_count}轮负收益）✗")
        print(f"  建议: 波动极大，不推荐启用Pass")
    
    print()
    
    # 波动警告
    if range_s > 20:
        print("  ⚠️⚠️⚠️⚠️⚠️⚠️⚠️⚠️⚠️ **波动极大（>20%）**")
        print("  ⚠️ 性能结果不可靠，仅供参考")
        print("  ⚠️ 建议增加测试轮数（如10轮）观察波动")
    elif range_s > 10:
        print("  ⚠️⚠️⚠️⚠️⚠️ **波动较大（>10%）**")
        print("  ⚠️ 性能结果不稳定，需谨慎判断")
    else:
        print("  ✓ 波动较小（<10%）")
        print("  ✓ 性能结果相对稳定")
PYTHON
fi

rm -f /tmp/quick_verify_results.txt

echo ""
echo "========================================"
echo "步骤5：清理中间文件"
echo "========================================"
echo ""

# 清理ONNX和OM模型
rm -f *.om *.onnx
echo "  ✓ ONNX和OM模型已清理"

# 清理dump图文件
rm -f *.pbtxt *.txt
echo "  ✓ dump图文件已清理"

# 清理其他临时文件
rm -f *.json
echo "  ✓ 其他临时文件已清理"

# 清理profiling结果
rm -rf profiling_result dump_no_fusion
echo "  ✓ profiling结果已清理"

# 清理benchmark_model（可选，下次验证可重新编译）
rm -f benchmark_model
echo "  ✓ benchmark_model已清理"

# 保留build目录（编译时间长，建议保留）
echo ""
echo "  说明："
echo "    - build目录已保留（编译Pass约10分钟）"
echo "    - 下次验证可直接运行，无需重新编译"
echo "    - 如需清理build目录：rm -rf ../build"
echo ""
echo "✓✓✓✓✓ 所有中间文件已一键式清理"
echo "✓ 项目已精简，仅保留必要文件"
echo "✓ build目录已保留，下次验证可直接运行"

