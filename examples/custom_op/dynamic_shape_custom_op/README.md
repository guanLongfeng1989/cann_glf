# Dynamic Shape Custom Op Example

Demonstrates a compilable custom operator (`AddCustom`) that supports dynamic shapes. The graph is compiled once with dynamic shape `[-1, -1]`, then executed multiple times with different concrete shapes via GeSession online execution.

## Key Concepts

- **CompilableOp**: Custom op with JIT kernel compilation via `aclrtc` (AscendC RTC)
- **Dynamic shape kernel**: Kernel accepts `totalLength` as a runtime parameter instead of compile-time constants
- **Online execution**: `GeSession::CompileGraph` + `RunGraphWithStreamAsync` with different shapes per call
- **RT2.0 execution path**: Dynamic shape models automatically use the RT2.0 runtime (Lowering → ExecuteGraph → SequentialExecutor)

## Directory Structure

```
dynamic_shape_custom_op/
├── CMakeLists.txt
├── README.md
├── run.sh
├── ge/
│   ├── add_custom.h              # Op registration (REG_OP)
│   ├── add_custom_kernel.cpp     # AscendC kernel (dynamic totalLength parameter)
│   ├── custom_op.cpp             # CompilableOp + PortableOp + ShapeInferOp
│   └── utils/
│       ├── compile_utils.cpp     # RTC compile helpers
│       └── kernel_binary_map_utils.cpp  # Binary serialization
├── graph_build/
│   └── main.cc                   # Build dynamic shape graph (for reference)
└── model_exec/
    └── main.cc                   # GeSession: compile + execute with different shapes
```

## Graph Structure

```
data_x (dynamic [-1,-1]) ──┐
                            ├─ AddCustom ── output
data_y (dynamic [-1,-1]) ──┘
```

## Kernel Design

The kernel accepts `totalLength` as a runtime parameter, enabling it to handle any input size:

```cpp
extern "C" __global__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength)
{
    KernelAdd op;
    op.Init(x, y, z, totalLength);  // totalLength / GetBlockNum() per core
    op.Process();
}
```

The host code computes `totalLength` from `input_x->GetSize()` at runtime and passes it via kernel args.

## Pipeline

1. **Build**: Compile `libcust_opapi.so` and `dynamic_shape_model_exec`
2. **Model Exec**: `GeSession::CompileGraph` (compiles dynamic shape graph, JIT compiles custom op kernel) → execute with shapes `[8,1024]`, `[4,2048]`, `[16,512]` → verify outputs

## Usage

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash run.sh
```

## Expected Output

```
[INFO] ========== Dynamic Shape Custom Op (GeSession) ==========
[INFO] Dynamic shape graph compiled successfully
[INFO] --- Execution 1: shape [8, 1024] ---
[INFO]   shape=[8,1024], elements=8192, output[0]=3 (expected 3) PASS
[INFO] --- Execution 2: shape [4, 2048] ---
[INFO]   shape=[4,2048], elements=8192, output[0]=7 (expected 7) PASS
[INFO] --- Execution 3: shape [16, 512] ---
[INFO]   shape=[16,512], elements=8192, output[0]=11 (expected 11) PASS
[INFO] SUCCESS: All executions with different dynamic shapes passed!
```

## Debug Logging

Use environment variables to enable GE debug logging:

```bash
ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=0 bash run.sh
```

Key log entries to look for:
- `ConvertComputeGraphToExecuteGraph` — RT2.0 Lowering from ComputeGraph to ExecuteGraph
- `ModelV2ExecutorBuilder::Build` — RT2.0 executor construction
- `PrintDynamicType: current execute mode is dynamic input` — confirms dynamic shape execution path
