# Offline Dynamic Shape Custom Op Example

Demonstrates a compilable custom operator (`AddCustom`) with dynamic shape support, using offline compilation (AIR → ATC → OM) and offline loading/execution via ACL APIs.

## Key Concepts

- **CompilableOp**: Custom op with JIT kernel compilation via `aclrtc` (AscendC RTC)
- **Dynamic shape kernel**: Kernel accepts `totalLength` as a runtime parameter
- **Offline compilation**: Graph → AIR → ATC → OM, then load OM at runtime
- **ACL offline execution**: `aclmdlLoadFromFile` + `aclmdlSetInputDynamicDims` + `aclmdlExecute`
- **RT2.0 execution**: Dynamic shape OM models are automatically executed via RT2.0 runtime

## Directory Structure

```
offline_dynamic_custom_op/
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
│   └── main.cc                   # Build dynamic shape graph → AIR
└── model_exec/
    └── main.cc                   # Load OM via ACL → execute with different shapes
```

## Pipeline

1. **Build**: Compile `libcust_opapi.so`, `offline_dynamic_graph_build`, `offline_dynamic_model_exec`
2. **Graph Build**: Construct dynamic shape graph (`[-1,-1]`) with `AddCustom` op → save `.air`
3. **ATC**: Convert `.air` to `.om` (custom op kernel JIT-compiled during ATC)
4. **Model Exec**: `aclmdlLoadFromFile` → execute with shapes `[8,1024]`, `[4,2048]`, `[16,512]` → verify

## Usage

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash run.sh
```

## Expected Output

```
[INFO] ========== Offline Dynamic Shape Custom Op Example ==========
[INFO] Model loaded: dynamic_add_custom_linux_aarch64.om, modelId: ...
[INFO] --- Execution 1: shape [8, 1024] ---
[INFO]   shape=[8,1024], elements=8192, output[0]=3 (expected 3) PASS
[INFO] --- Execution 2: shape [4, 2048] ---
[INFO]   shape=[4,2048], elements=8192, output[0]=7 (expected 7) PASS
[INFO] --- Execution 3: shape [16, 512] ---
[INFO]   shape=[16,512], elements=8192, output[0]=11 (expected 11) PASS
[INFO] SUCCESS: All executions with different dynamic shapes passed!
```
