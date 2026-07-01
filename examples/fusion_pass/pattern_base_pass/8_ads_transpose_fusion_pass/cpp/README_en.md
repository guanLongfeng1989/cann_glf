# ads_transpose_fusion_pass - DataTransposeFusionPass Example

## Description

This example demonstrates how to implement **Data + Transpose fusion** using `PatternFusionPass`.

On Ascend AI processors, many operators (e.g., Conv2D) prefer NHWC format. If the model input is
in NCHW format followed by an NCHW→NHWC Transpose, this pass removes the Transpose and changes
the Data node's output format to NHWC, enabling direct connection between Data and downstream ops.

### Fusion Rules

```
Before:                      After:

Data(NCHW)                  Data(NHWC)
    |                            |
 Transpose                     NextOp
 (perm=[0,2,3,1])
    |
 NextOp(NHWC)
```

### Format Analysis

The `verify_format.sh` script analyzes the Data node's default format. Key findings:

- Data node default format: **NCHW** (`layout: "NCHW"`)
- Transpose input side shows `layout: "ND"` (format not propagated yet)
- Data output TensorDesc carries `origin_format: "NCHW"`

After registering this pass at `kBeforeInferShape`, removing Transpose and changing Data format
to NHWC, GE's InferFormat sees `Data(NHWC) → NextOp(NHWC)` - format matches, no TransData needed.

## Directory Structure

```
├── src
│   ├──data_transpose_fusion_pass.cpp         // pass implementation
├── CMakeLists.txt                             // build script
├── data
|   ├──gen_onnx.py                             // ONNX export script
|   ├──verify_format.sh                        // format verification script
|── gen_es_api
|   |——CMakeLists.txt                          // ES API generation script
```

## Environment Requirements

- Compiler: GCC >= 7.3.x
- Python >= 3.9, onnx library
- Completed [environment preparation](../../../../../docs/en/build.md#1-environment-preparation).

## Implementation Steps

1. Define `DataTransposeFusionPass` inheriting `PatternFusionPass`.
2. Override three functions:
   - `Patterns`: define `Data → Transpose(perm=[0,2,3,1])` matching template.
   - `MeetRequirements`: verify perm value is `[0, 2, 3, 1]` (NCHW→NHWC), and require the Data output shape to be 4D. Non-4D matches are skipped and Transpose is kept.
   - `Replacement`: return replacement graph with only Data input, and change Data format to NHWC.
3. Register as custom fusion pass at `kBeforeInferShape` stage.

## Compilation

1. Set up environment:

   ```bash
   source ${ASCEND_HOME_PATH}/set_env.sh
   ```

2. Build:

   ```bash
   mkdir build && cd build
   cmake ..
   make -j$(nproc) data_transpose_fusion_pass
   make install
   ```

3. If build directory is deleted:

   ```bash
   cp build/es_output/lib64/libes_all.so ${ASCEND_PATH}/opp/vendors/${PASS_SO_DIR}/custom_fusion_passes/
   ```

## Running

### Verify Format (without installing pass)

```bash
cd data
bash verify_format.sh Ascend910_9362
```

### ATC Offline Inference (with pass installed)

1. Set dump env:

   ```bash
   export DUMP_GE_GRAPH=2
   ```

2. Generate model and run ATC:

   ```bash
   cd data
   python3 gen_onnx.py
   atc --model=./model.onnx --framework=5 --soc_version=xxx --output=./model
   ```

3. Expected log output:

   ```
   Define pattern for DataTransposeFusionPass
   Define MeetRequirements for DataTransposeFusionPass
   Define replacement for DataTransposeFusionPass
   Data node updated to NHWC format and shape
   ```

4. Compare dump graphs to verify Transpose deletion and format change.

## Cleanup

```bash
make clean_custom_pass
```
