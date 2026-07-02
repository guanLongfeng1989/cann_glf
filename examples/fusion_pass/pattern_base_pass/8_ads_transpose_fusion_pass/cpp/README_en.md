# ads_transpose_fusion_pass - DataTransposeFusionPass Example

## Description

This example demonstrates how to implement **Data + Transpose fusion** using `PatternFusionPass`.
It also provides `FuseTransposeIntoExtendConv2DPass` to remove
`ExtendConv2D.y0 -> Transpose(NCHW->NHWC)` at `kAfterOriginGraphOptimize` stage.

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

### ExtendConv2D + Transpose Fusion Rule

`FuseTransposeIntoExtendConv2DPass` handles the `Conv_1752` topology from `conv_transpose2.pbtxt`:

- `conv1` has 5 connected inputs: x(input0), filter(input1), bias(input2), scale0(input4), scale1(input7)
- `conv2` has 3 external inputs: filter(input1), bias(input2), scale0(input4), with input0 fed by `conv1.y1`
- Unconnected optional inputs use `EsTensorLike(nullptr)` placeholders in the pattern

```
Before:

ExtendConv2D(conv1).y0 -> Transpose([0,2,3,1]) -> consumers
ExtendConv2D(conv1).y1 --------------------------> ExtendConv2D(conv2).input0

After:

ExtendConv2D(new_conv1, NHWC).y0 ---------> consumers
ExtendConv2D(new_conv1, NHWC).y1 ---------> ExtendConv2D(new_conv2, NHWC).input0
```

The pass runs at `kAfterOriginGraphOptimize`. Its replacement copies key attributes from the original
`conv1/conv2` and changes `data_format` to `NHWC`. Pattern outputs and replacement outputs are aligned:
`{transpose, conv2.y0}` maps to `{new_conv1.y0, new_conv2.y0}`.

## Directory Structure

```
├── src
│   ├──data_transpose_fusion_pass.cpp         // Data + Transpose pass implementation
│   ├──conv_transpose_fusion_pass.cpp         // ExtendConv2D + Transpose pass implementation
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
