# --h2d\_overlapped\_with\_compute

## Supported Products

All products are supported.

## Function

Enables overlapping static-shape model input H2D copies with model compute. When enabled, GE generates an input copy plan at compile time according to the first consumer of each input Data node. At runtime, selected input H2D copies are issued during model execution and synchronized by copy stream events before their first consumers run.

## Related Parameters

None.

## Values

- `0`: Disables input H2D overlap with compute. This is the default value.
- `1`: Enables the default planning policy. GE automatically selects input groups that can be overlapped with model compute.
- Comma-separated boundary indexes, for example `44,64,68`: Manually specifies group boundaries according to the topological order of the first consumer of each input Data node.

A boundary index is an index in the input group order after GE sorts input Data nodes by their first consumer node. If two inputs have different first consumer nodes, the input whose first consumer has the smaller topological index is ordered earlier.

For example, `44,64,68` splits the sorted inputs into `[0,44)`, `[44,64)`, `[64,68)`, and `[68,N)`. The middle groups `[44,64)` and `[64,68)` are planned H2D copy groups, while the prefix and suffix groups are copied synchronously before model execution.

**Default value**: `0`

## Recommended Configuration and Benefits

This option applies to static-shape models where host input H2D copy cost is noticeable and early model compute can cover part of the input copy cost. Use `1` first to let GE plan automatically. If profiling shows a long wait on a planned group, use GE logs to map the wait point and base group index, and then use boundary indexes to tune the planned groups manually.

## Example

```bash
atc --h2d_overlapped_with_compute=1 --model=model.onnx ...
```

```bash
atc --h2d_overlapped_with_compute=44,64,68 --model=model.onnx ...
```

## Constraints

- This option only takes effect for static-shape models.
- Boundary indexes must be non-negative integers in ascending order.
- Boundary indexes depend on the compile-time topological order of input Data nodes' first consumers. Re-check them after the model structure changes.
