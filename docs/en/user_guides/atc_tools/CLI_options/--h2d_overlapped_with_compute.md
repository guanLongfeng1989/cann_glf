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
- Comma-separated boundary indexes, for example `44,64,68`: Manually specifies group boundaries according to the input base group order.

A boundary index is an index in the compile-time input base group sequence. GE first builds base groups according to the first consumer and wait point information of input Data nodes, and then sorts base groups by the earliest first-consumer topological index in each group. A base group whose earliest first consumer has the smaller topological index is ordered earlier. If multiple inputs have the same first consumer and the same wait point information, they are placed in the same base group, and a boundary index cannot split inputs inside that base group. If different base groups have the same earliest first-consumer topological index, use the base group indexes printed in GE logs for manual configuration.

For example, `44,64,68` splits the sorted base group sequence into `[0,44)`, `[44,64)`, `[64,68)`, and `[68,N)`. The middle groups `[44,64)` and `[64,68)` are planned H2D copy groups, while the prefix and suffix groups are copied synchronously before model execution.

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
- Boundary indexes depend on the compile-time base group sequence. Use the base group indexes printed in GE logs and re-check them after the model structure changes.
