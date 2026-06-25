Task 3: V1 静态图上报过滤

Implemented op-level filtering for V1 profiling reports in `davinci_model.cc`.

Changed loops:
- `ReportTaskTimeL1Info()` at `runtime/v1/graph/load/model_manager/davinci_model.cc:4765`
- `ReportTaskTimeL0Info()` context loop at `runtime/v1/graph/load/model_manager/davinci_model.cc:4801`
- `ReportTaskTimeL0Info()` launch-api loop at `runtime/v1/graph/load/model_manager/davinci_model.cc:4822`

Files modified:
- `runtime/v1/graph/load/model_manager/davinci_model.cc`
- `docs/architecture/features/profiling.md`

Verification:
- Ran `ASCEND_HOME_PATH=/home/lenovo/Ascend/cann-9.1.0 bash build.sh --ge_compiler -j8`
- Result: success, `ge-compiler` package generated

Review fix:
- Added logging around `MsprofCheckOpSwitch()` results so skipped ops are no longer silent.

Commit:
- 31834a263 feat: add op-level filtering in V1 profiling reports

Self-review:
- Filtering matches the brief and uses `MsprofCheckOpSwitch(0U, op_type, len)`.
- `std::find_if` is used for `context_id_infos_` and `prof_launch_apis_` lookups.
- Added `<algorithm>` include only because it is needed.

Concerns:
- None
