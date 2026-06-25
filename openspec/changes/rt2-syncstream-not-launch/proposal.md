## Why

`SyncStream` is a stream fence, not a launch kernel. It waits for already-submitted device work on the stream to complete, so its ordering comes from graph dependencies rather than from the launch worker lane.

## What Changes

- Remove `kKernelLaunch` from `SyncStream` registration.
- Update the kernel tag UT so `SyncStream` is classified as non-launch.
- Keep all existing graph dependencies that connect launch nodes to `SyncStream`.

## Impact

- Affected code: `runtime/v2/kernel/common_kernel_impl/stream.cc` and `tests/ge/ut/ge/runtime/fast_v2/core/kernel_tags_unittest.cc`.
- Runtime behavior: `SyncStream` remains a stream wait barrier, but no longer participates in launch critical-section classification.
- Compatibility: no external API or model format changes.
