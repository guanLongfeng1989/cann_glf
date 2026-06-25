## 1. Tests

- [x] 1.1 Update `KernelTagsUT.SyncStreamTaggedAsLaunch` to assert `SyncStream` is not tagged as launch.

## 2. Implementation

- [x] 2.1 Remove `kKernelLaunch` from `runtime/v2/kernel/common_kernel_impl/stream.cc`.

## 3. Verification

- [x] 3.1 Run the focused kernel tag UT and confirm `SyncStream` is no longer launch-tagged.
