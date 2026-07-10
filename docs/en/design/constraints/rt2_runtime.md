# RT2 Runtime Constraints Document


## General Business Rules

**Design Philosophy:** Rules distilled from business areas prone to errors, ensuring correctness and consistency during development.

**Specific Principles:**

**During Loading:**
- When calling RT2 load and execute interfaces, must ensure loading and execution use the same stream and allocator. If using different stream and allocator, need to call stream synchronization interface after loading completes to ensure loading is complete.
- During RT2 executor construction, should not modify computational graph. Otherwise, may cause multiple executor construction failures.
- RT2 Lowering generated execution node order does not represent executor's execution node order. When writing Lowering functions, must pay attention to node dependencies to ensure execution timing correctness.
- Tensor movement in Lowering needs to distinguish "size calculation" from "whether to allocate/copy". When the source `TensorPlacement` cannot be guaranteed during lowering, `CalcDeviceCopySizes` should decide at execution time whether allocation and copy are needed based on the real source/target placement. When copy is unnecessary, it outputs size 0 to avoid `AllocMemHbm` allocation and `LaunchH2DCopy` D2D copy. `DT_STRING` uses string size calculation only after copy is confirmed to be needed.

**During Execution:**
- When involving resource handling, need to consider resource specifications and limits, as well as resource lifecycle.
- Asynchronous H2D copy must be paired with HOST_TO_DEVICE_EX option, otherwise may cause host memory premature destruction, leading to issues.

---

## Performance Rules

**Design Philosophy:** Ensure system can still run efficiently under high load, avoid performance bottlenecks and degradation.

**Specific Principles:**

- During execution should try to avoid dynamic memory allocation, which may cause random performance degradation.
- When adding new kernels or modifying kernel implementations, need to evaluate impact on execution performance. When adding kernels, should clarify performance impact in design phase and confirm performance specifications. When modifying kernels, performance degradation should not exceed 100ns.

---

## Compatibility Rules

**Design Philosophy:** Ensure system compatibility across different versions and environments, avoid compatibility issues due to changes.

**Specific Principles:**

- When involving changes to external options, environment variables, interfaces, data structures etc., may affect compatibility. These changes need to go through review and obtain passing conclusion before implementation.

---

## Concurrency Handling Rules

**Design Philosophy:** Ensure system stability and performance in multi-threaded environments, avoid resource competition and exceptions.

**Specific Principles:**

- When adding new kernel implementations, need to support multi-threaded calling. If involving handling critical resources (e.g., memory-related kernels), need to mark that kernel (through ConcurrentCriticalSectionKey interface during kernel registration) to avoid resource competition and exceptions in multi-threaded execution scenarios.
- In RT2 multi-threading, memory allocation/free and asynchronous RTS/ACL submission should preferably be split into independent Kernels. When a mixed Kernel must be retained, it should be registered as a memory critical section and included in `IsMixedLaunchMemoryNode`; `ExecTask` waits for the Launch submission waterline before execution. Such Kernels must not be placed into the launch worker, to avoid launch-thread self-waiting.
- The dynamic-shape multi-stream switch `ENABLE_DYNAMIC_SHAPE_MULTI_STREAM=1` is mutually exclusive with RT2 multi-thread optimization, so `IsEnableRt2MultiThread()` must return `false`. `RemoveLaunchFreeEdge` only applies when `kKernelLaunch` Kernels are submitted serially on the same stream; Launch-to-Free control edges must not be removed under multi-stream execution.

---

## Debuggability & Maintainability Principles

**Design Philosophy:** Ensure system is easy to debug and maintain during development and operation, reduce time for problem localization and resolution.

**Specific Principles:**

- Be cautious when adding logs, avoid high-frequency log printing. Log content should be concise and clear, contain necessary context information for quick problem localization.
- Recommend registering KernelTrace function to print Kernel debugging info during execution. Design necessary and effective positioning information to improve debugging efficiency and accuracy.

---
