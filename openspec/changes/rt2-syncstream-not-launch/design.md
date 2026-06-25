## Context

RT2 multi-thread scheduling uses `ConcurrentCriticalSectionKey` to classify kernels into `LAUNCH` and `MEMORY` lanes. `SyncStream` only synchronizes a stream and does not submit device work, so it should not be classified with launch kernels.

## Decisions

1. Drop `kKernelLaunch` from `SyncStream` registration.
   - Rationale: dependency edges already guarantee that any launch work that must be waited on appears before the sync node.

2. Update `KernelTagsUT.SyncStreamTaggedAsLaunch`.
   - Rationale: the test should reflect the new fence classification and prevent regressions.

## Risks / Trade-offs

- Risk: a future lowering path may forget to connect its launch kernel to `SyncStream`. → Mitigation: keep the existing dependency-based lowering rules and rely on the graph structure tests.
