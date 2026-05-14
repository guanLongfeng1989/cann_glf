#pragma once
#include <chrono>
#include "acl/acl.h"
#include "acl/acl_rt.h"

// Simple wall-clock timer with sync before/after
class NpuTimer {
public:
    void Start();
    void Stop(aclrtStream stream);
    double GetElapsedMs() const;

private:
    std::chrono::high_resolution_clock::time_point startTime_;
    std::chrono::high_resolution_clock::time_point endTime_;
};

// Segmented timer: separate Prepare / Workspace / Execute phases
class SegmentedTimer {
public:
    SegmentedTimer();
    void SetStream(aclrtStream stream);

    void RecordPrepareStart();
    void RecordPrepareEnd();
    void RecordWorkspaceStart();
    void RecordWorkspaceEnd();
    void RecordExecuteStart();
    void RecordExecuteEnd();

    double GetPrepareMs() const;
    double GetWorkspaceMs() const;
    double GetExecuteMs() const;
    double GetTotalMs() const;

    void Reset();

private:
    aclrtStream stream_ = nullptr;
    std::chrono::high_resolution_clock::time_point prepareStart_, prepareEnd_;
    std::chrono::high_resolution_clock::time_point workspaceStart_, workspaceEnd_;
    std::chrono::high_resolution_clock::time_point executeStart_, executeEnd_;

    bool hasPrepare_ = false, hasWorkspace_ = false, hasExecute_ = false;
};
