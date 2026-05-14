#include "framework/timer.h"

// --- NpuTimer ---
void NpuTimer::Start() {
    startTime_ = std::chrono::high_resolution_clock::now();
}

void NpuTimer::Stop(aclrtStream stream) {
    aclrtSynchronizeStream(stream);
    endTime_ = std::chrono::high_resolution_clock::now();
}

double NpuTimer::GetElapsedMs() const {
    return std::chrono::duration<double, std::milli>(endTime_ - startTime_).count();
}

// --- SegmentedTimer ---
SegmentedTimer::SegmentedTimer() = default;

void SegmentedTimer::SetStream(aclrtStream stream) { stream_ = stream; }

void SegmentedTimer::RecordPrepareStart() {
    prepareStart_ = std::chrono::high_resolution_clock::now();
    hasPrepare_ = true;
}
void SegmentedTimer::RecordPrepareEnd() {
    prepareEnd_ = std::chrono::high_resolution_clock::now();
}
void SegmentedTimer::RecordWorkspaceStart() {
    workspaceStart_ = std::chrono::high_resolution_clock::now();
    hasWorkspace_ = true;
}
void SegmentedTimer::RecordWorkspaceEnd() {
    workspaceEnd_ = std::chrono::high_resolution_clock::now();
}
void SegmentedTimer::RecordExecuteStart() {
    executeStart_ = std::chrono::high_resolution_clock::now();
    hasExecute_ = true;
}
void SegmentedTimer::RecordExecuteEnd() {
    aclrtSynchronizeStream(stream_);
    executeEnd_ = std::chrono::high_resolution_clock::now();
}

double SegmentedTimer::GetPrepareMs() const {
    if (!hasPrepare_) return 0.0;
    return std::chrono::duration<double, std::milli>(prepareEnd_ - prepareStart_).count();
}
double SegmentedTimer::GetWorkspaceMs() const {
    if (!hasWorkspace_) return 0.0;
    return std::chrono::duration<double, std::milli>(workspaceEnd_ - workspaceStart_).count();
}
double SegmentedTimer::GetExecuteMs() const {
    if (!hasExecute_) return 0.0;
    return std::chrono::duration<double, std::milli>(executeEnd_ - executeStart_).count();
}
double SegmentedTimer::GetTotalMs() const {
    return GetPrepareMs() + GetWorkspaceMs() + GetExecuteMs();
}

void SegmentedTimer::Reset() {
    hasPrepare_ = hasWorkspace_ = hasExecute_ = false;
}
