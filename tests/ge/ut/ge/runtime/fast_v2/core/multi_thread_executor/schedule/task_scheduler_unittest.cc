/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include "core/executor/multi_thread_topological/executor/schedule/scheduler/task_scheduler_factory.h"
#include "core/executor/multi_thread_topological/executor/schedule/scheduler/task_scheduler.h"
#include "core/executor/multi_thread_topological/executor/schedule/config/task_scheduler_config.h"
#include "core/executor/multi_thread_topological/executor/schedule/worker/task_worker_factory.h"
#include "fake_execution_data.h"
#include "core/executor_error_code.h"
#include "depends/profiler/src/profiling_test_util.h"
#include "common/global_variables/diagnose_switch.h"
#include "runtime/subscriber/executor_subscribers_scheduler.h"
#include "subscriber/profiler/cann_profiler_v2.h"
#include "subscriber/tracer/executor_tracer.h"
#include "stub/acl_runtime_stub_impl.h"
#include "stub/runtime_stub_impl.h"

using namespace gert;

namespace {
class DelayedFetchWorker : public TaskWorker {
 public:
  explicit DelayedFetchWorker(size_t delay_fetch_count) : delay_fetch_count_(delay_fetch_count) {}

  bool Start() override {
    is_running_ = true;
    return true;
  }

  void Stop() override {
    is_running_ = false;
  }

  bool IsRunning() const override {
    return is_running_;
  }

  bool Submit(ExecTask &task) override {
    (void)task.Execute();
    completed_task_ = &task;
    return true;
  }

  size_t Submit(TaskPackage &task_package) override {
    size_t count = 0U;
    while (auto task = task_package.pop_front()) {
      if (!Submit(*task)) {
        task_package.push_front(*task);
        break;
      }
      ++count;
    }
    return count;
  }

  size_t Fetch(TaskPackage &task_package) override {
    if (delay_fetch_count_ > 0U) {
      --delay_fetch_count_;
      return 0U;
    }
    if (completed_task_ == nullptr) {
      return 0U;
    }
    task_package.push_back(*completed_task_);
    completed_task_ = nullptr;
    return 1U;
  }

  void WaitDone(TaskPackage &task_package) override {
    delay_fetch_count_ = 0U;
    (void)Fetch(task_package);
    Stop();
  }

  void WakeupThreads() override {}

  void SleepThreads() override {}

  void SetExecuteStream(aclrtStream) override {}

  void SetSubscriber(int, ExecutorSubscriber *) override {}

  void GetAllThreadId(std::vector<uint32_t> &) override {}

  size_t GetPendingSize() const override {
    return 0U;
  }

  size_t GetCompletedSize() const override {
    return completed_task_ == nullptr ? 0U : 1U;
  }

  void Dump() const override {}

 private:
  bool is_running_{false};
  size_t delay_fetch_count_{0U};
  ExecTask *completed_task_{nullptr};
};

class RecycleCountingProducer : public TaskProducer {
 public:
  ge::Status Prepare(const void *execution_data) override {
    const auto ed = reinterpret_cast<const ExecutionData *>(execution_data);
    failed_task_.reset(new (std::nothrow) ExecTask(0U, ExecTaskType::NORMAL, ed->base_ed.nodes[0]));
    success_task_.reset(new (std::nothrow) ExecTask(1U, ExecTaskType::NORMAL, ed->base_ed.nodes[1]));
    GE_ASSERT_NOTNULL(failed_task_);
    GE_ASSERT_NOTNULL(success_task_);
    failed_task_->SetLogicalThreadId(0U);
    success_task_->SetLogicalThreadId(1U);
    return ge::SUCCESS;
  }

  ge::Status StartUp() override {
    produced_ = false;
    return ge::SUCCESS;
  }

  TaskPackage Produce() override {
    TaskPackage tasks;
    if (!produced_) {
      tasks.push_back(*failed_task_);
      tasks.push_back(*success_task_);
      produced_ = true;
    }
    return tasks;
  }

  ge::Status Recycle(TaskPackage &package) override {
    while (auto task = package.pop_front()) {
      ++recycled_count_;
      if (task->GetKernelRet() != ge::GRAPH_SUCCESS) {
        return ge::FAILED;
      }
    }
    return ge::SUCCESS;
  }

  ge::Status FreeAllTask(TaskPackage &package) override {
    package.clear();
    return ge::SUCCESS;
  }

  ge::Status EndUp() override {
    return ge::SUCCESS;
  }

  void Dump() const override {}

  size_t GetRecycledCount() const {
    return recycled_count_;
  }

 private:
  std::unique_ptr<ExecTask> failed_task_;
  std::unique_ptr<ExecTask> success_task_;
  bool produced_{false};
  size_t recycled_count_{0U};
};

class TaskWithoutLogicalThreadProducer : public TaskProducer {
 public:
  explicit TaskWithoutLogicalThreadProducer(size_t logical_thread_id = kInvalidLogicalThreadId)
      : logical_thread_id_(logical_thread_id) {}

  ge::Status Prepare(const void *) override {
    return ge::SUCCESS;
  }

  ge::Status StartUp() override {
    produced_ = false;
    return ge::SUCCESS;
  }

  TaskPackage Produce() override {
    TaskPackage tasks;
    if (!produced_) {
      if (logical_thread_id_ != kInvalidLogicalThreadId) {
        task_.SetLogicalThreadId(logical_thread_id_);
      }
      tasks.push_back(task_);
      produced_ = true;
    }
    return tasks;
  }

  ge::Status Recycle(TaskPackage &) override {
    return ge::SUCCESS;
  }

  ge::Status FreeAllTask(TaskPackage &package) override {
    package.clear();
    return ge::SUCCESS;
  }

  ge::Status EndUp() override {
    return ge::SUCCESS;
  }

  void Dump() const override {}

 private:
  ExecTask task_{0U, ExecTaskType::NORMAL, nullptr};
  size_t logical_thread_id_{kInvalidLogicalThreadId};
  bool produced_{false};
};

struct RuntimeStubGuard {
  RuntimeStubGuard()
      : runtime_stub(std::make_shared<RuntimeStubImpl>()),
        acl_runtime_stub(std::make_shared<AclRuntimeStubImpl>()) {
    ge::RuntimeStub::SetInstance(runtime_stub);
    ge::AclRuntimeStub::SetInstance(acl_runtime_stub);
  }
  ~RuntimeStubGuard() {
    ge::RuntimeStub::Reset();
    ge::AclRuntimeStub::Reset();
  }

  std::shared_ptr<RuntimeStubImpl> runtime_stub;
  std::shared_ptr<AclRuntimeStubImpl> acl_runtime_stub;
};
}  // namespace

class TaskSchedulerUnitTest : public testing::Test {
  void SetUp() override {
    KernelSpy::GetInstance().Clear();
  }
};

TEST_F(TaskSchedulerUnitTest, should_schedule_single_task_in_single_worker) {
  TaskSchedulerConfig cfg;
  cfg.producer_cfg.type = TaskProducerType::SINGLE;
  cfg.AddWorkers(1, ExecTaskType::NORMAL, TaskThreadMode::LOW_LOAD, 1);

  FakeExecutionData executionData(2);
  executionData.Chain({3, 7, 6}).Chain({5, 8, 6}).StartNodes({3, 5});

  auto scheduler = TaskSchedulerFactory::GetInstance().Create(cfg);
  ASSERT_TRUE(scheduler != nullptr);

  ASSERT_EQ(ge::GRAPH_SUCCESS, scheduler->Prepare(TaskScheduler::ScheduleData{executionData.Data()}));

  ASSERT_EQ(kStatusSuccess, scheduler->Schedule());

  scheduler->Dump();

  ASSERT_EQ(1, scheduler->GetScheduledTaskCount());
  ASSERT_EQ(1, scheduler->GetCompletedTaskCount());
  KERNEL_RUN_EXPECT(3, 7, 5, 8, 6);
  delete scheduler;
}

TEST_F(TaskSchedulerUnitTest, should_fail_when_task_without_logical_thread_id) {
  auto producer = new (std::nothrow) TaskWithoutLogicalThreadProducer();
  ASSERT_NE(producer, nullptr);
  auto scheduler = new (std::nothrow) TaskScheduler(*producer);
  ASSERT_NE(scheduler, nullptr);
  TaskWorkerConfig worker_cfg;
  worker_cfg.thread_mode = TaskThreadMode::LOW_LOAD;
  worker_cfg.thread_count = 1U;
  auto worker0 = TaskWorkerFactory::GetInstance().Create(worker_cfg);
  auto worker1 = TaskWorkerFactory::GetInstance().Create(worker_cfg);
  ASSERT_NE(worker0, nullptr);
  ASSERT_NE(worker1, nullptr);
  ASSERT_EQ(ge::SUCCESS, scheduler->AddWorker(*worker0, ExecTaskType::NORMAL));
  ASSERT_EQ(ge::SUCCESS, scheduler->AddWorker(*worker1, ExecTaskType::NORMAL));
  FakeExecutionData executionData(2);
  executionData.Chain({0, 1}).StartNodes({0});

  ASSERT_EQ(ge::GRAPH_SUCCESS, scheduler->Prepare(TaskScheduler::ScheduleData{executionData.Data()}));
  ASSERT_NE(kStatusSuccess, scheduler->Schedule());
  delete scheduler;
}

TEST_F(TaskSchedulerUnitTest, should_fail_when_logical_thread_id_out_of_range) {
  auto producer = new (std::nothrow) TaskWithoutLogicalThreadProducer(2U);
  ASSERT_NE(producer, nullptr);
  auto scheduler = new (std::nothrow) TaskScheduler(*producer);
  ASSERT_NE(scheduler, nullptr);
  TaskWorkerConfig worker_cfg;
  worker_cfg.thread_mode = TaskThreadMode::LOW_LOAD;
  worker_cfg.thread_count = 1U;
  auto worker0 = TaskWorkerFactory::GetInstance().Create(worker_cfg);
  auto worker1 = TaskWorkerFactory::GetInstance().Create(worker_cfg);
  ASSERT_NE(worker0, nullptr);
  ASSERT_NE(worker1, nullptr);
  ASSERT_EQ(ge::SUCCESS, scheduler->AddWorker(*worker0, ExecTaskType::NORMAL));
  ASSERT_EQ(ge::SUCCESS, scheduler->AddWorker(*worker1, ExecTaskType::NORMAL));
  FakeExecutionData executionData(2);
  executionData.Chain({0, 1}).StartNodes({0});

  ASSERT_EQ(ge::GRAPH_SUCCESS, scheduler->Prepare(TaskScheduler::ScheduleData{executionData.Data()}));
  ASSERT_NE(kStatusSuccess, scheduler->Schedule());
  delete scheduler;
}

TEST_F(TaskSchedulerUnitTest, should_recycle_completed_tasks_after_execute_failed) {
  auto producer = new (std::nothrow) RecycleCountingProducer();
  ASSERT_NE(producer, nullptr);
  auto scheduler = new (std::nothrow) TaskScheduler(*producer);
  ASSERT_NE(scheduler, nullptr);
  auto failed_worker = new (std::nothrow) DelayedFetchWorker(0U);
  auto success_worker = new (std::nothrow) DelayedFetchWorker(1U);
  ASSERT_NE(failed_worker, nullptr);
  ASSERT_NE(success_worker, nullptr);
  ASSERT_EQ(ge::SUCCESS, scheduler->AddWorker(*failed_worker, ExecTaskType::NORMAL));
  ASSERT_EQ(ge::SUCCESS, scheduler->AddWorker(*success_worker, ExecTaskType::NORMAL));

  FakeExecutionData execution_data(2);
  execution_data.FuncFailed(0, ge::FAILED).StartNodes({0, 1});
  ASSERT_EQ(ge::GRAPH_SUCCESS, scheduler->Prepare(TaskScheduler::ScheduleData{execution_data.Data()}));

  ASSERT_NE(kStatusSuccess, scheduler->Schedule());
  EXPECT_EQ(producer->GetRecycledCount(), 2U);
  delete scheduler;
}

TEST_F(TaskSchedulerUnitTest, should_not_execute_watcher_after_dependency_failed) {
  TaskSchedulerConfig cfg;
  cfg.producer_cfg.type = TaskProducerType::KERNEL;
  cfg.AddLogicalThreadWorkers(3U, TaskThreadMode::LOW_LOAD);

  FakeExecutionData execution_data(3);
  execution_data.Chain({0, 1}).StartNodes({0}).FuncFailed(0, ge::FAILED);

  auto scheduler = TaskSchedulerFactory::GetInstance().Create(cfg);
  ASSERT_NE(scheduler, nullptr);
  ASSERT_EQ(ge::GRAPH_SUCCESS, scheduler->Prepare(TaskScheduler::ScheduleData{execution_data.Data()}));

  ASSERT_NE(kStatusSuccess, scheduler->Schedule());
  EXPECT_TRUE(KernelSpy::GetInstance().nodes.empty());
  delete scheduler;
}

TEST_F(TaskSchedulerUnitTest, should_schedule_without_execute_args_and_skip_stream_binding) {
  RuntimeStubGuard runtime_stub_guard;
  TaskSchedulerConfig cfg;
  cfg.producer_cfg.type = TaskProducerType::SINGLE;
  cfg.AddWorkers(1, ExecTaskType::NORMAL, TaskThreadMode::LOW_LOAD, 1);

  FakeExecutionData execution_data(10);
  execution_data.Chain({3, 7, 6}).StartNodes({3});

  auto scheduler = TaskSchedulerFactory::GetInstance().Create(cfg);
  ASSERT_NE(scheduler, nullptr);

  ASSERT_EQ(ge::GRAPH_SUCCESS, scheduler->Prepare(TaskScheduler::ScheduleData{execution_data.Data()}));
  ASSERT_EQ(kStatusSuccess, scheduler->Schedule());
  delete scheduler;

  EXPECT_TRUE(runtime_stub_guard.acl_runtime_stub->GetUseStreamResRecords().empty());
  EXPECT_TRUE(runtime_stub_guard.acl_runtime_stub->GetNotUseStreamResRecords().empty());
}

TEST_F(TaskSchedulerUnitTest, should_rebind_execute_stream_between_schedules_and_unbind_on_stop) {
  RuntimeStubGuard runtime_stub_guard;
  TaskSchedulerConfig cfg;
  cfg.producer_cfg.type = TaskProducerType::CHAIN;
  cfg.worker_cfgs.resize(1);

  FakeExecutionData first_execution_data(10);
  first_execution_data.Chain({3, 7, 6}).StartNodes({3}).ExecuteStream(reinterpret_cast<aclrtStream>(0x11));

  FakeExecutionData second_execution_data(10);
  second_execution_data.Chain({5, 8, 6}).StartNodes({5}).ExecuteStream(reinterpret_cast<aclrtStream>(0x22));

  auto scheduler = TaskSchedulerFactory::GetInstance().Create(cfg);
  ASSERT_NE(scheduler, nullptr);

  ASSERT_EQ(ge::GRAPH_SUCCESS, scheduler->Prepare(TaskScheduler::ScheduleData{first_execution_data.Data()}));
  ASSERT_EQ(kStatusSuccess, scheduler->Schedule());
  EXPECT_EQ(runtime_stub_guard.acl_runtime_stub->GetUseStreamResRecords(),
            std::vector<aclrtStream>({reinterpret_cast<aclrtStream>(0x11)}));

  ASSERT_EQ(ge::GRAPH_SUCCESS, scheduler->Prepare(TaskScheduler::ScheduleData{second_execution_data.Data()}));
  ASSERT_EQ(kStatusSuccess, scheduler->Schedule());
  EXPECT_EQ(runtime_stub_guard.acl_runtime_stub->GetUseStreamResRecords(),
            std::vector<aclrtStream>({reinterpret_cast<aclrtStream>(0x11), reinterpret_cast<aclrtStream>(0x22)}));
  EXPECT_EQ(runtime_stub_guard.acl_runtime_stub->GetNotUseStreamResRecords(),
            std::vector<aclrtStream>({reinterpret_cast<aclrtStream>(0x11)}));

  delete scheduler;
}

TEST_F(TaskSchedulerUnitTest, should_schedule_chain_task_in_single_worker) {
  TaskSchedulerConfig cfg;
  cfg.producer_cfg.type = TaskProducerType::CHAIN;
  cfg.worker_cfgs.resize(1);

  FakeExecutionData executionData(10);
  executionData.Chain({3, 7, 6}).Chain({5, 8, 6}).StartNodes({3, 5});

  auto scheduler = TaskSchedulerFactory::GetInstance().Create(cfg);
  ASSERT_TRUE(scheduler != nullptr);

  ASSERT_EQ(ge::GRAPH_SUCCESS, scheduler->Prepare(TaskScheduler::ScheduleData(executionData.Data())));

  ASSERT_EQ(kStatusSuccess, scheduler->Schedule());

  ASSERT_EQ(3, scheduler->GetScheduledTaskCount());
  ASSERT_EQ(3, scheduler->GetCompletedTaskCount());
  KERNEL_RUN_EXPECT(3, 7, 5, 8, 6);
  delete scheduler;
  ge::diagnoseSwitch::MutableProfiling().SetEnableFlag(0);
}

TEST_F(TaskSchedulerUnitTest, schedule_kernel_task_end_of_squence) {
  TaskSchedulerConfig cfg;
  cfg.producer_cfg.type = TaskProducerType::KERNEL;
  cfg.producer_cfg.thread_num = 3;
  cfg.worker_cfgs.resize(1);

  FakeExecutionData executionData(10);
  executionData.Chain({0,1}).StartNodes({0});
  executionData.FuncEndOfSequence(1, ge::END_OF_SEQUENCE);

  auto scheduler = TaskSchedulerFactory::GetInstance().Create(cfg);
  ASSERT_TRUE(scheduler != nullptr);

  ASSERT_EQ(ge::GRAPH_SUCCESS, scheduler->Prepare(TaskScheduler::ScheduleData(executionData.Data())));

  ASSERT_EQ(ge::END_OF_SEQUENCE, scheduler->Schedule());
  delete scheduler;
}

TEST_F(TaskSchedulerUnitTest, should_schedule_chain_task_in_multiple_workers) {
  TaskSchedulerConfig cfg;
  cfg.producer_cfg.type = TaskProducerType::CHAIN;
  cfg.worker_cfgs.resize(5);

  FakeExecutionData executionData(10);
  executionData.Chain({3, 7, 6}).Chain({5, 8, 6}).StartNodes({3, 5});

  auto scheduler = TaskSchedulerFactory::GetInstance().Create(cfg);
  ASSERT_TRUE(scheduler != nullptr);

  ASSERT_EQ(ge::GRAPH_SUCCESS, scheduler->Prepare(TaskScheduler::ScheduleData{executionData.Data()}));

  ASSERT_EQ(kStatusSuccess, scheduler->Schedule());

  ASSERT_EQ(3, scheduler->GetScheduledTaskCount());
  ASSERT_EQ(3, scheduler->GetCompletedTaskCount());
  delete scheduler;
}

TEST_F(TaskSchedulerUnitTest, should_schedule_large_chain_task_in_multiple_workers) {
  TaskSchedulerConfig cfg;
  cfg.producer_cfg.type = TaskProducerType::CHAIN;

  cfg.AddWorkers(2, ExecTaskType::NORMAL, TaskThreadMode::URGENT, 1);

  FakeExecutionData executionData(20);
  executionData.Chain({1, 2, 3, 4, 8, 11, 12}).Chain({1, 5, 6, 7, 8}).Chain({7, 9, 10, 12}).StartNodes({1});

  auto scheduler = TaskSchedulerFactory::GetInstance().Create(cfg);
  ASSERT_TRUE(scheduler != nullptr);

  ASSERT_EQ(ge::GRAPH_SUCCESS, scheduler->Prepare(TaskScheduler::ScheduleData(executionData.Data())));

  ASSERT_EQ(kStatusSuccess, scheduler->Schedule());

  ASSERT_EQ(3, scheduler->GetScheduledTaskCount());
  ASSERT_EQ(3, scheduler->GetCompletedTaskCount());
  KERNEL_RUN_EXPECT(1, 2, 3, 4, 5, 6, 7, 9, 10, 8, 11, 12);

  scheduler->Dump();
  delete scheduler;
}

TEST_F(TaskSchedulerUnitTest, should_schedule_op_task_in_multiple_thread_workers) {
  TaskSchedulerConfig cfg;
  cfg.producer_cfg.type = TaskProducerType::OP;
  cfg.worker_cfgs.resize(1);
  cfg.worker_cfgs[0].thread_count = 2;

  FakeExecutionData executionData(10);
  executionData
      .KernelAttr({{1, {"conv2d", "AllocMemHbm"}},
                   {2, {"conv2d", "Tiling"}},
                   {3, {"conv2d", "Launch"}},
                   {4, {"conv2d", "CalcSize"}},
                   {5, {"transdata", "AllocMemHbm"}},
                   {6, {"transdata", "Tiling"}},
                   {7, {"transdata", "Launch"}},
                   {8, {"Netoutput", "Output"}}})
      .Chain({1, 2, 3})
      .Chain({1, 4, 3})
      .Chain({5, 6, 7})
      .Chain({1, 5})
      .Chain({3, 7})
      .Chain({7, 8})
      .StartNodes({1});

  auto scheduler = TaskSchedulerFactory::GetInstance().Create(cfg);
  ASSERT_TRUE(scheduler != nullptr);

  ASSERT_EQ(ge::GRAPH_SUCCESS, scheduler->Prepare(TaskScheduler::ScheduleData{executionData.Data()}));

  ASSERT_EQ(kStatusSuccess, scheduler->Schedule());

  ASSERT_EQ(5, scheduler->GetScheduledTaskCount());
  ASSERT_EQ(5, scheduler->GetCompletedTaskCount());

  scheduler->Dump();
  delete scheduler;
}

TEST_F(TaskSchedulerUnitTest, should_schedule_op_task_in_multiple_thread_workers_by_type) {
  TaskSchedulerConfig cfg;
  cfg.producer_cfg.type = TaskProducerType::OP;
  cfg.worker_cfgs.resize(2);
  cfg.worker_cfgs[0].thread_count = 1;
  cfg.worker_cfgs[0].bind_task_type = ExecTaskType::MEMORY;
  cfg.worker_cfgs[1].thread_count = 2;

  FakeExecutionData executionData(10);
  executionData
      .KernelAttr({{1, {"conv2d", "AllocMemHbm"}},
                   {2, {"conv2d", "Tiling"}},
                   {3, {"conv2d", "Launch"}},
                   {4, {"conv2d", "CalcSize"}},
                   {5, {"transdata", "AllocMemHbm"}},
                   {6, {"transdata", "Tiling"}},
                   {7, {"transdata", "Launch"}},
                   {8, {"Netoutput", "Output"}}})
      .Chain({1, 2, 3})
      .Chain({1, 4, 3})
      .Chain({5, 6, 7})
      .Chain({1, 5})
      .Chain({3, 7})
      .Chain({7, 8})
      .StartNodes({1});

  auto scheduler = TaskSchedulerFactory::GetInstance().Create(cfg);
  ASSERT_TRUE(scheduler != nullptr);

  scheduler->Prepare(TaskScheduler::ScheduleData(executionData.Data()));
  scheduler->DumpBrief();

  ASSERT_EQ(kStatusSuccess, scheduler->Schedule());

  ASSERT_EQ(5, scheduler->GetScheduledTaskCount());
  ASSERT_EQ(5, scheduler->GetCompletedTaskCount());

  scheduler->Dump();
  delete scheduler;
}

TEST_F(TaskSchedulerUnitTest, sub_thread_profiling_report_success) {
  ge::diagnoseSwitch::EnableProfiling({ProfilingType::kTaskTime});
  size_t report_event_count = 0U;
  auto default_check_func = [&](uint32_t moduleId, uint32_t type, void *data,
                                uint32_t len) -> int32_t {
    if (type == ge::InfoType::kEvent) {
      ++report_event_count;
    }
    return 0;
  };
  ge::ProfilingTestUtil::Instance().SetProfFunc(default_check_func);
  TaskSchedulerConfig cfg;
  cfg.producer_cfg.type = TaskProducerType::KERNEL;
  cfg.AddWorkers(1, ExecTaskType::NORMAL, TaskThreadMode::URGENT, 2);

  FakeExecutionData executionData(10);
  executionData.Chain({3, 7, 6}).Chain({5, 8, 6}).StartNodes({3, 5});

  auto scheduler = TaskSchedulerFactory::GetInstance().Create(cfg);
  ASSERT_TRUE(scheduler != nullptr);

  ASSERT_EQ(ge::GRAPH_SUCCESS, scheduler->Prepare(TaskScheduler::ScheduleData(executionData.Data())));

  sleep(1);
  ExecutorSubscribersScheduler ess;
  const auto kEnableFunc = []() -> bool { return true; };
  ess.AddBuiltIn<ExecutorTracer>(BuiltInSubscriberType::kTracer, 1UL, nullptr, kMainExeGraph, kEnableFunc);

  ASSERT_EQ(kStatusSuccess, scheduler->Schedule(kMainExeGraph, &ess.GetSubscriber(kMainExeGraph)));

  EXPECT_EQ(report_event_count, 4);
  delete scheduler;
  ge::ProfilingTestUtil::Instance().Clear();
  ge::diagnoseSwitch::MutableProfiling().SetEnableFlag(0);
}
