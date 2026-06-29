/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sequential_executor.h"
#include <time.h>
#include <stdio.h>
#include "core/executor/sequential/execution_data/sequential_execution_data.h"
#include "core/executor_error_code.h"
#ifdef __cplusplus
extern "C" {
#endif
KernelStatus SequentialExecute(void *arg) {
  SequentialExecutionData *execution_data = (SequentialExecutionData *)arg;
  size_t node_num = execution_data->node_num;
  long long timestamps[node_num * 2];

  for (size_t i = 0U; i < node_num; ++i) {
    Node *node = execution_data->nodes[i];
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    timestamps[i * 2] = (long long)ts.tv_sec * 1000000000 + ts.tv_nsec;
    KernelStatus ret = node->func(&(node->context));
    clock_gettime(CLOCK_REALTIME, &ts);
    timestamps[i * 2 + 1] = (long long)ts.tv_sec * 1000000000 + ts.tv_nsec;
    if (ret != kStatusSuccess) {
      for (size_t j = 0U; j <= i; ++j) {
        printf("node[%zu] start=%lld end=%lld cost=%lld\n",
               execution_data->nodes[j]->node_id, timestamps[j * 2], timestamps[j * 2 + 1],
               timestamps[j * 2 + 1] - timestamps[j * 2]);
      }
      return ret;
    }
  }

  for (size_t i = 0U; i < node_num; ++i) {
    printf("node[%zu] start=%lld end=%lld cost=%lld\n",
           execution_data->nodes[i]->node_id, timestamps[i * 2], timestamps[i * 2 + 1],
           timestamps[i * 2 + 1] - timestamps[i * 2]);
  }
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  printf("after prinf ts=%lld\n", ((long long)ts.tv_sec * 1000000000 + ts.tv_nsec));
  return kStatusSuccess;
}

KernelStatus SequentialExecuteWithCallback(int sub_graph_type, void *arg, ExecutorSubscriber *es) {
  SequentialExecutionData *execution_data = (SequentialExecutionData *)arg;
  if (es == NULL || es->callback == NULL) {
    return kStatusFailed;
  }
  size_t node_num = execution_data->node_num;
  long long timestamps[node_num * 2];

  es->callback(sub_graph_type, es->arg, kModelStart, NULL, kStatusSuccess);
  for (size_t i = 0U; i < node_num; ++i) {
    Node *node = execution_data->nodes[i];
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    timestamps[i * 2] = (long long)ts.tv_sec * 1000000000 + ts.tv_nsec;
    es->callback(sub_graph_type, es->arg, kExecuteStart, node, kStatusSuccess);
    KernelStatus ret = node->func(&(node->context));
    es->callback(sub_graph_type, es->arg, kExecuteEnd, node, ret);
    clock_gettime(CLOCK_REALTIME, &ts);
    timestamps[i * 2 + 1] = (long long)ts.tv_sec * 1000000000 + ts.tv_nsec;
    if (ret != kStatusSuccess) {
      for (size_t j = 0U; j <= i; ++j) {
        printf("node[%zu] start=%lld end=%lld cost=%lld\n",
               execution_data->nodes[j]->node_id, timestamps[j * 2], timestamps[j * 2 + 1],
               timestamps[j * 2 + 1] - timestamps[j * 2]);
      }
      return ret;
    }
  }
  es->callback(sub_graph_type, es->arg, kModelEnd, NULL, kStatusSuccess);

  for (size_t i = 0U; i < node_num; ++i) {
    printf("node[%zu] start=%lld end=%lld cost=%lld\n",
           execution_data->nodes[i]->node_id, timestamps[i * 2], timestamps[i * 2 + 1],
           timestamps[i * 2 + 1] - timestamps[i * 2]);
  }

  return kStatusSuccess;
}
#ifdef __cplusplus
}
#endif