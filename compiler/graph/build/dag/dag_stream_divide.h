/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_GRAPH_BUILD_DAG_DAG_STREAM_DIVIDE_H_
#define GE_GRAPH_BUILD_DAG_DAG_STREAM_DIVIDE_H_

#include <algorithm>
#include <cstdint>
#include <queue>
#include <vector>

constexpr int kInf = 0x3f3f3f3f;
constexpr int64_t kMaxNode = 1000000;
static constexpr int kSourceNodeId = 0;
static constexpr int kNodeSplitFactor = 2;
static constexpr int kSinkOffset = 1;
static constexpr int kEdgePairSize = 2;
static constexpr int kForwardEdgeOffset = 2;
static constexpr int kBackwardEdgeOffset = 1;

struct Edge {
  int from_;
  int to_;
  int cap_;
  int flow_;
  Edge(int u, int v, int c, int f) : from_(u), to_(v), cap_(c), flow_(f) {}
};

class HopcroftKarp {
public:
  explicit HopcroftKarp(int node_count) {
    node_num_ = node_count;
    n_ = node_num_ * kNodeSplitFactor + kEdgePairSize;
    s_ = kSourceNodeId;
    t_ = node_num_ * kNodeSplitFactor + kSinkOffset;
    edges_.clear();
    G_.resize(n_ + 1);
    vis_.resize(n_ + 1, false);
    dis_.resize(n_ + 1, 0);
    cur_.resize(n_ + 1, 0);
    for (int i = 1; i <= node_num_; i++) {
      AddEdge(s_, i, 1);
      AddEdge(i + node_num_, t_, 1);
    }
  }

  void AddEdge(int from, int to, int cap) {
    edges_.push_back(Edge(from, to, cap, 0));
    edges_.push_back(Edge(to, from, 0, 0));

    edge_num_ = edges_.size();
    G_[from].push_back(edge_num_ - kForwardEdgeOffset);
    G_[to].push_back(edge_num_ - kBackwardEdgeOffset);
  }

  bool BFS() {
    std::fill(vis_.begin(), vis_.end(), false);
    std::queue<int> Q;
    dis_[s_] = 0;
    vis_[s_] = true;
    Q.push(s_);
    while (!Q.empty()) {
      int x = Q.front(); Q.pop();
      for (int i = 0; i < static_cast<int>(G_[x].size()); i++) {
        Edge& e = edges_[G_[x][i]];
        if (!vis_[e.to_] && e.cap_ > e.flow_) {
          vis_[e.to_] = true;
          dis_[e.to_] = dis_[x] + 1;
          Q.push(e.to_);
        }
      }
    }
    return vis_[t_];
  }

  int DFS(int x, int a) {
    if (x == t_ || a == 0) return a;
    int flow = 0, f;
    for (int& i = cur_[x]; i < static_cast<int>(G_[x].size()); i++) {
      Edge& e = edges_[G_[x][i]];
      if (dis_[x] + 1 == dis_[e.to_] && (f = DFS(e.to_, std::min(a, e.cap_ - e.flow_))) > 0) {
        e.flow_ += f;
        edges_[G_[x][i]^1].flow_ -= f;
        flow += f;
        a -= f;
        if (a == 0) break;
      }
    }
    return flow;
  }

  int MinStreamCover() {
    int flow = 0;
    while (BFS()) {
      std::fill(cur_.begin(), cur_.end(), 0);
      flow += DFS(s_, kInf);
    }
    std::vector<int> to(n_ + 1, 0);
    std::vector<int> from(n_ + 1, 0);
    for (int i = 1; i <= node_num_; i++) {
      for (int j = 0; j < static_cast<int>(G_[i].size()); j++) {
        Edge& e = edges_[G_[i][j]];
        if (e.flow_ == 1) {
          int nxt = e.to_ - node_num_;
          if (nxt >= 1 && nxt <= node_num_) {
            to[i] = nxt;
            from[nxt] = i;
          }
          break;
        }
      }
    }
    routes_.clear();

    std::vector<bool> v(n_ + 1, false);
    for (int i = 1; i <= node_num_; i++) {
      if (from[i] == 0 && !v[i]) {
        int x = i;
        routes_.push_back({});
        while (x) {
          if (v[x]) break;
          routes_.back().push_back(x);
          v[x] = true;
          x = to[x];
        }
      }
    }
    for (int i = 1; i <= node_num_; i++) {
      if (!v[i]) {
        routes_.push_back({i});
        v[i] = true;
      }
    }
    return node_num_ - flow;
  }

  std::vector<std::vector<int>> GetRoutes() const {
    return routes_;
  }

private:
  int node_num_ = 0;
  int n_ = 0;
  int edge_num_ = 0;
  int s_ = 0;
  int t_ = 0;
  std::vector<Edge> edges_;
  std::vector<std::vector<int>> G_;
  std::vector<bool> vis_;
  std::vector<int> dis_;
  std::vector<int> cur_;
  std::vector<std::vector<int>> routes_;
};

#endif  // GE_GRAPH_BUILD_DAG_DAG_STREAM_DIVIDE_H_