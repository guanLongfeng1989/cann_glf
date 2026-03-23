# 一、ATC 场景

## 1.1 判断静态/动态 shape

### 1、检查 atc 编译命令参数

> ```bash
> # 只有om时，可通过如下命令查看原始atc命令
> atc --mode=1 --om=xxx.om
> ```

```bash
echo "检查你的 atc 命令："
echo "  如果使用了 --dynamic_dims，则为动态shape"
echo "  如果使用了 --input_shape 且无 --dynamic_dims，则为静态shape"
```

### 2：检查原始 ONNX 模型

> 可以直接通过 工具 Netron 查看。

```python
import onnx
import onnx.shape_inference
model = onnx.load('model.onnx')
model = onnx.shape_inference.infer_shapes(model)
print("输入信息：")
for input in model.graph.input:
    print(f"  名称: {input.name}")
    if input.type.HasField('tensor_type'):
        shape = []
        for dim in input.type.tensor_type.shape.dim:
            if dim.HasField('dim_value'):
                shape.append(str(dim.dim_value))
            elif dim.HasField('dim_param'):
                shape.append(f"[动态:{dim.dim_param}]")
            else:
                shape.append("[未知]")
        print(f"  Shape: [{','.join(shape)}]")
```

### 3、检查GE Build后的图

使能GE dump，其中ge_proto_xxxx_Build.txt是最终build后的图，可以查看图上动态shape（输入、输出shape中包含 -1或者 -2）首次出现的算子，然后结合算子分析产生的原因；

```bash
# 使能dump功能
export DUMP_GE_GRAPH=1
export DUMP_GRAPH_LEVEL=1
export DUMP_GRAPH_PATH=./dump
```



## 1.2 排查动态shape引入原因

### 1. 存在shape为-1或-2的算子：

### 2. 强制走动态调度的场景有：

> 当前场景下，图上相关节点会增加属性：`_force_unknown_shape`，且值为true。

1. 模型中有算子是Tiling值依赖的，但是未配置Tiling下沉

   日志关键字为： `force unknown as dynamic tilingDependent`

2. 不支持地址刷新的算子

   日志关键字为：`force unknown as it does not support address refresh`

### 3. HostCpu Engine算子

日志关键字为：`unknown as host engine as it relies on the runtim scheduler for execution`




## （关键代码）图编译过程哪些阶段更新shape值

### 4.1 图准备阶段

#### 1. CheckGraphAndUpdateOriginShape() - 基础shape检查

```cpp
// 文件：compiler/graph/preprocess/graph_prepare.cc
Status GraphPrepare::CheckGraphAndUpdateOriginShape() const {
    // 步骤1：检查图结构完整性
    if (compute_graph_ == nullptr) {
        GELOGE(GE_GRAPH_INIT_FAILED, "[Check][Param] compute_graph_ is nullptr");
        return GE_GRAPH_INIT_FAILED;
    }

    auto nodes = compute_graph_->GetAllNodes();
    if (nodes.empty()) {
        GELOGE(GE_GRAPH_INIT_FAILED, "[Check][Param] Invalid graph, no nodes in this graph.");
        return GE_GRAPH_INIT_FAILED;
    }

    // 步骤2：遍历所有节点，检查输入节点的shape
    for (const NodePtr &node : compute_graph_->GetAllNodes()) {
        GE_CHECK_NOTNULL(node);
        if (node->GetOpDesc() == nullptr) {
            GELOGE(GE_GRAPH_INIT_FAILED, "[Check][OpDesc] failed, Check Graph node opdesc is NULL");
            return GE_GRAPH_INIT_FAILED;
        }

        // 关键：只对图的输入节点（入度为0）进行shape
        if (IsInEdgeZeroNode(node)) {
            auto ret = UpdateUninitializedOriginShape(node);
            if (ret != SUCCESS) {
                GELOGE(GE_GRAPH_INIT_FAILED, "[Update][OriginalShape]update original shape for node:%s failed.",
                       node->GetName().c_str());
                return ret;
            }
        }
    }
    return SUCCESS;
}
```

**验证要点**：

- 检查图结构完整性
- 识别图的输入节点（入度为0）
- 确保输入节点的shape信息完整


#### 2. UpdateUninitializedOriginShape() - shape初始化

```cpp
Status GraphPrepare::UpdateUninitializedOriginShape(const NodePtr &input_node) const {
    GE_CHECK_NOTNULL(input_node);
    auto op_desc = input_node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);

    GELOGD("Start to update original shape for node:%s, type:%s",
           op_desc->GetName().c_str(), op_desc->GetType().c_str());

    // 步骤1：更新输入tensor的origin_shape
    for (size_t i = 0; i < op_desc->GetInputsSize(); ++i) {
        auto input_desc = op_desc->MutableInputDesc(i);
        GE_CHECK_NOTNULL(input_desc);

        if (input_desc->IsOriginShapeInitialized()) {
            GELOGD("The input[%zu] original shape of node:%s has already initialized, no need to change",
                   i, op_desc->GetName().c_str());
            continue;
        }

        input_desc->SetOriginShape(GeShape(input_desc->GetShape().GetDims()));
        GELOGD("The input[%zu] original shape of node:%s has been changed to %s",
               i, op_desc->GetName().c_str(), input_desc->->GetOriginShape().ToString().c_str());
    }

    // 步骤2：处理FILECONSTANT类型节点的输出shape
    if (op_desc->GetType() == FILECONSTANT) {
        auto output_desc = op_desc->MutableOutputDesc(0U);
        GE_CHECK_NOTNULL(output_desc);

        std::vector<int64_t> attr_shape;
        (void)AttrUtils::GetListInt(op_desc, "shape", attr_shape);

        if (!(output_desc->IsOriginShapeInitialized())) {
            output_desc->SetShape(GeShape(attr_shape));
            output_desc->SetOriginShape(GeShape(attr_shape));
            GELOGI("The output original shape of node:%s has been changed to %s", 
                   op_desc->GetName().c_str(),
                   output_desc->GetOriginShape().ToString().c_str());
        }
    }

    // 步骤3：更新输出tensor的origin_shape
    for (size_t i = 0; i < op_desc->GetOutputsSize(); ++i) {
        auto output_desc = op_desc->MutableOutputDesc(i);
        GE_CHECK_NOTNULL(output_desc);

        if (output_desc->IsOriginShapeInitialized()) {
            GELOGD("The output[%zu] original shape of node:%s has already initialized, no need to change",
                   i, op_desc->GetName().c_str());
            continue;
        }

        output_desc->SetOriginShape(GeShape(output_desc->GetShape().GetDims()));
        // 查看
        GELOGD("The output[%zu] original shape of node:%s has been changed to %s",
               i, op_desc->GetName().c_str(), output_desc->GetOriginShape().ToString().c_str());
    }

    // 步骤4：处理常量节点的权重shape
    if (op_desc->GetType() == CONSTANTOP || op_desc->GetType() == CONSTANT) {
        GeTensorPtr weight = nullptr;
        (void)AttrUtils::MutableTensor(op_desc, ATTR_NAME_WEIGHTS, weight);

        if (weight != nullptr && !(weight->GetTensorDesc().IsOriginShapeInitialized())) {
            weight->MutableTensorDesc().SetOriginShape(GeShape(weight->MutableTensorDesc().GetShape().GetDims()));
            GELOGI("The weight original shape of node:%s has been changed to %s",
                   op_desc->GetName().c_str(),
                   weight->GetTensorDesc().GetOriginShape().ToString().c_str());

            auto output_desc = op_desc->MutableOutputDesc(0);
            GE_CHECK_NOTNULL(output_desc);
            output_desc->SetShape(weight->MutableTensorDesc().GetShape());
            output_desc->SetOriginShape((weight->MutableTensorDesc().GetOriginShape()));
        }
    }
    
    return SUCCESS;
}
```

**验证要点**：

- 确保输入节点的shape信息完整
- 为后续shape推导提供正确的基础
- 处理常量节点的特殊情况



### 4.2 InferShape阶段

#### 1. InferShapeForPreprocess() - 核心shape推导

```cpp
// 文件：compiler/graph/preprocess/graph_prepare.cc
Status GraphPrepare::InferShapeForPreprocess(ComputeGraphPtr &compute_graph, 
                                             GraphRebuildStateCtrl *rebuild_ctrl,
                                             ResourceContextMgr *resource_mgr) {
    GELOGI("Start infershape for preprocess.");

    // 步骤1：恢复IR定义
    GE_CHK_STATUS_RET(RecoverIrDefinitions(compute_graph),
                      "[Recover][IrDefinitions] failed, graph[%s]", compute_graph->GetName().c_str());

    // 步骤2：为v1控制流算子准备dummy_shape
    InitDummyShapeOnControlFlow(compute_graph);

    // 步骤3：创建并配置InferShapePass
    GEPass ge_passes(compute_graph);
    NamesToPass names_to_passes;

    // 添加AssertPass（推理场景）
    AssertPass assert_pass;
    if (!domi::GetContext().train_flag) {
        names_to_passes.emplace_back("AssertPass", &assert_pass);
    }

    // 添加控制流相关pass
    SwitchDeadBranchElimination switch_dead_branch_elimination;
    names_to_passes.emplace_back("SwitchDeadBranchElimination", &switch_dead_branch_elimination);

    CondRemovePass condition_remove_pass;
    names_to_passes.emplace_back("CondRemovePass", &condition_remove_pass);

    MergePass merge_pass;
    names_to_passes.emplace_back("MergePass", &merge_pass);

    // 关键：添加InferShapePass
    InferShapePass infer_shape_pass(rebuild_ctrl, resource_mgr);
    names_to_passes.emplace_back("InferShapePass", &infer_shape_pass);

    // 添加后续优化pass
    bool need_fold = false;
    ReplaceWithEmptyConstPass replace_with_empty_const_pass(need_fold);
    names_to_passes.emplace_back("ReplaceWithEmptyConstPass", &replace_with_empty_const_pass);

    SplitShapeNPass split_shape_n_pass;
    names_to_passes.emplace_back("SplitShapeNPass", &split_shape_n_pass);

    DimensionComputePass dimension_compute_pass(need_fold);
    names_to_passes.emplace_back("DimensionComputePass", &dimension_compute_pass);

    ConstantClipPass constant_clip_pass;
    names_to_passes.emplace_back("ConstantClipPass", &constant_clip_pass);

    ConstantFoldingPass constant_folding_pass;
    names_to_passes.emplace_back("ConstantFoldingPass", &constant_folding_pass);

    InferValueRangePass infer_value_pass;
    names_to_passes.emplace_back("InferValueRangePass", &infer_value_pass);

    // 步骤4：执行所有pass
    Status ret = ge_passes.Run(names_to_passes);
    ShapeRefiner::ClearContextMap();

    if (ret != SUCCESS) {
        GELOGE(ret, "[Run][GePasses] infershape for preprocess failed, ret:%u.", ret);
        return ret;
    }
    return SUCCESS;
}
```

**验证要点**：
- 这是**shape推导的核心阶段**
- 为每个算子调用其InferShape函数推导输出shape
- 处理控制流算子的特殊shape推导
- 执行常量折叠等优化


#### 2. InferShapePass::InferShapeAndType() - shape推导实现

```cpp
graphStatus InferShapePass::InferShapeAndType(NodePtr &node) {
    // 步骤1：处理v1控制流的Exit节点
    GE_ASSERT_SUCCESS(SuspendV1LoopExitNodes(node), "[Call][SuspendV1LoopExitNodes] failed.");

    // 步骤2：验证节点
    if (NodeUtilsEx::Verify(node) != GRAPH_SUCCESS) {
        REPORT_INNER_ERR_MSG("E19999", "Verifying %s failed.", node->GetName().c_str());
        GELOGE(GRAPH_FAILED, "[Call][Verify] Verifying %s failed.", node->GetName().c_str());
        return GRAPH_FAILED;
    }

    // 步骤3：创建Operator对象
    Operator op = OpDescUtils::CreateOperatorFromNode(node);

    // 步骤4：创建推理上下文（静态图场景）
    bool is_unknown_graph = node->GetOwnerComputeGraph()->GetGraphUnknownFlag();
    if (!is_unknown_graph) {
        InferenceContextPtr inference_context;
        if (ShapeRefiner::CreateInferenceContext(node, resource_context_mgr_, inference_context) != SUCCESS) {
            REPORT_INNER_ERR_MSG("E19999", "CreateInferenceContext of %s failed.", node->GetName().c_str());
            GELOGE(GRAPH_FAILED, "[Create][Context] CreateInferenceContext of %s failed.", node->GetName().c_str());
            return GRAPH_FAILED;
        }
        GE_CHECK_NOTNULL(inference_context);

        std::vector<AscendString> marks;
        inference_context->GetMarks(marks);
        GELOGD("Create context for node:%s, marks %zu.", node->GetName().c_str(), marks.size());
        op.SetInferenceContext(inference_context);
    }

    // 步骤5：调用算子的InferShape函数（关键步骤）
    graphStatus status = CallInferShapeFunc(node, op);
    if ((status != GRAPH_NODE_NEED_REPASS) && (status != GRAPH_PARAM_INVALID) && (status != GRAPH_SUCCESS)) {
        return GE_GRAPH_INFERSHAPE_FAILED;
    }

    // 步骤6：更新NetOutput节点的IO描述
    GE_ASSERT_SUCCESS(UpdateNetOutputIODesc(node), "Update IO desc of %s failed.", node->GetName().c_str());

    // 步骤7：更新当前节点的输出描述
    UpdateCurNodeOutputDesc(node);

    // 步骤8：处理推理上下文（静态图场景）
    if (!is_unknown_graph) {
        auto ctx_after_infer = op.GetInferenceContext();
        if (ctx_after_infer != nullptr) {
            std::vector<AscendString> marks;
            ctx_after_infer->GetMarks(marks);

            GELOGD("[%s] after infershape. mark:%zu.", node->GetName().c_str(), marks.size());
            if (!ctx_after_infer->GetOutputHandleShapesAndTypes().empty() || !marks.empty()) {
                GELOGD("[%s] set inference context after. mark:%zu", node->GetName().c_str(),
                       marks.size());
                ShapeRefiner::PushToContextMap(node, ctx_after_infer);
            }

            // 处理资源依赖
            if (resource_op_access_ctrl_ != nullptr && resource_context_mgr_ != nullptr) {
                GE_ASSERT_SUCCESS(RepassReliedNodeIfResourceChanged(ctx_after_infer, node));
                (void) RegisterNodesReliedOnResource(ctx_after_infer, node);
            }
        }
    }

    return (status == GRAPH_NODE_NEED_REPASS) ? GRAPH_NODE_NEED_REPASS : GRAPH_SUCCESS;
}
```

**验证要点**：
- 这是**shape推导的核心实现**
- 调用每个算子的InferShape函数
- 处理推理上下文和资源依赖
- 支持节点重需要重推导的情况


### 4.2 图拆分阶段

#### 1. MarkUnknownShapeNodes() - 收集unknown shape节点

```cpp
// 文件：compiler/graph/partition/dynamic_shape_partition.cc
Status DynamicShapePartitioner::MarkUnknownShapeNodes() {
    // 步骤1：遍历所有节点，收集unknown shape节点
    for (auto &node : GetRootGraph()->GetDirectNode()) {
        GE_CHK_STATUS_RET(CollectSpreadUnknownShapeNodes(node),
                          "[Call][CollectSpreadUnknownShapeNodes] for node:%s failed.", 
                          node->GetName().c_str());
    }

    // 步骤2：输出unknown shape节点信息
    for (const auto &unknown_shape_node : unknown_shape_nodes_) {
        GELOGI("Collect unknown shape node:%s.", unknown_shape_node->GetNamePtr());
    }

    for (const auto &unknown_shape_no_tiling_node : unknown_shape_no_tiling_nodes_) {
        GELOGI("Collect unknown shape no tiling node:%s.", unknown_shape_no_tiling_node->GetNamePtr());
    }

    // 步骤3：检查unknown shape和no-tiling节点的共存情况
    if (!unknown_shape_nodes_.empty() && !unknown_shape_no_tiling_nodes_.empty()) {
        GELOGW("Graph cannot support no tiling, cause [%zu] no tiling nodes and [%zu] unknown shape nodes coexist.",
               unknown_shape_no_tiling_nodes_.size(), unknown_shape_nodes_.size());

        // 将no-tiling节点移到unknown shape集合
        for (const auto &no_tiling_node : unknown_shape_no_tiling_nodes_) {
            RevertOpNoTilingAttr(no_tiling_node);
            unknown_shape_nodes_.insert(no_tiling_node);
        }
        unknown_shape_no_tiling_nodes_.clear();
    }
    return SUCCESS;
}
```

#### 2. IsUnknownShapeNode() - 判断节点是否为unknown shape

1. 算子被分配到HostCpu Engine
2. 存在输入或输出shape中含-1/-2的算子（这种被标识为unknown shape）
3. 子图中存在 unknown shape 的算子

```c++
Status DynamicShapePartitioner::IsUnknownShapeNode(NodePtr node, bool &is_unknown) {
    auto opdesc = node->GetOpDesc();
    GE_CHECK_NOTNULL(opdesc);
    // One can set 'ATTR_NAME_IS_UNKNOWN_SHAPE=true' on node so as to forcing the node flow into the unknown subgraph,
    // ignore the actual shape.

    // 检查1：强制unknown shape属性
    if (JudgeUnknowShapeWithAttr(opdesc)) {
        is_unknown = true;
        GELOGD("Mark force unknown node %s unknown as shape unknown.", node->GetName().c_str());
        return SUCCESS;
    }
    auto graph = GetRootGraph();
    GELOGD("node: %s, engine_name: %s.", node->GetNamePtr(), opdesc->GetOpEngineName().c_str());
    // 检查2：HostCpuEngine
    if (opdesc->GetOpEngineName() == kHostCpuEngineName) {
        is_unknown = true;
        GELOGD("Mark host cpu node %s unknown as host engine as it relies on the runtime scheduler for execution.",
               node->GetName().c_str());
        return SUCCESS;
    }

    bool is_shape_unknown = IsUnknownShape(opdesc);
    if (is_shape_unknown) {
        bool is_no_tiling = IsNodeSupportNoTiling(node);
        GE_CHK_STATUS_RET(MarkOpNoTiling(node, is_no_tiling), "[Call][MarkOpNoTiling] failed for node[%s].",
                          node->GetName().c_str());
        // do not set tiling attr for unknown && no tiling node's subgraph, mark unknown
        if (!is_no_tiling) {
            is_unknown = true;
            GELOGD("Mark node %s unknown as shape unknown, and cannot support no tiling.", node->GetName().c_str());
            return SUCCESS;
        }
    } else {
        GE_CHK_STATUS_RET(MarkOpNoTiling(node, false), "[Call][MarkOpNoTiling] failed for node[%s].",
                          node->GetName().c_str());
    }

    // loop subgraph to check unknown&no_tiling for known node or unknown&no_tiling node
    // 检查4：子图是否为unknown shape
    for (auto &subgraph_name : opdesc->GetSubgraphInstanceNames()) {
        auto subgraph = graph->GetSubgraph(subgraph_name);
        GE_ASSERT_NOTNULL(subgraph, "[Get][Subgraph] %s of node %s on root graph failed.", subgraph_name.c_str(),
                          node->GetName().c_str());
        bool is_subgraph_unknown = false;
        GE_CHK_STATUS_RET(IsUnknownShapeGraph(subgraph, is_subgraph_unknown),
                          "[Call][IsUnknownShapeGraph] Failed check subgraph %s shape of node %s.", subgraph_name.c_str(),
                          node->GetName().c_str());
        if (is_subgraph_unknown) {
            is_unknown = true;
            GE_CHK_STATUS_RET(MarkOpNoTiling(node, false), "[Call][MarkOpNoTiling] failed for node[%s].",
                              node->GetName().c_str());
            GELOGD("Mark node %s unknown as subgraph unknown, owner node is_shape_unknown[%d].",
                   node->GetName().c_str(), is_shape_unknown);
            return SUCCESS;
        }
    }
    if (is_shape_unknown) {
        unknown_shape_no_tiling_nodes_.insert(node);
    }
    GE_ASSERT_SUCCESS(JudgeUnknownShapeForTilingDependNode(node, is_unknown));
    if (is_unknown || (!IsNodeSupportAddrRefresh(node))) {
        is_unknown = true;
        return SUCCESS;
    }
    is_unknown = false;
    GELOGD("Mark node %s known as %s.", node->GetName().c_str(), is_shape_unknown ? "no tiling" : "known shape");
    return SUCCESS;
}
```



#### 3. IsGraphNeedUnknownShapePartition() - 最终shape类型判定

```cpp
Status DynamicShapePartitioner::IsGraphNeedUnknownShapePartition(bool &need_unknown_shape_partition) {
    // 检查1：是否禁用动态shape分区
    bool no_need_dsp = false;
    if (AttrUtils::GetBool(GetRootGraph(), ATTR_NAME_NO_NEED_DYNAMIC_SHAPE_PARTITION, no_need_dsp) && no_need_dsp) {
        need_unknown_shape_partition = false;
        GELOGD("Skip dynamic shape partition, root graph name:%s.", GetRootGraph()->GetName().c_str());
        return SUCCESS;
    }

    // 检查2：标记unknown shape节点
    GE_CHK_STATUS_RET(MarkUnknownShapeNodes(), 
                      "[Call][MarkUnknownShapeNodes] failed, root grah name:%s.",
                      GetRootGraph()->GetName().c_str());

    // 检查3：判断是否需要动态shape分区
    // 动态节点支持no tiling时:
    // 1. 若是子图分档场景，则必须要走静态图；
    // 2. 若存在动态节点，且动态节点支持no tiling，则走静态图(不包括Data及NetOutput)
    // 3. 若非上述场景，存在动态节点就应该走动态图拆分，比如Data(-1)->NetOutput(-1)，必须走动态图拆分，否则加载会出错
    if ((IsSubgraphMultiDims() || has_no_tiling_ || unknown_shape_no_tiling_nodes_.empty()) &&
        unknown_shape_nodes_.empty()) {
        GELOGD("Skip dynamic shape partition of graph %s as all nodes are known shape.", 
               GetRootGraph()->GetName().c_str());

        GE_ASSERT_TRUE(AttrUtils::SetBool(*GetRootGraph(), ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED, false),
                       "[Set][Attr] dynamic shape partitioned flag on root graph %s failed.",
                       GetRootGraph()->GetName().c_str());

        // 当前先将默认的动态调度的最大值设置为0
        std::string host_scheduling_max_threshold = "0";
        (void)ge::GetContext().GetOption(OPTION_HOST_SCHEDULING_MAX_THRESHOLD, host_scheduling_max_threshold);
        int64_t max_threshold = std::strtol(host_scheduling_max_threshold.c_str(), nullptr, kBase);

        const bool is_need_iteration = PassUtils::IsNeedTrainIteFlowCtrl(GetRootGraph());
        if ((known_shape_nodes_.size() < static_cast<size_t>(max_threshold)) && (!has_special_node_) &&
            (!is_need_iteration)) {
            GetRootGraph()->SetGraphUnknownFlag(true);
        }

        need_unknown_shape_partition = false;
        return SUCCESS;
    }

    // 设置为动态shape
    GetRootGraph()->SetGraphUnknownFlag(true);

    bool is_single_op = false;
    GE_CHK_STATUS_RET(IsSingleOpGraph(is_single_op), "[Check][SingleOpGraph] failed, graph[%s].",
                      GetRootGraph()->GetName().c_str());

    /// 单算子场景不考虑
    if (is_single_op) {
        need_unknown_shape_partition = false;
        for (const auto &sub_node : GetRootGraph()->GetDirectNode()) {
            GELOGD("Set OwnerGraphIsUnknow attr to node[%s], graph [%s]",
                   sub_node->GetName().c_str(), GetRootGraph()->GetName().c_str());
            (void)AttrUtils::SetBool(sub_node->GetOpDesc(), kOwnerGraphIsUnknown, true);
        }

        for (const auto &graph : GetRootGraph()->GetAllSubgraphs()) {
            MarkSubgraphUnknownStatus(graph);
        }
        return SUCCESS;
    }

    for (const auto &sub_node : GetRootGraph()->GetDirectNode()) {
        GELOGD("Set OwnerGraphIsUnknow attr to node[%s], graph [%s]",
               sub_node->GetName().c_str(), GetRootGraph()->GetName().c_str());
        (void)AttrUtils::SetBool(sub_node->GetOpDesc(), kOwnerGraphIsUnknown, true);
    }

    GE_ASSERT_TRUE(AttrUtils::SetBool(*GetRootGraph(), ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED, true),
                   "[Set][Attr] dynamic shape partitioned flag on root graph %s failed.",
                   GetRootGraph()->GetName().c_str());

    need_unknown_shape_partition = true;
    return SUCCESS;
}
```

**验证要点**：
- 这是**最终判定静态/动态shape的关键函数**
- 检查禁用动态shape分区标志
- 收集和分类unknown shape节点
- 根据unknown shape节点存在性决定shape类型

### 4.4 图编译阶段

#### 1. GraphBuilder::Build() - 根据shape类型选择构建路径

```cpp
// 文件：compiler/graph/build/graph_builder.cc
Status GraphBuilder::Build(ComputeGraphPtr &comp_graph, GeRootModelPtr &ge_root_model_ptr, uint64_t session_id) {
	// ...
    
    // 检查动态shape标志（关键判断点）
    // To be compatible with old process, do not verify return value temporarily.
    (void)AttrUtils::GetBool(comp_graph, ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED, is_dynamic_shape);

    // comp_graph->GetGraphUnknownFlag()是 判断属性：ATTR_NAME_GRAPH_UNKNOWN_FLAG 的
    if (is_dynamic_shape || comp_graph->GetGraphUnknownFlag()) {
        // 步骤a：构建动态shape图
        GE_CHK_STATUS_RET(
            BuildForDynamicShapeGraph(comp_graph, ge_root_model_ptr, ge_model_ptr, session_id, true),
            "[Build][DynamicShapeGraph] failed, graph:%s, session id:%lu.", 
            comp_graph->GetName().c_str(), session_id);
        
        GE_ASSERT_SUCCESS(ge_root_model_ptr->Initialize(comp_graph));
    } else {
        // 步骤b：构建静态shape图
        GE_CHK_STATUS_RET(BuildForKnownShapeGraph(comp_graph, ge_model_ptr, session_id, true),
                          "[Build][KnownShapeGraph] failed, graph:%s, session id:%lu.",
                          comp_graph->GetName().c_str(), session_id);

        GE_ASSERT_SUCCESS(ge_root_model_ptr->Initialize(comp_graph));
        ge_root_model_ptr->SetModelName(ge_model_ptr->GetName());
        ge_root_model_ptr->SetSubgraphInstanceNameToModel(comp_graph->GetName(), ge_model_ptr);
    }

    GE_DUMP(comp_graph, "AfterAssignResource");
    return SUCCESS;
}
```

**验证要点**：

- 这是**图编译阶段的关键分支点**
- 根据前面阶段设置的shape标志选择构建路径
- 动态shape和静态shape走不同的编译流程



总结：

| 阶段       | 验证函数                             | 验证内容                                                | 判断结果                      |
| ---------- | ------------------------------------ | ------------------------------------------------------- | ----------------------------- |
| **图准备** | `CheckGraphAndUpdateOriginShape()`   | 检查图结构完整性，确保输入节点shape初始化               | 输入节点shape是否完整         |
| **图准备** | `UpdateUninitializedOriginShape()`   | 初始化未初始化的shape，确保shape信息完整                | 输入/输出tensor的origin_shape |
| **图准备** | `InferShapeForPreprocess()`          | **核心shape推导阶段**，调用所有算子的InferShape函数    | 所有节点的输出shape          |
| **图准备** | `InferShapePass::InferShapeAndType()`| shape推导实现，处理推理上下文和资源依赖                | 节点shape推导状态             |
| **图拆分** | `MarkUnknownShapeNodes()`            | 收集unknown shape节点，分类unknown shape和no-tiling节点 | unknown_shape_nodes_集合      |
| **图拆分** | `IsUnknownShapeNode()`               | 判断单个节点是否为unknown shape                         | 检查4个条件                   |
| **图拆分** | `IsGraphNeedUnknownShapePartition()` | **最终判定静态/动态shape**                              | need_unknown_shape_partition  |
| **图编译** | `GraphBuilder::Build()`              | 根据shape标志选择构建路径                               | 静态/动态路径选择             |


# 二、PyTorch / torchair 场景

**整体架构关系(图模式)：pytorch ——> torch_npu ——> torchair ——> GE(GE Compiler和GE Executor) ——> npugraph_ex**



## 1. PyTorch 图捕获阶段

### 1.1 torch.compile() 参数检查

```python
# 用户代码
import torch
import torch_npu
from torchair import GeBackend
# 关键参数：dynamic=False 表示预期静态shape
compiled_model = torch.compile(
    model, 
    backend="torchair", 
    dynamic=False,  # 静态shape
    fullgraph=False
)
```

判断方法：

```python
# 检查编译配置
import torch._dynamo as dynamo
# 查看torch._dynamo配置
print(f"dynamic: {dynamo.config.dynamic}")
print(f"fullgraph: {dynamo.config.fullgraph}")
```

日志分析：

```python
# 设置环境变量启用详细日志
export TORCH_LOGS="graph_breaks,dynamo,inductor"
export TORCHDYNAMO_VERBOSE=1

# 查看日志中的关键信息
grep -i "dynamic\|shape\|graph_break" torch_*.log
```

验证要点：
- `dynamic=False` 时，预期编译为静态shape
- `dynamic=True` 时，预期编译为动态shape
- 首次 forward 的输入shape会作为固定shape

### 1.2 图捕获时的shape记录

```python
# torch._dynamo 捕获图时会记录输入shape
# 文件位置：torch/_dynamo/symbolic_convert.py
class SymbolicConvert:
    def create_graph_entry(self, inputs):
        # 记录输入shape
        for i, input_tensor in enumerate(inputs):
            input_shape = tuple(input_tensor.shape)
            self.graph.input_shapes.append(input_shape)
            print(f"Captured input {i} shape: {input_shape}")
```

日志示例：
```
[torch._dynamo] Graph captured for model: SimpleModel
[torch._dynamo] Input 0 shape: (1, 3, 224, 224)
[torch._dynamo] Graph has 5 nodes
```

## 2. TorchAir 图转换阶段

### 2.1 FX图到GE图的转换

> 增加日志以帮助分析shape值的变化过程。

```python
# 文件位置：torchair/python/torchair/_ge_concrete_graph/fx2ge_converter.py
class GeConcreteGraph(ConcreteGraphBase):
    def parse_input(self, target, args, kwargs, meta_outputs):
        """
        解析输入元数据，处理shape信息
        """
        data_index = self.graph.num_inputs
        self._fx_input_names.append(target)
        
        if is_sym(meta_outputs):
            # 关键：处理符号输入（动态shape）
            self._all_sym_input_idx[(meta_outputs).node.expr] = data_index
            data = ge.Data(
                index=data_index, 
                dtype=sym_to_ge_dtype(meta_outputs), 
                shape=[],  # 动态shape时shape为空
                placement='CPU',
                node_name=target
            )
            data.set_meta(meta_outputs)
            self._all_sym_input_data[str((meta_outputs).node.expr)] = data
            
            print(f"Symbolic input detected: {target}, dynamic shape")
            
            input_info = _GeInputInfo(
                value_type=_ValueType.TENSOR, 
                func=_ValueInput(data_index), 
                shape=[],  # 动态shape
                device_type="CPU", 
                real_shape=[]
            )
        else:
            # 处理常规张量输入
            if not isinstance(meta_outputs, torch.Tensor):
                raise AssertionError("meta_outputs must be instance of torch.Tensor")
            
            self._all_meta_tensor_input[data_index] = meta_outputs
            dtype = torch_type_to_ge_type(meta_outputs.dtype)
            shape = generate_shape_from_tensor(meta_outputs)
            real_shape = generate_real_shape_from_tensor(meta_outputs)
            
            # 检查shape是否包含动态维度
            if any(dim == -1 or dim == -2 for dim in shape):
                print(f"WARNING: Dynamic shape detected in input: {target}, shape: {shape}")
            
            placement = 'CPU' if (meta_outputs.device is None or meta_outputs.device.type == 'cpu') else 'NPU'
            data = ge.Data(index=data_index, dtype=dtype, shape=shape, placement=placement, node_name=target)
            data.set_meta(meta_outputs)
            
            input_info = _GeInputInfo(
                value_type=_ValueType.TENSOR,
                func=_TensorInput(data_index) if meta_outputs.is_contiguous() else _DiscontiguousTensorInput(data_index),
                shape=shape, 
                dim_gears=get_dim_gears(meta_outputs) or {}, 
                device_type=placement,
                real_shape=real_shape, 
                is_constant=False, 
                is_parameter=isinstance(meta_outputs, torch.nn.Parameter)
            )
        
        self._input_info_list.append(input_info)
        return input_info
```

**动态shape判断逻辑：**

```python
# 检查是否为符号输入（动态shape）
def is_symbolic_input(meta_outputs):
    return is_sym(meta_outputs)

# 检查shape是否包含动态维度标记
def has_dynamic_dims_in_shape(shape):
    return any(dim == -1 or dim == -2 for dim in shape)

# 如果是符号输入或shape包含-1/-2，则检测到动态shape
if is_symbolic_input(meta_outputs) or has_dynamic_dims_in_shape(shape):
    dynamic_shape_detected = True
    print(f"Dynamic shape detected in TorchAir conversion")
```

### 2.2 动态shape属性检测

```python
# 文件位置：torchair/python/torchair/_ge_concrete_graph/fx2ge_converter.py
class GeConcreteGraph(ConcreteGraphBase):
    @property
    def is_dynamic(self):
        """
        检测图是否包含动态shape
         
        Returns:
            bool: True if graph contains dynamic shapes, False otherwise
        """
        if hasattr(self, '_is_dynamic'):
            return self._is_dynamic
        
        # 遍历所有数据操作符
        for data_op in self.graph.op:
            if data_op.type != "Data":
                continue
            
            # 关键：检查输出描述中是否包含-1或-2（动态维度标记）
            if (-1 in data_op.output_desc[0].shape.dim) or (-2 in data_op.output_desc[0].shape.dim):
                self._is_dynamic = True
                print(f"Dynamic shape detected in Data op: {data_op.name}")
                print(f"  Shape: {data_op.output_desc[0].shape.dim}")
                return True
        
        self._is_dynamic = False
        return False
```

**动态shape判断逻辑：**

```python
# 检查GE图中的数据操作符
def check_dynamic_shape_in_ge_graph(graph):
    for data_op in graph.op:
        if data_op.type != "Data":
            continue
        
        # 检查shape中是否包含-1或-2
        if (-1 in data_op.output_desc[0].shape.dim) or (-2 in data_op.output_desc[0].shape.dim):
            return True
    
    return False

# 如果检测到-1或-2，则图被标记为动态shape
if check_dynamic_shape_in_ge_graph(self.graph):
    self._is_dynamic = True
    print("Dynamic shape: True")
```

## 后续图给到GE，流程同上

### 



