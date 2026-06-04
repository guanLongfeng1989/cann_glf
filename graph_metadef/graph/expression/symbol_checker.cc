/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "attribute_group/attr_group_shape_env.h"
#include "graph/symbolizer/symbolic.h"
#include "common/checker.h"

namespace ge {
namespace sym {
bool ExpectSymbolEq(const Expression &e0, const Expression &e1,
    const char_t *file, const int64_t line) {
  GE_ASSERT_NOTNULL(file);
  bool res = ExpectSymbolBool(sym::Eq(e0, e1), file, line);
  if (res) {
    GE_ASSERT_SUCCESS(GetCurShapeEnvContext()->AppendReplacement(e0, e1),
        "[%s:%lld] Append symbol equivalence %s to %s failed",
        file, line, e0.Serialize().get(), e1.Serialize().get());
  }
  return res;
}

bool ExpectSymbolNe(const Expression &e0, const Expression &e1,
    const char_t *file, const int64_t line) {
  GE_ASSERT_NOTNULL(file);
  bool res = ExpectSymbolBool(sym::Ne(e0, e1), file, line);
  if (!res) {
    GE_ASSERT_SUCCESS(GetCurShapeEnvContext()->AppendReplacement(e0, e1),
        "[%s:%lld] Append symbol equivalence %s to %s failed",
        file, line, e0.Serialize().get(), e1.Serialize().get());
  }
  return res;
}

bool ExpectSymbolBool(const Expression &expr, const char_t *file, const int64_t line) {
  GE_ASSERT_NOTNULL(file);
  GE_ASSERT_TRUE(expr.IsBooleanExpr(), "Only boolean expr can be use to check symbol, expr: %s",
      expr.Serialize().get());
  if (expr.IsConstExpr()) {
    bool const_value = false;
    if (!expr.GetConstValue(const_value)) {
      GELOGE(ge::FAILED, "GetConstValue failed for const expr: %s", expr.Serialize().get());
      return false;
    }
    return const_value;
  }
  if (GetCurShapeEnvContext() == nullptr) {
    GELOGW("Shape env is nullptr, cannot check symbol, expr: %s", expr.Serialize().get());
    return false;
  }
  bool hint_value = false;
  bool get_hint_ret = expr.GetHint(hint_value);
  auto ctx = GetCurShapeEnvContext();
  if (ctx != nullptr) {
    auto free_symbols = expr.FreeSymbols();
    std::string sym_diag;
    for (const auto &sym : free_symbols) {
      auto evaluated = ctx->EvaluateExpr(sym);
      sym_diag += ", sym=" + std::string(sym.Serialize().get()) +
                  " eval=" + std::string(evaluated.Serialize().get()) +
                  " isConst=" + std::to_string(evaluated.IsConstExpr());
    }
    GELOGI("[SYM_DIAG] expr=%s, getHint=%d, hint_value=%d, file=%s:%ld%s",
           expr.Serialize().get(), get_hint_ret, static_cast<int>(hint_value), file, line,
           sym_diag.c_str());
  }
  if (!get_hint_ret) {
    GELOGE(ge::FAILED, "GetHint failed for expr: %s", expr.Serialize().get());
    return false;
  }
  if (hint_value) {
    GE_ASSERT_SUCCESS(ctx->AppendSymbolCheckInfo(expr.Simplify(), file, line));
  } else {
    GE_ASSERT_SUCCESS(ctx->AppendSymbolCheckInfo(sym::Not(expr.Simplify()), file, line));
  }
  return hint_value;
}
  
bool AssertSymbolEq(const Expression &e0, const Expression &e1,
    const char_t *file, const int64_t line) {
  GE_ASSERT_NOTNULL(file);
  GE_ASSERT_TRUE(AssertSymbolBool(ge::sym::Eq(e0, e1), file, line));
  GE_ASSERT_SUCCESS(GetCurShapeEnvContext()->AppendReplacement(e0, e1),
      "[%s:%lld] Append symbol equivalence %s to %s failed",
      file, line, e0.Serialize().get(), e1.Serialize().get());
  return true;
}
  
bool AssertSymbolBool(const Expression &expr, const char_t *file, const int64_t line) {
  GE_ASSERT_NOTNULL(file);
  GE_ASSERT_TRUE(expr.IsBooleanExpr(), "[%s:%lld] Only boolean expr can be used to assert, expr: %s",
      file, line, expr.Serialize().get());
  if (expr.IsConstExpr()) {
    bool const_value = false;
    if (!expr.GetConstValue(const_value)) {
      GELOGE(ge::FAILED, "GetConstValue failed for const expr: %s", expr.Serialize().get());
      return false;
    }
    GE_ASSERT_TRUE(const_value, "[%s:%lld] Assert %s failed",
        file, line, expr.Serialize().get());
    return const_value;
  }
  if (GetCurShapeEnvContext() == nullptr) {
    GELOGW("Shape env is nullptr, cannot check symbol, expr: %s", expr.Serialize().get());
    return false;
  }
  bool hint_value = false;
  if (!expr.GetHint(hint_value)) {
    GELOGE(ge::FAILED, "GetHint failed for expr: %s", expr.Serialize().get());
    return false;
  }
  GE_ASSERT_TRUE(hint_value, "[%s:%lld] Assert %s failed", file, line, expr.Serialize().get());
  GE_ASSERT_SUCCESS(GetCurShapeEnvContext()->AppendSymbolAssertInfo(expr.Simplify(), file, line));
  return true;
}
}
}