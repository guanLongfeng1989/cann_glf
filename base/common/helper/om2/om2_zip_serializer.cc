/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/helper/om2/om2_zip_serializer.h"

#include <cstring>
#include <unordered_set>
#include <map>

#include "common/ge_common/ge_types.h"
#include "common/helper/om2/json_file.h"
#include "common/helper/om2/om2_package_contants.h"
#include "common/helper/om2/zip_archive_writer.h"
#include "common/om2/om2_model_data.h"
#include "graph/utils/type_utils.h"
#include "nlohmann/json.hpp"

namespace ge {

namespace {

bool EndsWith(const std::string &str, const std::string &suffix) {
  return (str.size() >= suffix.size()) &&
         (str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0);
}

bool StartsWith(const std::string &str, const std::string &prefix) {
  return (str.size() >= prefix.size()) && (str.compare(0U, prefix.size(), prefix) == 0);
}

// ---------- Serialization helpers ----------

std::string SerializeOpAttrMapToJson(const std::map<std::string, std::map<std::string, std::string>> &op_attr_map) {
  nlohmann::json json_obj = nlohmann::json::object();

  for (const auto &[op_name, attrs] : op_attr_map) {
    nlohmann::json op_attrs = nlohmann::json::object();
    for (const auto &[attr_name, value] : attrs) {
      op_attrs[attr_name] = value;
    }
    json_obj[op_name] = op_attrs;
  }

  return json_obj.dump();
}

Status SerializeCodegenArtifacts(const gert::Om2ModelData &model_data,
                                  const std::shared_ptr<ZipArchiveWriter> &zip_writer) {
  const size_t model_index = 0UL;
  const std::string artifacts_base_dir = FormatOm2Path(OM2_RUNTIME_DIR_FORMAT, std::to_string(model_index).c_str());
  for (const auto &artifact : model_data.program_body.source_artifacts) {
    if (EndsWith(artifact.file_name, ".so")) {
      continue;
    }
    const std::string entry_name = artifacts_base_dir + artifact.file_name;
    GE_ASSERT_TRUE(zip_writer->WriteBytes(entry_name, artifact.data.data(), artifact.data.size(), true),
                   "Failed to write artifact [%s]", artifact.file_name.c_str());
  }
  if (!model_data.program_body.so_artifact.data.empty() && !model_data.program_body.so_artifact.file_name.empty()) {
    const std::string so_entry = artifacts_base_dir + model_data.program_body.so_artifact.file_name;
    GE_ASSERT_TRUE(zip_writer->WriteBytes(so_entry, model_data.program_body.so_artifact.data.data(),
                                          model_data.program_body.so_artifact.data.size(), false),
                   "Failed to write so artifact [%s]", model_data.program_body.so_artifact.file_name.c_str());
  }
  return SUCCESS;
}

Status SerializeWeightData(const gert::Om2ModelData &model_data,
                            const std::shared_ptr<ZipArchiveWriter> &zip_writer) {
  const bool has_internal_const = (model_data.constants_data.internal_weight_size > 0U);
  if (!has_internal_const || model_data.constants_data.weight_data.empty()) {
    return SUCCESS;
  }
  const size_t model_index = 0UL;
  const auto constant_file_name =
      FormatOm2Path("%s%s%zu", OM2_CONSTANTS_DIR, OM2_CONSTANTS_FILE_PREFIX, model_index);
  GE_ASSERT_TRUE(zip_writer->WriteBytes(constant_file_name, model_data.constants_data.weight_data.data(),
                                        model_data.constants_data.weight_data.size(), false));
  return SUCCESS;
}

Status SerializeConstantsConfig(const gert::Om2ModelData &model_data,
                                 const std::shared_ptr<ZipArchiveWriter> &zip_writer, const bool is_offline) {
  const size_t model_index = 0UL;
  JsonFile json_file;
  (void)json_file.Set("internal_weight_size", model_data.constants_data.internal_weight_size);
  auto const_json_object = JsonFile::json::object();
  for (const auto &const_meta : model_data.constants_data.consts) {
    std::string const_key = const_meta.op_name.empty() ? const_meta.file_name : const_meta.op_name;
    if (const_key.empty()) {
      const_key = "constant_" + std::to_string(const_meta.index);
    }
    JsonFile const_info;
    (void)const_info.Set("index", const_meta.index);
    (void)const_info.Set("type", const_meta.type);
    (void)const_info.Set("file_name", const_meta.file_name);
    if (!is_offline && const_meta.type != "INTERNAL" && !const_meta.file_path.empty()) {
      (void)const_info.Set("file_path", const_meta.file_path);
    }
    (void)const_info.Set("offset", const_meta.offset);
    (void)const_info.Set("size", const_meta.size);
    (void)const_info.Set("op_name", const_meta.op_name);
    const_json_object[const_key] = const_info.Raw();
  }
  (void)json_file.Set("consts", const_json_object);
  const std::string constants_json_str = json_file.Dump();
  const auto constants_config_path =
      FormatOm2Path(OM2_CONSTANTS_CONFIG_PATH_FORMAT, std::to_string(model_index).c_str());
  GE_ASSERT_TRUE(zip_writer->WriteBytes(constants_config_path, constants_json_str.data(),
                                        constants_json_str.size(), false));
  return SUCCESS;
}

Status SerializeKernelBinaries(const gert::Om2ModelData &model_data,
                                const std::shared_ptr<ZipArchiveWriter> &zip_writer) {
  const auto kernel_bin_dir = FormatOm2Path(OM2_KERNELS_DIR_FORMAT, "npu_arch");
  for (const auto &kb : model_data.kernel_binaries) {
    const auto entry_path = kernel_bin_dir + kb.name;
    GE_ASSERT_TRUE(zip_writer->WriteBytes(entry_path, kb.data.data(), kb.data.size(), false));
  }
  return SUCCESS;
}

Status SerializeModelMeta(const gert::Om2ModelData &model_data,
                           const std::shared_ptr<ZipArchiveWriter> &zip_writer) {
  const size_t model_index = 0UL;
  JsonFile model_meta_info;
  auto input_json_array = JsonFile::json::array();
  for (const auto &desc : model_data.model_meta.input_desc) {
    JsonFile input_info;
    (void)input_info.Set("name", desc.GetName());
    (void)input_info.Set("index", desc.GetIndex());
    (void)input_info.Set("shape", desc.GetShape());
    (void)input_info.Set("shape_v2", desc.GetShapeV2());
    (void)input_info.Set("data_type", TypeUtils::DataTypeToSerialString(desc.GetDataType()));
    (void)input_info.Set("format", TypeUtils::FormatToSerialString(desc.GetFormat()));
    (void)input_info.Set("size", desc.GetSize());
    (void)input_info.Set("shape_range", desc.GetShapeRange());
    (void)input_info.Set("origin_input_dims", desc.GetOriginInputDims());
    input_json_array.push_back(input_info.Raw());
  }

  auto output_json_array = JsonFile::json::array();
  for (const auto &desc : model_data.model_meta.output_desc) {
    JsonFile output_info;
    (void)output_info.Set("name", desc.GetName());
    (void)output_info.Set("index", desc.GetIndex());
    (void)output_info.Set("shape", desc.GetShape());
    (void)output_info.Set("data_type", TypeUtils::DataTypeToSerialString(desc.GetDataType()));
    (void)output_info.Set("format", TypeUtils::FormatToSerialString(desc.GetFormat()));
    (void)output_info.Set("size", desc.GetSize());
    (void)output_info.Set("shape_range", desc.GetShapeRange());
    output_json_array.push_back(output_info.Raw());
  }

  (void)model_meta_info.Set("inputs", input_json_array);
  (void)model_meta_info.Set("outputs", output_json_array);
  (void)model_meta_info.Set("dynamic_output_shape", model_data.model_meta.dynamic_output_shape);
  (void)model_meta_info.Set("dynamic_batch_info", model_data.model_meta.dynamic_batch_info);
  (void)model_meta_info.Set("user_designate_shape_order", model_data.model_meta.user_designate_shape_order);
  (void)model_meta_info.Set("dynamic_type", model_data.model_meta.dynamic_type);
  (void)model_meta_info.Set("work_size", model_data.model_meta.work_size);
  (void)model_meta_info.Set("zero_copy_size", model_data.model_meta.zero_copy_size);
  (void)model_meta_info.Set("name", model_data.model_meta.model_name);
  (void)model_meta_info.Set("root_graph_name", model_data.model_meta.root_graph_name);

  const auto model_meta_info_str = model_meta_info.Dump();
  const auto model_meta_entry_path =
      FormatOm2Path(OM2_MODEL_META_PATH_FORMAT, std::to_string(model_index).c_str());
  GE_ASSERT_TRUE(zip_writer->WriteBytes(model_meta_entry_path, model_meta_info_str.data(),
                                        model_meta_info_str.size(), false));
  return SUCCESS;
}

Status SerializeDebugInfo(const gert::Om2ModelData &model_data,
                           const std::shared_ptr<ZipArchiveWriter> &zip_writer) {
  const size_t model_index = 0UL;
  // op_attr.json
  const auto op_attr_json_str = model_data.debug_info.op_attr_map.empty()
      ? std::string("{}")
      : SerializeOpAttrMapToJson(model_data.debug_info.op_attr_map);
  const auto op_attr_entry_path =
      FormatOm2Path(OM2_OP_ATTR_PATH_FORMAT, std::to_string(model_index).c_str());
  GE_ASSERT_TRUE(
      zip_writer->WriteBytes(op_attr_entry_path, op_attr_json_str.data(), op_attr_json_str.size(), false));

  // onnx pbtxt
  GE_ASSERT_TRUE(zip_writer->WriteBytes(model_data.debug_info.onnx_entry_name,
                                        model_data.debug_info.onnx_graph_pbtxt.data(),
                                        model_data.debug_info.onnx_graph_pbtxt.size(), true));

  // ge proto txt
  GE_ASSERT_TRUE(zip_writer->WriteBytes(model_data.debug_info.ge_proto_entry_name,
                                        model_data.debug_info.ge_proto_txt.data(),
                                        model_data.debug_info.ge_proto_txt.size(), true));
  return SUCCESS;
}

Status SerializeManifest(const gert::Om2ModelData &model_data,
                          const std::shared_ptr<ZipArchiveWriter> &zip_writer) {
  const auto manifest_str = model_data.manifest.Dump();
  GE_ASSERT_TRUE(zip_writer->WriteBytes(OM2_MANIFEST_PATH, manifest_str.data(), manifest_str.size(), false));
  return SUCCESS;
}

// ---------- Deserialization helpers ----------

Status ExtractEntryToString(const SimpleZipArchiveReader &reader, const std::string &entry_name,
                            std::string &out) {
  size_t buffer_size = 0U;
  const auto buffer = reader.ExtractToMem(entry_name, buffer_size);
  GE_ASSERT_NOTNULL(buffer, "[OM2] Failed to extract entry %s", entry_name.c_str());
  GE_ASSERT_TRUE(buffer_size > 0U, "[OM2] Empty archive entry %s", entry_name.c_str());
  out.assign(reinterpret_cast<const char *>(buffer.get()), buffer_size);
  return SUCCESS;
}

Status ExtractEntryToBytes(const SimpleZipArchiveReader &reader, const std::string &entry_name,
                           std::vector<uint8_t> &out) {
  size_t buffer_size = 0U;
  const auto buffer = reader.ExtractToMem(entry_name, buffer_size);
  GE_ASSERT_NOTNULL(buffer, "[OM2] Failed to extract entry %s", entry_name.c_str());
  GE_ASSERT_TRUE(buffer_size > 0U, "[OM2] Empty archive entry %s", entry_name.c_str());
  out.assign(buffer.get(), buffer.get() + buffer_size);
  return SUCCESS;
}

Status ParseTensorDescFromJson(const JsonFile::json &j, ge::Om2TensorDesc &desc) {
  std::string name;
  if (j.contains("name")) {
    name = j["name"].get<std::string>();
    desc.SetName(name);
  }
  if (j.contains("shape")) {
    desc.SetShape(j["shape"].get<std::vector<int64_t>>());
  }
  if (j.contains("data_type")) {
    desc.SetDataType(TypeUtils::SerialStringToDataType(j["data_type"].get<std::string>()));
  }
  if (j.contains("format")) {
    desc.SetFormat(TypeUtils::SerialStringToFormat(j["format"].get<std::string>()));
  }
  if (j.contains("size")) {
    desc.SetSize(j["size"].get<size_t>());
  }
  if (j.contains("shape_range")) {
    desc.SetShapeRange(j["shape_range"].get<std::vector<std::pair<int64_t, int64_t>>>());
  }
  if (j.contains("index")) {
    desc.SetIndex(j["index"].get<int32_t>());
  }
  if (j.contains("shape_v2")) {
    desc.SetShapeV2(j["shape_v2"].get<std::vector<int64_t>>());
  }
  if (j.contains("origin_input_dims")) {
    desc.SetOriginInputDims(j["origin_input_dims"].get<std::vector<int64_t>>());
  }
  return SUCCESS;
}

std::string DetectBaseNamePrefix(const std::vector<std::string> &entries) {
  for (const auto &entry : entries) {
    if (EndsWith(entry, "/manifest.json")) {
      return entry.substr(0U, entry.size() - std::string("manifest.json").size());
    }
    if (entry == "manifest.json") {
      return "";
    }
  }
  return "";
}

Status DeserializeCodegenArtifacts(const SimpleZipArchiveReader &reader,
                                    const std::vector<std::string> &entries,
                                    gert::Om2ModelData &model_data) {
  const std::string base_prefix = DetectBaseNamePrefix(entries);
  const std::string runtime_prefix = base_prefix + "data/model_0/runtime/";
  for (const auto &entry : entries) {
    if (!StartsWith(entry, runtime_prefix)) {
      continue;
    }
    const std::string file_name = entry.substr(runtime_prefix.size());
    if (file_name.empty()) {
      continue;
    }
    Om2CodegenArtifact artifact;
    artifact.file_name = file_name;
    if (EndsWith(file_name, ".so")) {
      // .so 是二进制文件，必须用二进制提取，不能用文本方式
      size_t buffer_size = 0U;
      const auto buffer = reader.ExtractToMem(entry, buffer_size);
      GE_ASSERT_NOTNULL(buffer, "[OM2] Failed to extract .so entry %s", entry.c_str());
      GE_ASSERT_TRUE(buffer_size > 0U, "[OM2] Empty .so archive entry %s", entry.c_str());

      // 将二进制数据直接存储到 artifact.data 中
      artifact.data = std::string(reinterpret_cast<const char *>(buffer.get()), buffer_size);
      model_data.program_body.so_artifact = std::move(artifact);
      GELOGI("[OM2] Extracted .so file: %s, size: %zu bytes", file_name.c_str(), buffer_size);
    } else {
      std::string content;
      GE_ASSERT_SUCCESS(ExtractEntryToString(reader, entry, content));
      artifact.data = std::move(content);
      model_data.program_body.source_artifacts.push_back(std::move(artifact));
    }
  }
  return SUCCESS;
}

Status DeserializeWeightData(const SimpleZipArchiveReader &reader,
                              const std::vector<std::string> &entries,
                              gert::Om2ModelData &model_data) {
  const std::string base_prefix = DetectBaseNamePrefix(entries);
  const std::string weight_prefix = base_prefix + std::string(OM2_CONSTANTS_DIR) + OM2_CONSTANTS_FILE_PREFIX;
  for (const auto &entry : entries) {
    if (StartsWith(entry, weight_prefix) && !EndsWith(entry, ".json")) {
      GE_ASSERT_SUCCESS(ExtractEntryToBytes(reader, entry, model_data.constants_data.weight_data));
      return SUCCESS;
    }
  }
  return SUCCESS;
}

Status DeserializeConstantsConfig(const SimpleZipArchiveReader &reader,
                                   const std::vector<std::string> &entries,
                                   gert::Om2ModelData &model_data) {
  const std::string base_prefix = DetectBaseNamePrefix(entries);
  const std::string constants_dir = base_prefix + std::string(OM2_CONSTANTS_DIR);
  for (const auto &entry : entries) {
    if (!StartsWith(entry, constants_dir) || !EndsWith(entry, "_constants_config.json")) {
      continue;
    }
    std::string json_str;
    GE_ASSERT_SUCCESS(ExtractEntryToString(reader, entry, json_str));
    const JsonFile json_file(reinterpret_cast<const uint8_t *>(json_str.data()), json_str.size());
    GE_ASSERT_TRUE(json_file.IsValid(), "[OM2] Invalid constants config JSON from entry %s", entry.c_str());

    size_t internal_weight_size = 0U;
    (void)json_file.Get("internal_weight_size", internal_weight_size);
    model_data.constants_data.internal_weight_size = internal_weight_size;

    JsonFile::json consts_json;
    if (json_file.Get("consts", consts_json) && consts_json.is_object()) {
      for (auto &[key, val] : consts_json.items()) {
        (void) key;
        Om2ConstMeta meta;
        if (val.contains("index")) {
          meta.index = val["index"].get<size_t>();
        }
        if (val.contains("type")) {
          meta.type = val["type"].get<std::string>();
        }
        if (val.contains("file_name")) {
          meta.file_name = val["file_name"].get<std::string>();
        }
        if (val.contains("file_path")) {
          meta.file_path = val["file_path"].get<std::string>();
        }
        if (val.contains("offset")) {
          meta.offset = val["offset"].get<int64_t>();
        }
        if (val.contains("size")) {
          meta.size = val["size"].get<int64_t>();
        }
        if (val.contains("op_name")) {
          meta.op_name = val["op_name"].get<std::string>();
        }
        model_data.constants_data.consts.push_back(meta);
      }
    }
    break;  // Only one constants config expected
  }
  return SUCCESS;
}

Status DeserializeKernelBinaries(const SimpleZipArchiveReader &reader,
                                  const std::vector<std::string> &entries,
                                  gert::Om2ModelData &model_data) {
  const std::string base_prefix = DetectBaseNamePrefix(entries);
  const std::string kernel_prefix = base_prefix + FormatOm2Path(OM2_KERNELS_DIR_FORMAT, "npu_arch");
  for (const auto &entry : entries) {
    if (!StartsWith(entry, kernel_prefix)) {
      continue;
    }
    const std::string name = entry.substr(kernel_prefix.size());
    if (name.empty()) {
      continue;
    }
    gert::Om2KernelBinary kb;
    kb.name = name;
    GE_ASSERT_SUCCESS(ExtractEntryToBytes(reader, entry, kb.data));
    model_data.kernel_binaries.push_back(std::move(kb));
  }
  return SUCCESS;
}

Status DeserializeModelMeta(const SimpleZipArchiveReader &reader,
                             const std::vector<std::string> &entries,
                             gert::Om2ModelData &model_data) {
  const std::string base_prefix = DetectBaseNamePrefix(entries);
  const std::string meta_entry = base_prefix + FormatOm2Path(OM2_MODEL_META_PATH_FORMAT, "0");
  std::string json_str;
  bool found = false;
  for (const auto &entry : entries) {
    if (entry == meta_entry) {
      GE_ASSERT_SUCCESS(ExtractEntryToString(reader, entry, json_str));
      found = true;
      break;
    }
  }
  if (!found) {
    GELOGW("[OM2] model_meta.json not found in ZIP archive");
    return SUCCESS;
  }

  const JsonFile json_file(reinterpret_cast<const uint8_t *>(json_str.data()), json_str.size());
  GE_ASSERT_TRUE(json_file.IsValid(), "[OM2] Invalid model_meta.json");

  JsonFile::json inputs_json;
  if (json_file.Get("inputs", inputs_json) && inputs_json.is_array()) {
    for (const auto &input_j : inputs_json) {
      Om2TensorDesc desc;
      GE_ASSERT_SUCCESS(ParseTensorDescFromJson(input_j, desc));
      GE_ASSERT_TRUE(!desc.GetShapeV2().empty(),
                     "[OM2] model_meta.json input '%s' missing shape_v2", desc.GetName().c_str());
      model_data.model_meta.input_desc.push_back(desc);
      if (!desc.GetOriginInputDims().empty()) {
        model_data.model_meta.origin_input_dims.push_back(desc.GetOriginInputDims());
      }
    }
    for (const auto &desc : model_data.model_meta.input_desc) {
      Om2TensorDesc desc_v2 = desc;
      desc_v2.SetShape(desc.GetShapeV2());
      model_data.model_meta.input_desc_v2.push_back(desc_v2);
    }
  }

  JsonFile::json outputs_json;
  if (json_file.Get("outputs", outputs_json) && outputs_json.is_array()) {
    for (const auto &output_j : outputs_json) {
      Om2TensorDesc desc;
      GE_ASSERT_SUCCESS(ParseTensorDescFromJson(output_j, desc));
      model_data.model_meta.output_desc.push_back(desc);
    }
    model_data.model_meta.output_desc_v2 = model_data.model_meta.output_desc;
  }

  (void)json_file.Get("dynamic_output_shape", model_data.model_meta.dynamic_output_shape);
  (void)json_file.Get("dynamic_batch_info", model_data.model_meta.dynamic_batch_info);
  (void)json_file.Get("user_designate_shape_order", model_data.model_meta.user_designate_shape_order);
  (void)json_file.Get("dynamic_type", model_data.model_meta.dynamic_type);
  (void)json_file.Get("work_size", model_data.model_meta.work_size);
  (void)json_file.Get("zero_copy_size", model_data.model_meta.zero_copy_size);
  (void)json_file.Get("name", model_data.model_meta.model_name);
  (void)json_file.Get("root_graph_name", model_data.model_meta.root_graph_name);

  return SUCCESS;
}

Status DeserializeJsonToOpAttrMap(const std::string &json_str,
                                   std::map<std::string, std::map<std::string, std::string>> &op_attr_map) {
  try {
    nlohmann::json json_obj = nlohmann::json::parse(json_str);

    if (!json_obj.is_object()) {
      GELOGW("[OM2] op_attr.json root is not an object");
      return ge::FAILED;
    }

    for (auto &[op_name, attrs] : json_obj.items()) {
      if (!attrs.is_object()) {
        GELOGW("[OM2] op_attr for %s is not an object", op_name.c_str());
        continue;
      }

      std::map<std::string, std::string> op_attrs;
      for (auto &[attr_name, value] : attrs.items()) {
        if (value.is_string()) {
          op_attrs[attr_name] = value.get<std::string>();
        } else {
          op_attrs[attr_name] = value.dump();
        }
      }
      op_attr_map[op_name] = op_attrs;
    }

    return ge::SUCCESS;
  } catch (const nlohmann::json::exception &e) {
    GELOGE(ge::FAILED, "[OM2] Failed to parse op_attr.json: %s", e.what());
    return ge::FAILED;
  }
}

Status DeserializeDebugInfo(const SimpleZipArchiveReader &reader,
                             const std::vector<std::string> &entries,
                             gert::Om2ModelData &model_data) {
  const std::string base_prefix = DetectBaseNamePrefix(entries);
  const std::string op_attr_entry = base_prefix + FormatOm2Path(OM2_OP_ATTR_PATH_FORMAT, "0");
  for (const auto &entry : entries) {
    if (entry == op_attr_entry) {
      std::string json_str;
      GE_ASSERT_SUCCESS(ExtractEntryToString(reader, entry, json_str));
      if (DeserializeJsonToOpAttrMap(json_str, model_data.debug_info.op_attr_map) != SUCCESS) {
        GELOGW("[OM2] Failed to parse op_attr.json, using empty map");
        model_data.debug_info.op_attr_map.clear();
      }
      break;
    }
  }

  // Find onnx pbtxt and ge proto txt entries under debug/ directory
  const std::string debug_prefix = base_prefix + "data/model_0/debug/";
  for (const auto &entry : entries) {
    if (!StartsWith(entry, debug_prefix)) {
      continue;
    }
    if (EndsWith(entry, ".pbtxt") && entry.find("ge_onnx_") != std::string::npos) {
      GE_ASSERT_SUCCESS(ExtractEntryToString(reader, entry, model_data.debug_info.onnx_graph_pbtxt));
      model_data.debug_info.onnx_entry_name = entry;
    } else if (EndsWith(entry, ".txt") && entry.find("ge_proto_") != std::string::npos) {
      GE_ASSERT_SUCCESS(ExtractEntryToString(reader, entry, model_data.debug_info.ge_proto_txt));
      model_data.debug_info.ge_proto_entry_name = entry;
    }
  }
  return SUCCESS;
}

Status DeserializeManifest(const SimpleZipArchiveReader &reader,
                            const std::vector<std::string> &entries,
                            gert::Om2ModelData &model_data) {
  const std::string base_prefix = DetectBaseNamePrefix(entries);
  const std::string manifest_path = base_prefix + std::string(OM2_MANIFEST_PATH);
  for (const auto &entry : entries) {
    if (entry == manifest_path) {
      std::string json_str;
      GE_ASSERT_SUCCESS(ExtractEntryToString(reader, entry, json_str));
      model_data.manifest =
          JsonFile(reinterpret_cast<const uint8_t *>(json_str.data()), json_str.size());
      return SUCCESS;
    }
  }
  GELOGW("[OM2] manifest.json not found in ZIP archive");
  return SUCCESS;
}
}  // namespace

// ---------- Om2ZipSerializer ----------

Status Om2ZipSerializer::Serialize(const gert::Om2ModelData &model_data, ModelBufferData &model,
                                   const bool is_offline, const std::string &writer_path) {
  GELOGI("[OM2] Begin to serialize Om2ModelData to ZIP");
  const std::string path = writer_path.empty() ? "om2_model" : writer_path;
  auto zip_writer = std::make_shared<ZipArchiveWriter>(path);
  GE_ASSERT_NOTNULL(zip_writer);
  GE_ASSERT_TRUE(zip_writer->IsMemFileOpened());

  GE_ASSERT_SUCCESS(SerializeCodegenArtifacts(model_data, zip_writer));
  GE_ASSERT_SUCCESS(SerializeWeightData(model_data, zip_writer));
  GE_ASSERT_SUCCESS(SerializeConstantsConfig(model_data, zip_writer, is_offline));
  GE_ASSERT_SUCCESS(SerializeKernelBinaries(model_data, zip_writer));
  GE_ASSERT_SUCCESS(SerializeModelMeta(model_data, zip_writer));
  GE_ASSERT_SUCCESS(SerializeDebugInfo(model_data, zip_writer));
  GE_ASSERT_SUCCESS(SerializeManifest(model_data, zip_writer));

  GE_ASSERT_TRUE(zip_writer->SaveModelData(model, is_offline));
  GELOGI("[OM2] Successfully serialized Om2ModelData to ZIP");
  return SUCCESS;
}

// ---------- Om2ZipDeserializer ----------

Status Om2ZipDeserializer::Deserialize(const ModelBufferData &model, gert::Om2ModelData &model_data) {
  GELOGI("[OM2] Begin to deserialize ZIP to Om2ModelData");
  GE_ASSERT_NOTNULL(model.data, "[OM2] Model buffer data is null");
  GE_ASSERT_TRUE(model.length > 0U, "[OM2] Model buffer length is 0");

  SimpleZipArchiveReader reader(model.data.get(), static_cast<size_t>(model.length));
  GE_ASSERT_TRUE(reader.IsGood(), "[OM2] Failed to open OM2 ZIP archive for deserialization");

  const auto entries = reader.ListFiles();
  GE_ASSERT_TRUE(!entries.empty(), "[OM2] ZIP archive is empty");

  GE_ASSERT_SUCCESS(DeserializeCodegenArtifacts(reader, entries, model_data));
  GE_ASSERT_SUCCESS(DeserializeWeightData(reader, entries, model_data));
  GE_ASSERT_SUCCESS(DeserializeConstantsConfig(reader, entries, model_data));
  GE_ASSERT_SUCCESS(DeserializeKernelBinaries(reader, entries, model_data));
  GE_ASSERT_SUCCESS(DeserializeModelMeta(reader, entries, model_data));
  GE_ASSERT_SUCCESS(DeserializeDebugInfo(reader, entries, model_data));
  GE_ASSERT_SUCCESS(DeserializeManifest(reader, entries, model_data));

  GELOGI("[OM2] Successfully deserialized ZIP to Om2ModelData");
  return SUCCESS;
}

}  // namespace ge
