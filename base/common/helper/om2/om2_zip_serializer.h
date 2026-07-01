#ifndef OM2_ZIP_SERIALIZER_H
#define OM2_ZIP_SERIALIZER_H

#include <string>
#include <vector>
#include <cstdint>

#include "ge/ge_ir_build.h"
#include "framework/common/ge_types.h"
#include "common/om2/om2_model_data.h"

namespace ge {

class Om2ZipSerializer {
 public:
  static Status Serialize(const gert::Om2ModelData &model_data, ModelBufferData &model, bool is_offline,
                          const std::string &writer_path = "");
};

class Om2ZipDeserializer {
 public:
  static Status Deserialize(const ModelBufferData &model, gert::Om2ModelData &model_data);
};

}  // namespace ge

#endif  // OM2_ZIP_SERIALIZER_H
