#ifndef HCCL_TYPES_H_
#define HCCL_TYPES_H_
#include <cstdint>
typedef enum HcclResult { HCCL_SUCCESS = 0, HCCL_ERROR = 1 } HcclResult;
typedef enum HcclDataType { HCCL_DATA_TYPE_INT8 = 0, HCCL_DATA_TYPE_FLOAT = 1 } HcclDataType;
typedef uint32_t u32;
typedef uint64_t u64;
#endif
