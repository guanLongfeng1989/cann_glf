#pragma once
#include <cstddef>
#include <cstdint>

// Fill random FP32 data to host buffer
void FillRandomFloat(void* hostPtr, size_t count, float minVal = -1.0f, float maxVal = 1.0f);

// Fill random FP16 data to host buffer
void FillRandomFloat16(void* hostPtr, size_t count, float minVal = -1.0f, float maxVal = 1.0f);

// Fill random INT8 data to host buffer
void FillRandomInt8(void* hostPtr, size_t count, int8_t minVal = -127, int8_t maxVal = 127);

// Fill random BF16 data to host buffer
void FillRandomBFloat16(void* hostPtr, size_t count, float minVal = -1.0f, float maxVal = 1.0f);

// Zero fill
void FillZeros(void* hostPtr, size_t size);
