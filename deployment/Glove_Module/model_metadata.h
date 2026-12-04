#pragma once

#include <Arduino.h>

constexpr int MODEL_INPUT_FEATURES = 252;
constexpr int MODEL_OUTPUT_CLASSES = 15;

constexpr float MODEL_INPUT_SCALE = 0.0691543146968f;
constexpr int MODEL_INPUT_ZERO_POINT = -5;

constexpr float MODEL_OUTPUT_SCALE = 0.00390625f;
constexpr int MODEL_OUTPUT_ZERO_POINT = -128;
