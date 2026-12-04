#pragma once

#include <Arduino.h>

constexpr int NUM_GESTURE_CLASSES = 15;

const char* const GESTURE_LABELS[NUM_GESTURE_CLASSES] = {
  "backward",
  "checkmark",
  "down",
  "forward",
  "jump",
  "left",
  "leftcircle",
  "punch",
  "right",
  "rightcircle",
  "rotateleft",
  "rotateright",
  "shake",
  "up",
  "x"
};
