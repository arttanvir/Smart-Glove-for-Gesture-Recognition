#include <Arduino.h>
#include <math.h>
#include "Arduino_BMI270_BMM150.h"
#include <ArduinoBLE.h>

// TENSORFLOW LITE MICRO
#include <TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Model files from converted full scale model
#include "model_int8.h"
#include "feat_mean.h"
#include "feat_scale.h"
#include "labels.h"
#include "model_metadata.h"


// SETTINGS defualt is NORMAL_COLLECTION any pitch and roll allowed
// Rotated_collection fixed minimum pitch and roll angle only used when manual testing
constexpr uint32_t SAMPLE_INTERVAL_US = 10000UL;  // 100 Hz
enum CollectionMode {
  NORMAL_COLLECTION,
  ROTATED_COLLECTION
};

constexpr CollectionMode COLLECTION_MODE = NORMAL_COLLECTION;
constexpr int TOTAL_SETS = 10;
constexpr int SETS_PER_ROTATED_GROUP = 4;
constexpr int OUTPUT_SAMPLES = 60;
constexpr int PRE_TRIGGER_SAMPLES = 15;
constexpr int START_CONFIRM_SAMPLES = 8;

// Within the 8-sample confirmation window, at least 7 samples must
// show meaningful motion
constexpr int START_ACTIVE_SAMPLES_REQUIRED = 7;

constexpr float START_WINDOW_ACTIVE_THRESHOLD_G = 0.08f;

constexpr float START_MEAN_VECTOR_THRESHOLD_G = 0.08f;
constexpr int END_CONFIRM_SAMPLES = 15;
constexpr int MIN_TOTAL_CAPTURE_SAMPLES = 60;
constexpr int MAX_TOTAL_CAPTURE_SAMPLES = 200;

// Normal collection allows the complete angle range.
constexpr float NORMAL_PITCH_MIN_DEG = -90.0f;
constexpr float NORMAL_PITCH_MAX_DEG = 90.0f;
constexpr float NORMAL_ROLL_MIN_DEG = -90.0f;
constexpr float NORMAL_ROLL_MAX_DEG = 90.0f;

// Rotated collection
constexpr float HIGH_ANGLE_MIN_DEG = 45.0f;
constexpr float HIGH_ANGLE_MAX_DEG = 65.0f;
constexpr float NEUTRAL_ANGLE_MIN_DEG = -15.0f;
constexpr float NEUTRAL_ANGLE_MAX_DEG = 15.0f;

// This checks if the hand orientation is changed too much from last calibration
constexpr float REALIGN_ANGLE_CHANGE_DEG = 6.0f;
constexpr float READY_MOVEMENT_THRESHOLD_G = 0.035f;
// Accelerometer pitch/roll is taken only when total acceleration is around 1g (0.9 to 1.1)
constexpr float ANGLE_GRAVITY_MIN_G = 0.90f;
constexpr float ANGLE_GRAVITY_MAX_G = 1.10f;
// Low-pass rate used to follow slow gravity-direction changes while READY.
constexpr float CONTINUOUS_ALIGNMENT_ALPHA = 0.10f;
// A new alignment reference is accepted only after 8 consecutive stationary samples
constexpr int STATIONARY_CONFIRM_SAMPLES = 8;
// Maximum raw-vector change between consecutive samples while calibration while considering
// the sensor stationary.
constexpr float STATIONARY_VECTOR_DELTA_G = 0.035f;
// Start uses the RAW vector distance from the latest confirmed stationary
// gravity reference.
// End still uses the absolute RAW magnitude change from 1 g
constexpr float START_THRESHOLD_G = 0.35f;
constexpr float END_THRESHOLD_G = 0.075f;

constexpr uint32_t STABLE_HOLD_MS = 500UL;
constexpr uint32_t CALIBRATION_HOLD_MS = 250UL;
// Trigger is disabled for 500 ms immediately after initial calibration.
constexpr uint32_t READY_TRIGGER_LOCKOUT_MS = 500UL;
constexpr uint32_t POST_TX_WAIT_MS = 700UL;
constexpr uint32_t COOLDOWN_MS = 1000UL;
constexpr uint32_t ROW_DELAY_MS = 14UL;

// DEPLOYMENT SETTINGS
// Prediction is accepted only at or above this probability.
constexpr float CONFIDENCE_THRESHOLD = 0.75f;

constexpr size_t TENSOR_ARENA_SIZE = 120 * 1024;

// Battery measurement on A0
constexpr int BATTERY_PIN = A0;
constexpr int BATTERY_ADC_BITS = 12;
constexpr float BATTERY_ADC_REFERENCE_V = 3.30f;
constexpr float BATTERY_DIVIDER_RATIO = 2.00f;
constexpr float BATTERY_EMPTY_V = 3.30f;
constexpr float BATTERY_FULL_V = 4.20f;
constexpr int BATTERY_AVERAGE_READS = 10;

constexpr float ML_PEAK_PROMINENCE_G = 0.10f;
constexpr int ML_PEAK_DISTANCE_SAMPLES = 4;
constexpr float ML_POSITIVE_PEAK_HEIGHT_G = 0.04f;
constexpr float ML_NEGATIVE_PEAK_DEPTH_G = 0.04f;
constexpr float ML_SIGN_THRESHOLD_G = 0.025f;

// bluethooth BLE
constexpr char DEVICE_NAME[] = "Nano33BLE_Gesture";
constexpr char SERVICE_UUID[] = "12345678-1234-5678-1234-56789abcdef0";
constexpr char DATA_UUID[] = "12345678-1234-5678-1234-56789abcdef1";

BLEService service(SERVICE_UUID);
BLEStringCharacteristic dataChar(DATA_UUID, BLERead | BLENotify, 180);

extern int completedSets;

struct OrientationTarget {
  const char* name;
  float pitchMin;
  float pitchMax;
  float rollMin;
  float rollMax;
};

struct Sample {
  uint32_t t;
  float ax, ay, az;  // raw accelerometer data
  float rx, ry, rz;  // gravity-aligned accelerometer data
};

Sample pre[PRE_TRIGGER_SAMPLES];
Sample captured[MAX_TOTAL_CAPTURE_SAMPLES];
Sample outputData[OUTPUT_SAMPLES];

int preHead = 0;
int preCount = 0;
int capturedCount = 0;
int completedSets = 0;
int startCount = 0;
int startActiveCount = 0;
float startSumX = 0.0f;
float startSumY = 0.0f;
float startSumZ = 0.0f;
int endCount = 0;

//ML GLOBALS
const tflite::Model* tflModel = nullptr;
tflite::AllOpsResolver tflResolver;
alignas(16) uint8_t tensorArena[TENSOR_ARENA_SIZE];
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* inputTensor = nullptr;
TfLiteTensor* outputTensor = nullptr;
bool mlReady = false;

float mlFeatures[MODEL_INPUT_FEATURES];

uint32_t stateStarted = 0;
uint32_t stableStarted = 0;
uint32_t calibStarted = 0;
uint32_t nextSampleUs = 0;

float calibX = 0.0f;
float calibY = 0.0f;
float calibZ = 0.0f;
int calibN = 0;


float gravityEstimateX = 0.0f;
float gravityEstimateY = 0.0f;
float gravityEstimateZ = 1.0f;


float lastStationaryX = 0.0f;
float lastStationaryY = 0.0f;
float lastStationaryZ = 1.0f;
bool haveStationaryReference = false;


float stationarySumX = 0.0f;
float stationarySumY = 0.0f;
float stationarySumZ = 0.0f;
int stationaryCount = 0;
Sample previousReadySample;
bool havePreviousReadySample = false;


float alignedReferencePitchDeg = 0.0f;
float alignedReferenceRollDeg = 0.0f;


float gestureStartPitchDeg = 0.0f;
float gestureStartRollDeg = 0.0f;

class GravityAligner {
public:
  GravityAligner() {
    identity();
  }

  void calibrate(float x, float y, float z) {
    float n = sqrtf(x * x + y * y + z * z);
    if (n < 0.1f) {
      identity();
      return;
    }

    x /= n;
    y /= n;
    z /= n;

    if (z > 0.9999f) {
      identity();
      return;
    }

    if (z < -0.9999f) {
      m[0][0] = 1;
      m[0][1] = 0;
      m[0][2] = 0;
      m[1][0] = 0;
      m[1][1] = -1;
      m[1][2] = 0;
      m[2][0] = 0;
      m[2][1] = 0;
      m[2][2] = -1;
      return;
    }

    float vx = y;
    float vy = -x;
    float c = z;
    float k = 1.0f / (1.0f + c);

    m[0][0] = 1 - vy * vy * k;
    m[0][1] = vx * vy * k;
    m[0][2] = vy;

    m[1][0] = vx * vy * k;
    m[1][1] = 1 - vx * vx * k;
    m[1][2] = -vx;

    m[2][0] = -vy;
    m[2][1] = vx;
    m[2][2] = c;
  }

  void apply(float x, float y, float z,
             float& ox, float& oy, float& oz) const {
    ox = m[0][0] * x + m[0][1] * y + m[0][2] * z;
    oy = m[1][0] * x + m[1][1] * y + m[1][2] * z;
    oz = m[2][0] * x + m[2][1] * y + m[2][2] * z;
  }

private:
  float m[3][3];

  void identity() {
    m[0][0] = 1;
    m[0][1] = 0;
    m[0][2] = 0;
    m[1][0] = 0;
    m[1][1] = 1;
    m[1][2] = 0;
    m[2][0] = 0;
    m[2][1] = 0;
    m[2][2] = 1;
  }
};

GravityAligner aligner;

enum State {
  WAIT_CONNECT,
  CHECK_ANGLE,
  CHECK_STILL,
  CALIBRATE,
  READY,
  START_CONFIRM,
  RECORD,
  TRANSMIT,
  POST_TX_WAIT,
  COOLDOWN,
  FINISHED
};

State state = WAIT_CONNECT;

//  EXPLICIT FUNCTION DECLARATIONS

OrientationTarget currentOrientationTarget();

void setRGB(bool r, bool g, bool b);
void red();
void yellow();
void blue();
void green();
void purple();
void cyan();
void white();
void off();
void freezeConfirmColor();

bool readSample(Sample& s);

void pitchRoll(const Sample& s, float& pitch, float& roll);
bool angleIsValid(const Sample& s);
void pitchRollFromVector(
  float ax, float ay, float az,
  float& pitch, float& roll);
float wrappedAngleDifferenceDeg(float a, float b);
bool orientationChangedFromAlignment(const Sample& s);

float rawAbsMagnitude(const Sample& s);
float rawMotionFromStationary(const Sample& s);
void rawMotionComponentsFromStationary(
  const Sample& s,
  float& dx, float& dy, float& dz);
bool startCandidateThresholdMet(const Sample& s);
void resetStartConfirmationWindow();
void addStartConfirmationSample(const Sample& s);
bool startConfirmationPassed();
bool endThresholdMet(const Sample& s);
float rawVectorDelta(const Sample& a, const Sample& b);

void resetStationaryCandidate();
void updateLastStationaryReference(const Sample& s);

void pushPre(const Sample& s);
void clearPre();
void copyPreWithFrozenAlignment();
void selectOutputRealSamples();

void sendDisplayState(const char* stateName);
void sendCollectionTarget();
void enter(State newState);

bool setupTensorFlowLite();
int readBatteryPercentage();
int detectSignedPeaks(const float signal[OUTPUT_SAMPLES], bool positive,
                      int outIndices[OUTPUT_SAMPLES]);
void extractAxisFeatures(const float signal[OUTPUT_SAMPLES], float* destination);
void buildModelFeatures(float features[MODEL_INPUT_FEATURES]);
bool runInferenceAndSend();
void rejectCapture(const char* reason);

// Rotated plan
OrientationTarget currentOrientationTarget() {
  if (COLLECTION_MODE == NORMAL_COLLECTION) {
    return {
      "NORMAL",
      NORMAL_PITCH_MIN_DEG, NORMAL_PITCH_MAX_DEG,
      NORMAL_ROLL_MIN_DEG, NORMAL_ROLL_MAX_DEG
    };
  }

  const int nextSet = completedSets + 1;

  if (nextSet <= 4) {
    return { "PITCH_POS", 45.0f, 65.0f, -15.0f, 15.0f };
  }

  if (nextSet <= 8) {
    return { "PITCH_NEG", -65.0f, -45.0f, -15.0f, 15.0f };
  }

  if (nextSet <= 12) {
    return { "ROLL_POS", -15.0f, 15.0f, 45.0f, 65.0f };
  }

  if (nextSet <= 16) {
    return { "ROLL_NEG", -15.0f, 15.0f, -65.0f, -45.0f };
  }

  // The final four sets cover all combined sign combinations.
  switch (nextSet) {
    case 17:
      return { "P+_R+", 45.0f, 65.0f, 45.0f, 65.0f };
    case 18:
      return { "P+_R-", 45.0f, 65.0f, -65.0f, -45.0f };
    case 19:
      return { "P-_R+", -65.0f, -45.0f, 45.0f, 65.0f };
    default:
      return { "P-_R-", -65.0f, -45.0f, -65.0f, -45.0f };
  }
}



// RGB LED
// Nano RGB LED is active LOW.
void setRGB(bool r, bool g, bool b) {
  digitalWrite(LEDR, r ? LOW : HIGH);
  digitalWrite(LEDG, g ? LOW : HIGH);
  digitalWrite(LEDB, b ? LOW : HIGH);
}

void red() {
  setRGB(true, false, false);
}
void yellow() {
  setRGB(true, true, false);
}
void blue() {
  setRGB(false, false, true);
}
void green() {
  setRGB(false, true, false);
}
void purple() {
  setRGB(true, false, true);
}
void cyan() {
  setRGB(false, true, true);
}
void white() {
  setRGB(true, true, true);
}
void off() {
  setRGB(false, false, false);
}

void freezeConfirmColor() {
  if (((millis() / 40UL) & 1UL) == 0UL) {
    setRGB(true, false, false);
  } else {
    setRGB(false, false, true);
  }
}

//  SENSOR HELPERS
bool readSample(Sample& s) {
  if (!IMU.accelerationAvailable()) {
    return false;
  }

  IMU.readAcceleration(s.ax, s.ay, s.az);

  s.t = millis();

  aligner.apply(s.ax, s.ay, s.az, s.rx, s.ry, s.rz);
  return true;
}

void pitchRoll(const Sample& s, float& pitch, float& roll) {
  roll = atan2f(s.ay, s.az) * 180.0f / PI;
  pitch = atan2f(-s.ax, sqrtf(s.ay * s.ay + s.az * s.az)) * 180.0f / PI;
}

bool angleIsValid(const Sample& s) {
  float pitch;
  float roll;
  pitchRoll(s, pitch, roll);

  const OrientationTarget target = currentOrientationTarget();

  return pitch >= target.pitchMin && pitch <= target.pitchMax && roll >= target.rollMin && roll <= target.rollMax;
}

void pitchRollFromVector(float ax, float ay, float az,
                         float& pitch, float& roll) {
  roll = atan2f(ay, az) * 180.0f / PI;
  pitch = atan2f(-ax, sqrtf(ay * ay + az * az)) * 180.0f / PI;
}

float wrappedAngleDifferenceDeg(float a, float b) {
  float d = a - b;
  while (d > 180.0f) d -= 360.0f;
  while (d < -180.0f) d += 360.0f;
  return fabsf(d);
}

bool orientationChangedFromAlignment(const Sample& s) {
  float pitch;
  float roll;
  pitchRoll(s, pitch, roll);

  return wrappedAngleDifferenceDeg(pitch, alignedReferencePitchDeg) >= REALIGN_ANGLE_CHANGE_DEG || wrappedAngleDifferenceDeg(roll, alignedReferenceRollDeg) >= REALIGN_ANGLE_CHANGE_DEG;
}



//   rawAbsMagnitude = |sqrt(ax^2 + ay^2 + az^2) - 1|

float rawAbsMagnitude(const Sample& s) {
  const float rawMagnitude =
    sqrtf(s.ax * s.ax + s.ay * s.ay + s.az * s.az);

  return fabsf(rawMagnitude - 1.0f);
}


float rawMotionFromStationary(const Sample& s) {
  const float dx = s.ax - lastStationaryX;
  const float dy = s.ay - lastStationaryY;
  const float dz = s.az - lastStationaryZ;

  return sqrtf(dx * dx + dy * dy + dz * dz);
}


void rawMotionComponentsFromStationary(
  const Sample& s,
  float& dx,
  float& dy,
  float& dz) {
  dx = s.ax - lastStationaryX;
  dy = s.ay - lastStationaryY;
  dz = s.az - lastStationaryZ;
}


bool startCandidateThresholdMet(const Sample& s) {
  return haveStationaryReference && rawMotionFromStationary(s) >= START_THRESHOLD_G;
}

void resetStartConfirmationWindow() {
  startCount = 0;
  startActiveCount = 0;
  startSumX = 0.0f;
  startSumY = 0.0f;
  startSumZ = 0.0f;
}

void addStartConfirmationSample(const Sample& s) {
  float dx, dy, dz;
  rawMotionComponentsFromStationary(s, dx, dy, dz);

  startSumX += dx;
  startSumY += dy;
  startSumZ += dz;
  ++startCount;

  const float motion = sqrtf(dx * dx + dy * dy + dz * dz);
  if (motion >= START_WINDOW_ACTIVE_THRESHOLD_G) {
    ++startActiveCount;
  }
}

bool startConfirmationPassed() {
  if (startCount < START_CONFIRM_SAMPLES) {
    return false;
  }

  const float meanX = startSumX / startCount;
  const float meanY = startSumY / startCount;
  const float meanZ = startSumZ / startCount;

  const float meanVectorMagnitude =
    sqrtf(meanX * meanX + meanY * meanY + meanZ * meanZ);

  return startActiveCount >= START_ACTIVE_SAMPLES_REQUIRED && meanVectorMagnitude >= START_MEAN_VECTOR_THRESHOLD_G;
}


bool endThresholdMet(const Sample& s) {
  return rawAbsMagnitude(s) <= END_THRESHOLD_G;
}


float rawVectorDelta(const Sample& a, const Sample& b) {
  const float dx = a.ax - b.ax;
  const float dy = a.ay - b.ay;
  const float dz = a.az - b.az;
  return sqrtf(dx * dx + dy * dy + dz * dz);
}

void resetStationaryCandidate() {
  stationarySumX = 0.0f;
  stationarySumY = 0.0f;
  stationarySumZ = 0.0f;
  stationaryCount = 0;
}

void updateLastStationaryReference(const Sample& s) {
  const float magnitude =
    sqrtf(s.ax * s.ax + s.ay * s.ay + s.az * s.az);

  const bool magnitudeIsStationary =
    fabsf(magnitude - 1.0f) <= READY_MOVEMENT_THRESHOLD_G;

  const bool vectorIsStable =
    !havePreviousReadySample || rawVectorDelta(s, previousReadySample) <= STATIONARY_VECTOR_DELTA_G;

  previousReadySample = s;
  havePreviousReadySample = true;

  if (!magnitudeIsStationary || !vectorIsStable) {
    resetStationaryCandidate();
    return;
  }

  stationarySumX += s.ax;
  stationarySumY += s.ay;
  stationarySumZ += s.az;
  ++stationaryCount;

  if (stationaryCount >= STATIONARY_CONFIRM_SAMPLES) {
    lastStationaryX = stationarySumX / stationaryCount;
    lastStationaryY = stationarySumY / stationaryCount;
    lastStationaryZ = stationarySumZ / stationaryCount;
    haveStationaryReference = true;

    gravityEstimateX = lastStationaryX;
    gravityEstimateY = lastStationaryY;
    gravityEstimateZ = lastStationaryZ;

    aligner.calibrate(
      lastStationaryX, lastStationaryY, lastStationaryZ);

    pitchRollFromVector(
      lastStationaryX, lastStationaryY, lastStationaryZ,
      alignedReferencePitchDeg, alignedReferenceRollDeg);

    resetStationaryCandidate();
  }
}

//  PRE-TRIGGER BUFFER
void pushPre(const Sample& s) {
  pre[preHead] = s;
  preHead = (preHead + 1) % PRE_TRIGGER_SAMPLES;

  if (preCount < PRE_TRIGGER_SAMPLES) {
    ++preCount;
  }
}

void clearPre() {
  preHead = 0;
  preCount = 0;
}

void copyPreWithFrozenAlignment() {
  capturedCount = 0;

  const int first =
    (preHead - preCount + PRE_TRIGGER_SAMPLES) % PRE_TRIGGER_SAMPLES;


  for (int i = 0; i < preCount; ++i) {
    Sample sample = pre[(first + i) % PRE_TRIGGER_SAMPLES];
    aligner.apply(
      sample.ax, sample.ay, sample.az,
      sample.rx, sample.ry, sample.rz);
    captured[capturedCount++] = sample;
  }
}


void selectOutputRealSamples() {
  if (capturedCount == OUTPUT_SAMPLES) {
    for (int i = 0; i < OUTPUT_SAMPLES; ++i) {
      outputData[i] = captured[i];
    }
    return;
  }

  for (int i = 0; i < OUTPUT_SAMPLES; ++i) {
    const float position =
      (float)i * (capturedCount - 1) / (OUTPUT_SAMPLES - 1);

    int index = (int)lroundf(position);
    index = constrain(index, 0, capturedCount - 1);
    outputData[i] = captured[index];
  }
}


void sendDisplayState(const char* stateName) {
  if (!BLE.connected() || stateName == nullptr) {
    return;
  }

  char message[32];
  snprintf(message, sizeof(message), "STATE,%s", stateName);
  dataChar.writeValue(message);
}

void sendCollectionTarget() {
  // Deployment mode
}

//  STATE CHANGES
void enter(State newState) {
  state = newState;
  stateStarted = millis();

  switch (state) {
    case WAIT_CONNECT:
      off();
      break;

    case CHECK_ANGLE:
      red();
      sendDisplayState("RED");
      stableStarted = 0;
      resetStartConfirmationWindow();
      clearPre();
      break;

    case CHECK_STILL:
      yellow();
      sendDisplayState("YELLOW");
      stableStarted = 0;
      resetStartConfirmationWindow();
      clearPre();
      break;

    case CALIBRATE:
      blue();
      sendDisplayState("BLUE");
      calibStarted = millis();
      calibX = 0.0f;
      calibY = 0.0f;
      calibZ = 0.0f;
      calibN = 0;
      break;

    case READY:
      green();
      sendDisplayState("GREEN");
      resetStartConfirmationWindow();
      clearPre();
      resetStationaryCandidate();
      havePreviousReadySample = false;
      nextSampleUs = micros();

      break;

    case START_CONFIRM:

      purple();
      sendDisplayState("PURPLE");
      endCount = 0;
      nextSampleUs = micros();
      break;

    case RECORD:

      purple();
      sendDisplayState("PURPLE");
      endCount = 0;
      nextSampleUs = micros();
      break;

    case TRANSMIT:
      white();
      sendDisplayState("WHITE");
      break;

    case POST_TX_WAIT:

      white();
      break;

    case COOLDOWN:
      cyan();
      sendDisplayState("CYAN");
      break;

    case FINISHED:
      sendDisplayState("FINISHED");
      break;
  }
}

//  ML DEPLOYMENT
bool setupTensorFlowLite() {
  tflModel = tflite::GetModel(g_model);

  if (tflModel == nullptr || tflModel->version() != TFLITE_SCHEMA_VERSION) {
    return false;
  }

  static tflite::MicroInterpreter staticInterpreter(
    tflModel,
    tflResolver,
    tensorArena,
    TENSOR_ARENA_SIZE);

  interpreter = &staticInterpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    return false;
  }

  inputTensor = interpreter->input(0);
  outputTensor = interpreter->output(0);

  if (inputTensor == nullptr || outputTensor == nullptr) {
    return false;
  }

  if (inputTensor->type != kTfLiteInt8 || outputTensor->type != kTfLiteInt8) {
    return false;
  }

  int inputElements = 1;
  for (int i = 0; i < inputTensor->dims->size; ++i) {
    inputElements *= inputTensor->dims->data[i];
  }

  int outputElements = 1;
  for (int i = 0; i < outputTensor->dims->size; ++i) {
    outputElements *= outputTensor->dims->data[i];
  }

  if (inputElements != MODEL_INPUT_FEATURES || outputElements != NUM_GESTURE_CLASSES || FEAT_MEAN_COUNT != MODEL_INPUT_FEATURES || FEAT_SCALE_COUNT != MODEL_INPUT_FEATURES) {
    return false;
  }

  if (inputTensor->params.scale <= 0.0f || outputTensor->params.scale <= 0.0f) {
    return false;
  }

  return true;
}

int readBatteryPercentage() {
  uint32_t total = 0;

  for (int i = 0; i < BATTERY_AVERAGE_READS; ++i) {
    total += analogRead(BATTERY_PIN);
    delayMicroseconds(250);
  }

  const float adc = (float)total / (float)BATTERY_AVERAGE_READS;
  const float adcMax = (float)((1UL << BATTERY_ADC_BITS) - 1UL);
  const float pinVoltage = (adc / adcMax) * BATTERY_ADC_REFERENCE_V;
  const float batteryVoltage = pinVoltage * BATTERY_DIVIDER_RATIO;

  float percentage =
    (batteryVoltage - BATTERY_EMPTY_V) * 100.0f / (BATTERY_FULL_V - BATTERY_EMPTY_V);

  percentage = constrain(percentage, 0.0f, 100.0f);
  return (int)lroundf(percentage);
}


int detectSignedPeaks(
  const float signal[OUTPUT_SAMPLES],
  bool positive,
  int outIndices[OUTPUT_SAMPLES]) {

  int candidateIndex[OUTPUT_SAMPLES];
  float candidateHeight[OUTPUT_SAMPLES];
  int candidateCount = 0;

  const float minimumHeight = positive
                                ? ML_POSITIVE_PEAK_HEIGHT_G
                                : ML_NEGATIVE_PEAK_DEPTH_G;

  for (int i = 1; i < OUTPUT_SAMPLES - 1; ++i) {
    const float left = positive ? signal[i - 1] : -signal[i - 1];
    const float value = positive ? signal[i] : -signal[i];
    const float right = positive ? signal[i + 1] : -signal[i + 1];


    if (!(value > left && value >= right)) {
      continue;
    }

    if (value < minimumHeight) {
      continue;
    }

    float leftMinimum = value;
    for (int j = i - 1; j >= 0; --j) {
      const float v = positive ? signal[j] : -signal[j];
      if (v > value) break;
      if (v < leftMinimum) leftMinimum = v;
    }

    float rightMinimum = value;
    for (int j = i + 1; j < OUTPUT_SAMPLES; ++j) {
      const float v = positive ? signal[j] : -signal[j];
      if (v > value) break;
      if (v < rightMinimum) rightMinimum = v;
    }

    const float prominence =
      value - fmaxf(leftMinimum, rightMinimum);

    if (prominence < ML_PEAK_PROMINENCE_G) {
      continue;
    }

    candidateIndex[candidateCount] = i;
    candidateHeight[candidateCount] = value;
    ++candidateCount;
  }


  for (int i = 0; i < candidateCount - 1; ++i) {
    int best = i;
    for (int j = i + 1; j < candidateCount; ++j) {
      if (candidateHeight[j] > candidateHeight[best]) {
        best = j;
      }
    }

    if (best != i) {
      const float h = candidateHeight[i];
      candidateHeight[i] = candidateHeight[best];
      candidateHeight[best] = h;

      const int idx = candidateIndex[i];
      candidateIndex[i] = candidateIndex[best];
      candidateIndex[best] = idx;
    }
  }

  int acceptedCount = 0;

  for (int i = 0; i < candidateCount; ++i) {
    bool tooClose = false;

    for (int j = 0; j < acceptedCount; ++j) {
      if (abs(candidateIndex[i] - outIndices[j]) < ML_PEAK_DISTANCE_SAMPLES) {
        tooClose = true;
        break;
      }
    }

    if (!tooClose) {
      outIndices[acceptedCount++] = candidateIndex[i];
    }
  }


  for (int i = 0; i < acceptedCount - 1; ++i) {
    for (int j = i + 1; j < acceptedCount; ++j) {
      if (outIndices[j] < outIndices[i]) {
        const int tmp = outIndices[i];
        outIndices[i] = outIndices[j];
        outIndices[j] = tmp;
      }
    }
  }

  return acceptedCount;
}

void extractAxisFeatures(
  const float signal[OUTPUT_SAMPLES],
  float* destination) {

  int positivePeaks[OUTPUT_SAMPLES];
  int negativePeaks[OUTPUT_SAMPLES];

  const int positivePeakCount =
    detectSignedPeaks(signal, true, positivePeaks);

  const int negativePeakCount =
    detectSignedPeaks(signal, false, negativePeaks);

  float maximumValue = signal[0];
  float minimumValue = signal[0];
  int maximumIndex = 0;
  int minimumIndex = 0;

  float positiveSum = 0.0f;
  float negativeSum = 0.0f;
  int positiveSampleCount = 0;
  int negativeSampleCount = 0;
  float squareSum = 0.0f;

  for (int i = 0; i < OUTPUT_SAMPLES; ++i) {
    const float v = signal[i];

    if (v > maximumValue) {
      maximumValue = v;
      maximumIndex = i;
    }

    if (v < minimumValue) {
      minimumValue = v;
      minimumIndex = i;
    }

    if (v > 0.0f) positiveSum += v;
    if (v < 0.0f) negativeSum += v;

    if (v > ML_SIGN_THRESHOLD_G) ++positiveSampleCount;
    if (v < -ML_SIGN_THRESHOLD_G) ++negativeSampleCount;

    squareSum += v * v;
  }

  int k = 0;

  destination[k++] = (float)positivePeakCount;
  destination[k++] = (float)negativePeakCount;

  destination[k++] = maximumValue;
  destination[k++] = minimumValue;

  destination[k++] = (float)maximumIndex / (float)(OUTPUT_SAMPLES - 1);
  destination[k++] = (float)minimumIndex / (float)(OUTPUT_SAMPLES - 1);

  destination[k++] = positivePeakCount > 0
                       ? (float)positivePeaks[0] / (float)(OUTPUT_SAMPLES - 1)
                       : 1.0f;

  destination[k++] = negativePeakCount > 0
                       ? (float)negativePeaks[0] / (float)(OUTPUT_SAMPLES - 1)
                       : 1.0f;

  destination[k++] = positiveSum / (float)OUTPUT_SAMPLES;
  destination[k++] = negativeSum / (float)OUTPUT_SAMPLES;

  destination[k++] =
    (float)positiveSampleCount / (float)OUTPUT_SAMPLES;

  destination[k++] =
    (float)negativeSampleCount / (float)OUTPUT_SAMPLES;

  // Ten equal six-sample windows: 0-5, 6-11, ... 54-59.
  for (int window = 0; window < 10; ++window) {
    const int start = window * 6;
    float sum = 0.0f;

    for (int i = start; i < start + 6; ++i) {
      sum += signal[i];
    }

    destination[k++] = sum / 6.0f;
  }

  destination[k++] = maximumValue - minimumValue;
  destination[k++] = sqrtf(squareSum / (float)OUTPUT_SAMPLES);
}

void buildModelFeatures(float features[MODEL_INPUT_FEATURES]) {
  int featureIndex = 0;


  for (int i = 0; i < OUTPUT_SAMPLES; ++i) {
    features[featureIndex++] = outputData[i].rx;
    features[featureIndex++] = outputData[i].ry;
    features[featureIndex++] = outputData[i].rz;
  }

  float xSignal[OUTPUT_SAMPLES];
  float ySignal[OUTPUT_SAMPLES];
  float zDynamic[OUTPUT_SAMPLES];

  for (int i = 0; i < OUTPUT_SAMPLES; ++i) {
    xSignal[i] = outputData[i].rx;
    ySignal[i] = outputData[i].ry;


    zDynamic[i] = outputData[i].rz - 1.0f;
  }

  extractAxisFeatures(xSignal, &features[featureIndex]);
  featureIndex += 24;

  extractAxisFeatures(ySignal, &features[featureIndex]);
  featureIndex += 24;

  extractAxisFeatures(zDynamic, &features[featureIndex]);
  featureIndex += 24;
}

bool runInferenceAndSend() {
  if (!mlReady || interpreter == nullptr || inputTensor == nullptr || outputTensor == nullptr) {
    return false;
  }

  buildModelFeatures(mlFeatures);

  const float inputScale = inputTensor->params.scale;
  const int inputZeroPoint = inputTensor->params.zero_point;

  for (int i = 0; i < MODEL_INPUT_FEATURES; ++i) {
    const float scaled =
      (mlFeatures[i] - feat_mean[i]) / feat_scale[i];

    int32_t quantized =
      (int32_t)lroundf(scaled / inputScale) + inputZeroPoint;

    quantized = constrain(quantized, -128, 127);
    inputTensor->data.int8[i] = (int8_t)quantized;
  }

  if (interpreter->Invoke() != kTfLiteOk) {
    return false;
  }

  const float outputScale = outputTensor->params.scale;
  const int outputZeroPoint = outputTensor->params.zero_point;

  int bestClass = 0;
  float bestConfidence = -1.0f;

  for (int i = 0; i < NUM_GESTURE_CLASSES; ++i) {
    const float probability =
      ((int)outputTensor->data.int8[i] - outputZeroPoint) * outputScale;

    if (probability > bestConfidence) {
      bestConfidence = probability;
      bestClass = i;
    }
  }

  const char* prediction =
    bestConfidence >= CONFIDENCE_THRESHOLD
      ? GESTURE_LABELS[bestClass]
      : "invalid gesture";

  const int batteryPercentage = readBatteryPercentage();


  char message[80];
  snprintf(
    message,
    sizeof(message),
    "PRED,%s,%d",
    prediction,
    batteryPercentage);

  dataChar.writeValue(message);
  return true;
}

void rejectCapture(const char* reason) {

  (void)reason;
  capturedCount = 0;
  clearPre();
  enter(COOLDOWN);
}

//  SETUP
void setup() {
  Serial.begin(115200);

  pinMode(LEDR, OUTPUT);
  pinMode(LEDG, OUTPUT);
  pinMode(LEDB, OUTPUT);
  off();

  analogReadResolution(BATTERY_ADC_BITS);
  pinMode(BATTERY_PIN, INPUT);

  if (!setupTensorFlowLite()) {
    while (true) {
      red();
      delay(100);
      off();
      delay(100);
    }
  }
  mlReady = true;

  if (!IMU.begin()) {
    while (true) {
      red();
      delay(250);
      off();
      delay(250);
    }
  }

  if (!BLE.begin()) {
    while (true) {
      red();
      delay(150);
      off();
      delay(150);
    }
  }

  BLE.setLocalName(DEVICE_NAME);
  BLE.setDeviceName(DEVICE_NAME);
  BLE.setAdvertisedService(service);

  service.addCharacteristic(dataChar);
  BLE.addService(service);

  BLE.advertise();

  enter(WAIT_CONNECT);
}

//  MAIN LOOP
void loop() {
  BLE.poll();

  if (state == FINISHED) {
    red();
    delay(250);
    off();
    delay(250);
    return;
  }


  if (!BLE.connected()) {
    if (state != WAIT_CONNECT) {
      capturedCount = 0;
      clearPre();
      enter(WAIT_CONNECT);
    }
    return;
  }

  if (state == WAIT_CONNECT) {

    capturedCount = 0;
    clearPre();
    resetStartConfirmationWindow();
    haveStationaryReference = false;
    resetStationaryCandidate();
    enter(CHECK_ANGLE);
    nextSampleUs = micros();
    return;
  }


  if (state == CHECK_ANGLE || state == CHECK_STILL || state == CALIBRATE || state == READY || state == START_CONFIRM || state == RECORD) {
    if ((int32_t)(micros() - nextSampleUs) < 0) {
      return;
    }
    nextSampleUs += SAMPLE_INTERVAL_US;
  }

  Sample s;

  if (state == CHECK_ANGLE) {
    if (!readSample(s)) return;

    if (angleIsValid(s)) {
      enter(CHECK_STILL);
    } else {
      red();
    }
  }

  else if (state == CHECK_STILL) {
    if (!readSample(s)) return;

    if (!angleIsValid(s)) {
      enter(CHECK_ANGLE);
      return;
    }

    const float magnitude =
      sqrtf(s.ax * s.ax + s.ay * s.ay + s.az * s.az);

    if (fabsf(magnitude - 1.0f) <= READY_MOVEMENT_THRESHOLD_G) {
      if (stableStarted == 0) {
        stableStarted = millis();
      }

      if (millis() - stableStarted >= STABLE_HOLD_MS) {
        enter(CALIBRATE);
      }
    } else {
      stableStarted = 0;
    }
  }

  else if (state == CALIBRATE) {
    if (!readSample(s)) return;

    if (!angleIsValid(s)) {
      enter(CHECK_ANGLE);
      return;
    }

    calibX += s.ax;
    calibY += s.ay;
    calibZ += s.az;
    ++calibN;

    if (millis() - calibStarted >= CALIBRATION_HOLD_MS) {
      if (calibN < 5) {
        enter(CHECK_STILL);
        return;
      }

      gravityEstimateX = calibX / calibN;
      gravityEstimateY = calibY / calibN;
      gravityEstimateZ = calibZ / calibN;

      lastStationaryX = gravityEstimateX;
      lastStationaryY = gravityEstimateY;
      lastStationaryZ = gravityEstimateZ;
      haveStationaryReference = true;

      aligner.calibrate(
        lastStationaryX,
        lastStationaryY,
        lastStationaryZ);

      pitchRollFromVector(
        lastStationaryX, lastStationaryY, lastStationaryZ,
        alignedReferencePitchDeg, alignedReferenceRollDeg);

      enter(READY);
    }
  }

  else if (state == READY) {
    if (!readSample(s)) return;


    pushPre(s);

    const float rawMagnitude =
      sqrtf(s.ax * s.ax + s.ay * s.ay + s.az * s.az);

    const bool gravityIsReliable =
      rawMagnitude >= ANGLE_GRAVITY_MIN_G && rawMagnitude <= ANGLE_GRAVITY_MAX_G;


    if (gravityIsReliable && !angleIsValid(s)) {
      enter(CHECK_ANGLE);
      return;
    }


    updateLastStationaryReference(s);


    if (millis() - stateStarted < READY_TRIGGER_LOCKOUT_MS) {
      resetStartConfirmationWindow();
      return;
    }


    if (startCandidateThresholdMet(s)) {
      resetStartConfirmationWindow();
      addStartConfirmationSample(s);
      enter(START_CONFIRM);
      return;
    }

    resetStartConfirmationWindow();
  }

  else if (state == START_CONFIRM) {
    purple();
    if (!readSample(s)) return;


    pushPre(s);
    addStartConfirmationSample(s);

    if (startCount >= START_CONFIRM_SAMPLES) {
      if (!haveStationaryReference) {
        capturedCount = 0;
        resetStartConfirmationWindow();
        clearPre();
        enter(CHECK_STILL);
        return;
      }

      if (startConfirmationPassed()) {

        aligner.calibrate(
          lastStationaryX, lastStationaryY, lastStationaryZ);


        pitchRollFromVector(
          lastStationaryX,
          lastStationaryY,
          lastStationaryZ,
          gestureStartPitchDeg,
          gestureStartRollDeg);

        copyPreWithFrozenAlignment();
        enter(RECORD);
      } else {

        capturedCount = 0;
        resetStartConfirmationWindow();
        clearPre();
        enter(READY);
      }
    }
  }

  else if (state == RECORD) {
    if (!readSample(s)) return;

    if (capturedCount >= MAX_TOTAL_CAPTURE_SAMPLES) {
      selectOutputRealSamples();
      enter(TRANSMIT);
      return;
    }

    captured[capturedCount++] = s;

    if (endThresholdMet(s)) {
      ++endCount;
    } else {
      endCount = 0;
    }

    if (endCount >= END_CONFIRM_SAMPLES) {

      capturedCount -= (END_CONFIRM_SAMPLES - 1);
      endCount = 0;

      if (capturedCount < MIN_TOTAL_CAPTURE_SAMPLES) {

        capturedCount = 0;
        clearPre();
        enter(READY);
      } else {
        selectOutputRealSamples();
        enter(TRANSMIT);
      }
    }
  }

  else if (state == TRANSMIT) {

    runInferenceAndSend();
    ++completedSets;
    enter(POST_TX_WAIT);
  }

  else if (state == POST_TX_WAIT) {

    if (millis() - stateStarted >= POST_TX_WAIT_MS) {
      enter(COOLDOWN);
    }
  }

  else if (state == COOLDOWN) {
    if (millis() - stateStarted >= COOLDOWN_MS) {
      capturedCount = 0;
      clearPre();


      haveStationaryReference = false;
      resetStationaryCandidate();
      enter(CHECK_ANGLE);
      nextSampleUs = micros();
    }
  }
}
