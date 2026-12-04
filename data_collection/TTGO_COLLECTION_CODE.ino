#include <Arduino.h>
#include <BLEDevice.h>
#include <BLEScan.h>
#include <BLEAdvertisedDevice.h>
#include <BLEClient.h>
#include <TFT_eSPI.h>

#ifndef TFT_BL
#define TFT_BL 4
#endif

TFT_eSPI tft = TFT_eSPI();

static BLEUUID serviceUUID("12345678-1234-5678-1234-56789abcdef0");
static BLEUUID dataUUID("12345678-1234-5678-1234-56789abcdef1");

constexpr char NANO_NAME[] = "Nano33BLE_Gesture";
constexpr int MAX_EXPECTED_SAMPLES = 100;
constexpr uint16_t REQUESTED_MTU = 185;
constexpr uint32_t SCAN_SECONDS = 5;
constexpr uint32_t SCAN_RETRY_MS = 1000UL;

BLEScan* scanner = nullptr;
BLEClient* client = nullptr;
BLEAdvertisedDevice* target = nullptr;
BLERemoteCharacteristic* dataChar = nullptr;

volatile bool shouldConnect = false;
volatile bool connected = false;

constexpr int MESSAGE_QUEUE_SIZE = 24;
portMUX_TYPE messageMux = portMUX_INITIALIZER_UNLOCKED;
char messageQueue[MESSAGE_QUEUE_SIZE][190] = {};
volatile int queueHead = 0;
volatile int queueTail = 0;
volatile int queueCount = 0;

bool received[MAX_EXPECTED_SAMPLES];
int currentSet = -1;
int expected = 0;
int totalSets = 0;
int announcedSamples = 0;
int receivedCount = 0;
int completedSets = 0;
uint32_t lastScan = 0;
char screenState[32] = "SCANNING";
char nanoLedState[16] = "OFF";
char targetName[20] = "WAITING";
int targetSet = 0;
float targetPitchMin = 0.0f;
float targetPitchMax = 0.0f;
float targetRollMin = 0.0f;
float targetRollMax = 0.0f;

bool initialConnectionPrinted = false;
uint16_t lastTitleColor = TFT_CYAN;
uint32_t lastFreezeDrawMs = 0;

void setState(const char* text) {
  strncpy(screenState, text, sizeof(screenState) - 1);
  screenState[sizeof(screenState) - 1] = '\0';
}

void setNanoLedState(const char* text) {
  strncpy(nanoLedState, text, sizeof(nanoLedState) - 1);
  nanoLedState[sizeof(nanoLedState) - 1] = '\0';
}

uint16_t titleColorForNanoState() {
  if (strcmp(nanoLedState, "RED") == 0 ||
      strcmp(nanoLedState, "FINISHED") == 0) {
    return TFT_RED;
  }

  if (strcmp(nanoLedState, "YELLOW") == 0) {
    return TFT_YELLOW;
  }

  if (strcmp(nanoLedState, "BLUE") == 0) {
    return TFT_BLUE;
  }

  if (strcmp(nanoLedState, "GREEN") == 0) {
    return TFT_GREEN;
  }

  if (strcmp(nanoLedState, "PURPLE") == 0) {
    return TFT_MAGENTA;
  }

  if (strcmp(nanoLedState, "WHITE") == 0) {
    return TFT_WHITE;
  }

  if (strcmp(nanoLedState, "CYAN") == 0) {
    return TFT_CYAN;
  }

  if (strcmp(nanoLedState, "FREEZE") == 0) {
    return (((millis() / 80UL) & 1UL) == 0UL) ? TFT_RED : TFT_BLUE;
  }

  return TFT_DARKGREY;
}

void draw() {
  const uint16_t stateColor = titleColorForNanoState();
  lastTitleColor = stateColor;

  tft.fillScreen(TFT_BLACK);
  tft.setTextDatum(TL_DATUM);

  char line[64];


  tft.setTextSize(2);
  tft.setTextColor(stateColor, TFT_BLACK);

  if (totalSets > 0) {
    snprintf(line, sizeof(line), "Set - %d/%d", targetSet, totalSets);
  } else {
    snprintf(line, sizeof(line), "Set - %d", targetSet);
  }
  tft.drawString(line, 8, 10);

  snprintf(
      line,
      sizeof(line),
      "Sample %d/%d",
      receivedCount,
      expected > 0 ? expected : announcedSamples
  );
  tft.drawString(line, 8, 42);

 
  tft.setTextSize(1);
  tft.setTextColor(TFT_WHITE, TFT_BLACK);

  snprintf(line, sizeof(line), "Target: %s", targetName);
  tft.drawString(line, 8, 82);

  snprintf(
      line,
      sizeof(line),
      "Pitch %.0f..%.0f  Roll %.0f..%.0f",
      targetPitchMin,
      targetPitchMax,
      targetRollMin,
      targetRollMax
  );
  tft.drawString(line, 8, 100);

  snprintf(line, sizeof(line), "State: %s", screenState);
  tft.drawString(line, 8, 120);

  snprintf(line, sizeof(line), "Completed: %d", completedSets);
  tft.drawString(line, 8, 138);
}

void updateFreezeAnimation() {
  if (strcmp(nanoLedState, "FREEZE") != 0) {
    return;
  }

  if (millis() - lastFreezeDrawMs < 80UL) {
    return;
  }

  lastFreezeDrawMs = millis();
  const uint16_t newColor = titleColorForNanoState();

  if (newColor != lastTitleColor) {
    draw();
  }
}

void resetSet(int setNo, int total) {
  currentSet = setNo;
  expected = min(total, MAX_EXPECTED_SAMPLES);
  receivedCount = 0;

  for (int i = 0; i < MAX_EXPECTED_SAMPLES; ++i) {
    received[i] = false;
  }
}

bool complete() {
  if (expected <= 0 || expected > MAX_EXPECTED_SAMPLES) {
    return false;
  }

  for (int i = 0; i < expected; ++i) {
    if (!received[i]) {
      return false;
    }
  }

  return true;
}

class ClientCB : public BLEClientCallbacks {
  void onConnect(BLEClient* c) override {
    (void)c;
    connected = true;
    setState("CONNECTED");
    draw();
  }

  void onDisconnect(BLEClient* c) override {
    (void)c;
    connected = false;
    dataChar = nullptr;
    initialConnectionPrinted = false;
    setNanoLedState("OFF");
    setState("DISCONNECTED");
    draw();
  }
};

class ScanCB : public BLEAdvertisedDeviceCallbacks {
  void onResult(BLEAdvertisedDevice d) override {
    bool nameMatch = d.haveName() && d.getName() == NANO_NAME;
    bool serviceMatch =
        d.haveServiceUUID() && d.isAdvertisingService(serviceUUID);

    if (nameMatch || serviceMatch) {
      if (target != nullptr) {
        delete target;
      }

      target = new BLEAdvertisedDevice(d);
      shouldConnect = true;
      scanner->stop();
    }
  }
};

static void notifyCB(
    BLERemoteCharacteristic* characteristic,
    uint8_t* data,
    size_t length,
    bool isNotify) {
  (void)characteristic;
  (void)isNotify;

  const size_t copyLength = min(length, sizeof(messageQueue[0]) - 1);

  portENTER_CRITICAL(&messageMux);
  if (queueCount < MESSAGE_QUEUE_SIZE) {
    memcpy(messageQueue[queueHead], data, copyLength);
    messageQueue[queueHead][copyLength] = '\0';
    queueHead = (queueHead + 1) % MESSAGE_QUEUE_SIZE;
    ++queueCount;
  }
  portEXIT_CRITICAL(&messageMux);
}

bool connectNano() {
  if (target == nullptr) {
    return false;
  }

  setState("CONNECTING");
  draw();

  client = BLEDevice::createClient();
  client->setClientCallbacks(new ClientCB());

  if (!client->connect(target)) {
    setState("CONNECT FAILED");
    draw();
    return false;
  }

  client->setMTU(REQUESTED_MTU);

  BLERemoteService* service = client->getService(serviceUUID);
  if (service == nullptr) {
    client->disconnect();
    setState("SERVICE MISSING");
    draw();
    return false;
  }

  dataChar = service->getCharacteristic(dataUUID);
  if (dataChar == nullptr) {
    client->disconnect();
    setState("CHAR MISSING");
    draw();
    return false;
  }

  if (!dataChar->canNotify()) {
    client->disconnect();
    setState("NO NOTIFY");
    draw();
    return false;
  }

  dataChar->registerForNotify(notifyCB);
  connected = true;
  setState("READY");
  draw();


  if (!initialConnectionPrinted) {
    Serial.println("# CONNECTED");
    initialConnectionPrinted = true;
  }

  return true;
}

void handleBegin(char* message) {
  int setNo = 0;
  int total = 0;
  int original = 0;

  if (sscanf(message, "BEGIN,%d,%d,%d", &setNo, &total, &original) != 3) {
    return;
  }

  announcedSamples = min(total, MAX_EXPECTED_SAMPLES);
  resetSet(setNo, announcedSamples);
  setState("RECEIVING");
  draw();
}

void handleData(char* message) {
  char* save = nullptr;
  char* token = strtok_r(message, ",", &save);

  if (token == nullptr || strcmp(token, "DATA") != 0) {
    return;
  }

  token = strtok_r(nullptr, ",", &save);
  if (token == nullptr) return;
  const int setNo = atoi(token);

  token = strtok_r(nullptr, ",", &save);
  if (token == nullptr) return;
  const int sampleNo = atoi(token);

  if (setNo != currentSet ||
      sampleNo < 0 ||
      sampleNo >= expected ||
      save == nullptr) {
    return;
  }

  if (!received[sampleNo]) {
    received[sampleNo] = true;
    ++receivedCount;


    Serial.print(setNo);
    Serial.print(',');
    Serial.print(sampleNo);
    Serial.print(',');
    Serial.println(save);

    if ((receivedCount % 5) == 0 || receivedCount == expected) {
      draw();
    }
  }
}

void handleEnd(char* message) {
  int setNo = -1;

  if (sscanf(message, "END,%d", &setNo) != 1 || setNo != currentSet) {
    return;
  }

  if (complete()) {
    ++completedSets;
    setState("SET RECEIVED");
  } else {
    setState("SET INCOMPLETE");
  }

  draw();
}

void handleStatus(const char* message) {

  if (strncmp(message, "STATUS,LED,", 11) == 0) {
    setNanoLedState(message + 11);
    draw();
    return;
  }

  if (strncmp(message, "STATUS,TARGET,", 14) == 0) {
    char parsedName[20];
    int parsedSet = 0;
    int parsedTotalSets = 0;
    int parsedSamples = 0;
    float pMin = 0.0f;
    float pMax = 0.0f;
    float rMin = 0.0f;
    float rMax = 0.0f;

    if (sscanf(
            message,
            "STATUS,TARGET,%19[^,],%d,%d,%d,%f,%f,%f,%f",
            parsedName,
            &parsedSet,
            &parsedTotalSets,
            &parsedSamples,
            &pMin,
            &pMax,
            &rMin,
            &rMax
        ) == 8) {
      strncpy(targetName, parsedName, sizeof(targetName) - 1);
      targetName[sizeof(targetName) - 1] = '\0';
      targetSet = parsedSet;
      totalSets = parsedTotalSets;
      announcedSamples = min(parsedSamples, MAX_EXPECTED_SAMPLES);
      targetPitchMin = pMin;
      targetPitchMax = pMax;
      targetRollMin = rMin;
      targetRollMax = rMax;
      draw();
    }
    return;
  }

  if (strstr(message, "SET_SENT") != nullptr) {
    setState("SET SENT");
  } else if (strstr(message, "REJECT") != nullptr) {
    setState("CAPTURE REJECTED");
  } else if (strstr(message, "CONNECTED") != nullptr) {
    setState("READY");
  }

  draw();
}

void processMessage(char* message) {
  if (strncmp(message, "BEGIN,", 6) == 0) {
    handleBegin(message);
  } else if (strncmp(message, "DATA,", 5) == 0) {
    handleData(message);
  } else if (strncmp(message, "END,", 4) == 0) {
    handleEnd(message);
  } else if (strncmp(message, "STATUS,", 7) == 0) {
    handleStatus(message);
  }
}

void setup() {
  Serial.begin(115200);

  pinMode(TFT_BL, OUTPUT);
  digitalWrite(TFT_BL, HIGH);

  tft.init();
  tft.setRotation(1);
  setState("SCANNING");
  setNanoLedState("OFF");
  draw();

  Serial.println(
      "set,sample,timestamp_ms,trigger_threshold,"
      "raw_x,raw_y,raw_z,"
      "aligned_x,aligned_y,aligned_z,"
      "gyro_x,gyro_y,gyro_z,"
      "start_pitch_deg,start_roll_deg"
  );

  BLEDevice::init("");
  scanner = BLEDevice::getScan();
  scanner->setAdvertisedDeviceCallbacks(new ScanCB(), false);
  scanner->setActiveScan(true);
  scanner->setInterval(100);
  scanner->setWindow(90);
}

void loop() {
  while (true) {
    char local[190];
    bool haveMessage = false;

    portENTER_CRITICAL(&messageMux);
    if (queueCount > 0) {
      strncpy(local, messageQueue[queueTail], sizeof(local) - 1);
      local[sizeof(local) - 1] = '\0';
      queueTail = (queueTail + 1) % MESSAGE_QUEUE_SIZE;
      --queueCount;
      haveMessage = true;
    }
    portEXIT_CRITICAL(&messageMux);

    if (!haveMessage) {
      break;
    }

    processMessage(local);
  }

  if (shouldConnect) {
    shouldConnect = false;

    if (!connectNano()) {
      connected = false;
      delay(500);
    }
  }

  if (!connected &&
      !shouldConnect &&
      millis() - lastScan >= SCAN_RETRY_MS) {
    lastScan = millis();
    setState("SCANNING");
    setNanoLedState("OFF");
    draw();

    scanner->start(SCAN_SECONDS, false);
    scanner->clearResults();
  }

  updateFreezeAnimation();
  delay(5);
}