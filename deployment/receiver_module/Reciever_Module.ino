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

//  BLE 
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

uint32_t lastScan = 0;
bool initialConnectionPrinted = false;


constexpr uint32_t PREDICTING_DISPLAY_MS = 500UL;

//  DISPLAY STATE 
char predictionName[32] = "SCANNING";
char activityText[24] = "No movement";
uint16_t activityColor = TFT_RED;
int batteryPercentage = -1;

bool predictingActive = false;
bool pendingPredictionAvailable = false;
uint32_t predictingStartedMs = 0;
char pendingPredictionName[32] = "";
int pendingBatteryPercentage = -1;
char deferredNanoState[16] = "";

void setPredictionText(const char* text) {
  strncpy(predictionName, text, sizeof(predictionName) - 1);
  predictionName[sizeof(predictionName) - 1] = '\0';
}

void setActivity(const char* text, uint16_t color) {
  strncpy(activityText, text, sizeof(activityText) - 1);
  activityText[sizeof(activityText) - 1] = '\0';
  activityColor = color;
}

void capitalizeDisplayedPrediction(char* text) {
  if (text != nullptr && text[0] >= 'a' && text[0] <= 'z') {
    text[0] = (char)(text[0] - 'a' + 'A');
  }
}

void drawScreen() {
  tft.fillScreen(TFT_BLACK);

  
  tft.setTextDatum(TL_DATUM);
  tft.setTextSize(1);
  tft.setTextColor(connected ? TFT_GREEN : TFT_RED, TFT_BLACK);
  tft.drawString(
      connected ? "Connected" : "Not connected",
      8,
      8
  );

  
  tft.setTextDatum(TR_DATUM);
  tft.setTextSize(1);
  tft.setTextColor(TFT_WHITE, TFT_BLACK);

  char batteryLine[24];
  if (batteryPercentage >= 0) {
    snprintf(batteryLine, sizeof(batteryLine), "B - %d%%", batteryPercentage);
  } else {
    snprintf(batteryLine, sizeof(batteryLine), "B - --%%");
  }

  tft.drawString(batteryLine, tft.width() - 8, 8);

  
  tft.setTextDatum(MC_DATUM);
  const size_t nameLength = strlen(predictionName);
  tft.setTextSize(nameLength > 11 ? 2 : 3);
  tft.setTextColor(TFT_WHITE, TFT_BLACK);
  tft.drawString(
      predictionName,
      tft.width() / 2,
      tft.height() / 2
  );

  
  tft.setTextDatum(BC_DATUM);
  tft.setTextSize(2);
  tft.setTextColor(activityColor, TFT_BLACK);
  tft.drawString(
      activityText,
      tft.width() / 2,
      tft.height() - 8
  );
}

//  BLE CALLBACKS 
class ClientCB : public BLEClientCallbacks {
 public:
  void onConnect(BLEClient* c) override {
    (void)c;
    connected = true;
    predictingActive = false;
    pendingPredictionAvailable = false;
    deferredNanoState[0] = '\0';
    setPredictionText("READY");
    setActivity("No movement", TFT_RED);
    drawScreen();
  }

  void onDisconnect(BLEClient* c) override {
    (void)c;
    connected = false;
    predictingActive = false;
    pendingPredictionAvailable = false;
    deferredNanoState[0] = '\0';
    dataChar = nullptr;
    initialConnectionPrinted = false;
    batteryPercentage = -1;
    setPredictionText("DISCONNECTED");
    setActivity("No movement", TFT_RED);
    drawScreen();
  }
};

class ScanCB : public BLEAdvertisedDeviceCallbacks {
 public:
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

//  CONNECTION 
bool connectNano() {
  if (target == nullptr) {
    return false;
  }

  setPredictionText("CONNECTING");
  setActivity("No movement", TFT_YELLOW);
  drawScreen();

  client = BLEDevice::createClient();
  client->setClientCallbacks(new ClientCB());

  if (!client->connect(target)) {
    setPredictionText("CONNECT FAILED");
    setActivity("No movement", TFT_RED);
    drawScreen();
    return false;
  }

  client->setMTU(REQUESTED_MTU);

  BLERemoteService* service = client->getService(serviceUUID);
  if (service == nullptr) {
    client->disconnect();
    setPredictionText("SERVICE MISSING");
    drawScreen();
    return false;
  }

  dataChar = service->getCharacteristic(dataUUID);
  if (dataChar == nullptr) {
    client->disconnect();
    setPredictionText("CHAR MISSING");
    drawScreen();
    return false;
  }

  if (!dataChar->canNotify()) {
    client->disconnect();
    setPredictionText("NO NOTIFY");
    drawScreen();
    return false;
  }

  dataChar->registerForNotify(notifyCB);

  connected = true;
  setPredictionText("READY");
  setActivity("No movement", TFT_RED);
  drawScreen();

  if (!initialConnectionPrinted) {
    Serial.println("# CONNECTED");
    initialConnectionPrinted = true;
  }

  return true;
}

//  MESSAGE HANDLER 
void processStateMessage(const char* nanoState) {
  if (strcmp(nanoState, "PURPLE") == 0) {
    setActivity("Sampling", TFT_PURPLE);
  } else if (strcmp(nanoState, "WHITE") == 0) {
    
    predictingActive = true;
    pendingPredictionAvailable = false;
    predictingStartedMs = millis();
    deferredNanoState[0] = '\0';
    setPredictionText("............");
    setActivity("Predicting", TFT_WHITE);
  } else if (predictingActive) {

    strncpy(deferredNanoState, nanoState, sizeof(deferredNanoState) - 1);
    deferredNanoState[sizeof(deferredNanoState) - 1] = '\0';
    return;
  } else if (strcmp(nanoState, "GREEN") == 0) {
    setActivity("No movement", TFT_GREEN);
  } else if (strcmp(nanoState, "YELLOW") == 0) {
    setActivity("No movement", TFT_YELLOW);
  } else if (strcmp(nanoState, "BLUE") == 0) {
    setActivity("No movement", TFT_BLUE);
  } else if (strcmp(nanoState, "CYAN") == 0) {
    setActivity("No movement", TFT_CYAN);
  } else {

    setActivity("No movement", TFT_RED);
  }

  drawScreen();
}

void processMessage(char* message) {
  if (strncmp(message, "STATE,", 6) == 0) {
    processStateMessage(message + 6);
    return;
  }

  if (strncmp(message, "PRED,", 5) != 0) {
    return;
  }

  char parsedPrediction[32] = {};
  int parsedBattery = -1;

  if (sscanf(
          message,
          "PRED,%31[^,],%d",
          parsedPrediction,
          &parsedBattery
      ) != 2) {
    return;
  }

  parsedBattery = constrain(parsedBattery, 0, 100);


  capitalizeDisplayedPrediction(parsedPrediction);

  if (predictingActive) {
    strncpy(
        pendingPredictionName,
        parsedPrediction,
        sizeof(pendingPredictionName) - 1
    );
    pendingPredictionName[sizeof(pendingPredictionName) - 1] = '\0';
    pendingBatteryPercentage = parsedBattery;
    pendingPredictionAvailable = true;
    return;
  }

  setPredictionText(parsedPrediction);
  batteryPercentage = parsedBattery;
  drawScreen();
}

//  SETUP 
void setup() {
  Serial.begin(115200);

  pinMode(TFT_BL, OUTPUT);
  digitalWrite(TFT_BL, HIGH);

  tft.init();
  tft.setRotation(1);

  batteryPercentage = -1;
  setPredictionText("SCANNING");
  setActivity("No movement", TFT_RED);
  drawScreen();

  BLEDevice::init("");
  scanner = BLEDevice::getScan();
  scanner->setAdvertisedDeviceCallbacks(new ScanCB(), false);
  scanner->setActiveScan(true);
  scanner->setInterval(100);
  scanner->setWindow(90);
}

//  MAIN LOOP 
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


  if (predictingActive &&
      pendingPredictionAvailable &&
      millis() - predictingStartedMs >= PREDICTING_DISPLAY_MS) {
    predictingActive = false;
    pendingPredictionAvailable = false;

    setPredictionText(pendingPredictionName);
    batteryPercentage = pendingBatteryPercentage;

    if (deferredNanoState[0] != '\0') {
      char nextState[sizeof(deferredNanoState)];
      strncpy(nextState, deferredNanoState, sizeof(nextState) - 1);
      nextState[sizeof(nextState) - 1] = '\0';
      deferredNanoState[0] = '\0';
      processStateMessage(nextState);
    } else {
      drawScreen();
    }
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

    setPredictionText("SCANNING");
    setActivity("No movement", TFT_RED);
    drawScreen();

    scanner->start(SCAN_SECONDS, false);
    scanner->clearResults();
  }

  delay(5);
}