#include <Arduino.h>
#include <WiFi.h>
#include <esp_wifi.h>
#include <esp_idf_version.h>

// ================= CHOOSE ROLE (enable exactly one) =================
#define ROLE_INITIATOR
//#define ROLE_RESPONDER
#define RESPONDER_ID 1            // responders only: 1, 2, 3, 4

// ================= SHARED SETTINGS =================
static const char*   SSID_PREFIX = "FTM_PAD_";     // SSIDs become FTM_PAD_1, FTM_PAD_2, ...
static const char*   FTM_PASS    = "ftmpad1234";
static const uint8_t FTM_CHANNEL = 6;              // all anchors on the SAME channel (no channel hopping)


// =====================================================================
//                              RESPONDER
// =====================================================================
#if defined(ROLE_RESPONDER)

void setup() {
  Serial.begin(115200);
  delay(500);

  char ssid[24];
  snprintf(ssid, sizeof(ssid), "%s%d", SSID_PREFIX, RESPONDER_ID);

  WiFi.mode(WIFI_AP);
  WiFi.softAP(ssid, FTM_PASS, FTM_CHANNEL, 0, 4, true);   // last arg = FTM responder
  WiFi.setSleep(false);
  esp_wifi_set_bandwidth(WIFI_IF_AP, WIFI_BW_HT20);       // FTM works on 20 MHz

  Serial.printf("FTM responder #%d | SSID=%s CH=%d | MAC=%s\n",
                RESPONDER_ID, ssid, FTM_CHANNEL, WiFi.softAPmacAddress().c_str());
}

void loop() {
  static uint32_t last = 0;
  if (millis() - last > 10000) {                           // heartbeat: stops if the board resets/crashes
    last = millis();
    Serial.printf("[responder %d alive] free heap=%u B\n", RESPONDER_ID, (unsigned)ESP.getFreeHeap());
  }
  delay(100);
}


// =====================================================================
//                              INITIATOR
// =====================================================================
#elif defined(ROLE_INITIATOR)

#include <Preferences.h>

// ---- Anchors ----
static const int   NUM_RESP = 2;                           // number of ground responders (1..4)
// Anchor positions on the ground in YOUR coordinate frame, metres (index 0 = responder 1, ...).
// Measure these with a tape measure. Default: pad edges 1 m apart.
static const float ANCHOR_X[4] = {0.0f, 0.71f, 0.0f, 0.71f};
static const float ANCHOR_Y[4] = {0.0f, 0.0f, 0.71f, 0.71f};

// ---- Tunables ----
static const int      FRAMES       = 16;     // FTM frames per session: 16, 24, 32 or 64
static const int      BURST_PERIOD = 2;      // x100 ms
static const int      MEDIAN_N     = 5;      // sliding median window per responder
static const float    EMA_ALPHA    = 0.5f;   // final smoothing (1.0 = off)
static const int      CAL_SAMPLES  = 15;     // sessions per calibration point
static const uint32_t STALE_MS     = 3000;   // a responder with no good reading for this long -> nan
static const float    TARGET_M     = 0.3f;

#define ASSOCIATE_TO_FIRST 0   // set to 1 to also associate to responder 1 (only if you get status=5 on all)

struct Resp {
  uint8_t  mac[6];
  uint8_t  ch;
  bool     found;
  float    calA, calB;                   // true = calA * raw + calB
  float    win[MEDIAN_N];
  int      cnt, idx;
  float    ema;
  bool     emaInit;
  float    filt;                         // latest filtered, calibrated distance
  uint32_t lastOk;
  bool     valid;
};
Resp R[4];

static const int MAX_PTS = 10;
float ptTrue[4][MAX_PTS], ptRaw[4][MAX_PTS];
int   nPts[4] = {0, 0, 0, 0};

Preferences prefs;
float altitudeM = 0.0f;

// values filled by the Wi-Fi event handler
volatile bool     gReport = false;
volatile int      gStatus = -1;
volatile uint32_t gDistCm = 0;

// ---------------------------------------------------------------------
// Called from the Wi-Fi event task: keep it short.
void onFtmReport(arduino_event_id_t event, arduino_event_info_t info) {
  gStatus = (int)info.wifi_ftm_report.status;
  gDistCm = info.wifi_ftm_report.dist_est;      // one-way distance, centimetres
#if ESP_IDF_VERSION < ESP_IDF_VERSION_VAL(6, 0, 0)
  free(info.wifi_ftm_report.ftm_report_data);   // driver allocates it per report: MUST be freed
#endif
  gReport = true;
}

// ---------------------------------------------------------------------
float medianOf(float *src, int n) {
  float a[16];
  if (n > 16) n = 16;
  for (int i = 0; i < n; i++) a[i] = src[i];
  for (int i = 1; i < n; i++) {
    float k = a[i]; int j = i - 1;
    while (j >= 0 && a[j] > k) { a[j + 1] = a[j]; j--; }
    a[j + 1] = k;
  }
  return (n % 2) ? a[n / 2] : 0.5f * (a[n / 2 - 1] + a[n / 2]);
}

// ---------------------------------------------------------------------
// Persistent calibration
void saveCal(int i) {
  char ka[8], kb[8];
  snprintf(ka, sizeof(ka), "a%d", i);
  snprintf(kb, sizeof(kb), "b%d", i);
  prefs.begin("ftm", false);
  prefs.putFloat(ka, R[i].calA);
  prefs.putFloat(kb, R[i].calB);
  prefs.end();
}

void loadCal() {
  prefs.begin("ftm", true);
  for (int i = 0; i < 4; i++) {
    char ka[8], kb[8];
    snprintf(ka, sizeof(ka), "a%d", i);
    snprintf(kb, sizeof(kb), "b%d", i);
    R[i].calA = prefs.getFloat(ka, 1.0f);
    R[i].calB = prefs.getFloat(kb, 0.0f);
  }
  prefs.end();
}

void showCal() {
  for (int i = 0; i < NUM_RESP; i++) {
    Serial.printf("Responder %d: true = %.4f * raw + %.4f\n", i + 1, R[i].calA, R[i].calB);
    for (int k = 0; k < nPts[i]; k++)
      Serial.printf("   point %d: true=%.3f m  raw=%.3f m\n", k, ptTrue[i][k], ptRaw[i][k]);
  }
  Serial.printf("Altitude: %.2f m\n", altitudeM);
}

// ---------------------------------------------------------------------
bool findResponders() {
  Serial.println("Scanning for responders...");
  WiFi.disconnect();
  int n = WiFi.scanNetworks(false, false, false, 300);
  for (int i = 0; i < NUM_RESP; i++) R[i].found = false;

  for (int s = 0; s < n; s++) {
    String ss = WiFi.SSID(s);
    for (int i = 0; i < NUM_RESP; i++) {
      char name[24];
      snprintf(name, sizeof(name), "%s%d", SSID_PREFIX, i + 1);
      if (ss == name) {
        memcpy(R[i].mac, WiFi.BSSID(s), 6);
        R[i].ch = WiFi.channel(s);
        R[i].found = true;
        Serial.printf("  #%d %s  MAC=%02X:%02X:%02X:%02X:%02X:%02X  CH=%d  RSSI=%d\n",
                      i + 1, name, R[i].mac[0], R[i].mac[1], R[i].mac[2],
                      R[i].mac[3], R[i].mac[4], R[i].mac[5], R[i].ch, WiFi.RSSI(s));
      }
    }
  }
  WiFi.scanDelete();

  int cnt = 0;
  for (int i = 0; i < NUM_RESP; i++) cnt += R[i].found;
  Serial.printf("Found %d/%d responders\n", cnt, NUM_RESP);

#if ASSOCIATE_TO_FIRST
  if (R[0].found) {
    char name[24];
    snprintf(name, sizeof(name), "%s1", SSID_PREFIX);
    WiFi.begin(name, FTM_PASS, R[0].ch);
    uint32_t t0 = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - t0 < 10000) delay(100);
    Serial.println(WiFi.status() == WL_CONNECTED ? "Associated to #1" : "Association to #1 FAILED");
    esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20);
  }
#endif
  return cnt == NUM_RESP;
}

// ---------------------------------------------------------------------
// One FTM session with responder i. Returns raw (uncalibrated) distance in metres.
bool measureOnce(int i, float &rawMeters) {
  if (!R[i].found) return false;

  wifi_ftm_initiator_cfg_t cfg = {};
  memcpy(cfg.resp_mac, R[i].mac, 6);
  cfg.channel      = R[i].ch;
  cfg.frm_count    = FRAMES;
  cfg.burst_period = BURST_PERIOD;

  gReport = false;
  if (esp_wifi_ftm_initiate_session(&cfg) != ESP_OK) return false;

  uint32_t t0 = millis();
  while (!gReport && millis() - t0 < 3000) delay(2);

  if (!gReport) {                              // timed out: terminate so the next session can allocate
    esp_wifi_ftm_end_session();
    delay(100);
    return false;
  }

  if (gStatus != (int)FTM_STATUS_SUCCESS) Serial.printf("FTM fail resp %d status=%d\n", i + 1, gStatus);
  if (gStatus != (int)FTM_STATUS_SUCCESS) return false;

  rawMeters = gDistCm / 100.0f;
  return true;
}

// ---------------------------------------------------------------------
// Per-responder median + EMA filter on the calibrated distance
void updateFilter(int i, float calMeters) {
  Resp &r = R[i];
  r.win[r.idx] = calMeters;
  r.idx = (r.idx + 1) % MEDIAN_N;
  if (r.cnt < MEDIAN_N) r.cnt++;
  float med = medianOf(r.win, r.cnt);
  r.ema = r.emaInit ? EMA_ALPHA * med + (1 - EMA_ALPHA) * r.ema : med;
  r.emaInit = true;
  r.filt = r.ema;
  r.lastOk = millis();
  r.valid = true;
}

// ---------------------------------------------------------------------
// Position from the available ranges (uses horizontal range = sqrt(d^2 - altitude^2)).
bool solvePosition(float &outA, float &outB) {
  float r[4]; int idx[4]; int m = 0;
  for (int i = 0; i < NUM_RESP; i++) {
    if (R[i].valid && millis() - R[i].lastOk < STALE_MS) {
      float d = R[i].filt;
      r[m] = (d > altitudeM) ? sqrtf(d * d - altitudeM * altitudeM) : 0.0f;
      idx[m] = i;
      m++;
    }
  }
  if (m < 2) return false;

  float x0 = ANCHOR_X[idx[0]], y0 = ANCHOR_Y[idx[0]];

  if (m == 2) {                                // 2 anchors: along-line distance + perpendicular distance
    float x1 = ANCHOR_X[idx[1]], y1 = ANCHOR_Y[idx[1]];
    float L = hypotf(x1 - x0, y1 - y0);
    if (L < 0.05f) return false;
    float s  = (r[0] * r[0] - r[1] * r[1] + L * L) / (2 * L);
    float p2 = r[0] * r[0] - s * s;
    outA = s;
    outB = p2 > 0 ? sqrtf(p2) : 0.0f;
    return true;
  }

  // 3+ anchors: linear least squares for (x, y)
  float a11 = 0, a12 = 0, a22 = 0, b1 = 0, b2 = 0;
  for (int k = 1; k < m; k++) {
    float xk = ANCHOR_X[idx[k]], yk = ANCHOR_Y[idx[k]];
    float ax = 2 * (xk - x0), ay = 2 * (yk - y0);
    float c = r[0] * r[0] - r[k] * r[k] + xk * xk - x0 * x0 + yk * yk - y0 * y0;
    a11 += ax * ax; a12 += ax * ay; a22 += ay * ay;
    b1 += ax * c;   b2 += ay * c;
  }
  float det = a11 * a22 - a12 * a12;
  if (fabsf(det) < 1e-6f) return false;        // anchors are collinear
  outA = (b1 * a22 - b2 * a12) / det;
  outB = (a11 * b2 - a12 * b1) / det;
  return true;
}

// ---------------------------------------------------------------------
// Calibration
void calibratePoint(int id, float trueM) {
  int i = id - 1;
  if (i < 0 || i >= NUM_RESP) { Serial.println("Bad responder id."); return; }
  if (nPts[i] >= MAX_PTS) { Serial.println("Table full (use 'clear <id>')."); return; }
  Serial.printf("Responder %d: collecting %d sessions at %.2f m...\n", id, CAL_SAMPLES, trueM);
  float v[CAL_SAMPLES]; int n = 0, tries = 0;
  while (n < CAL_SAMPLES && tries < CAL_SAMPLES * 4) {
    float r;
    if (measureOnce(i, r)) v[n++] = r;
    tries++;
  }
  if (n < 5) { Serial.println("Too few valid sessions."); return; }
  float med = medianOf(v, n);
  float mn = v[0], mx = v[0];
  for (int k = 1; k < n; k++) { if (v[k] < mn) mn = v[k]; if (v[k] > mx) mx = v[k]; }
  ptTrue[i][nPts[i]] = trueM; ptRaw[i][nPts[i]] = med; nPts[i]++;
  Serial.printf("Point saved: true=%.2f m  raw median=%.3f m  spread=[%.2f, %.2f] (n=%d)\n",
                trueM, med, mn, mx, n);
}

void fitCal(int id) {
  int i = id - 1;
  if (i < 0 || i >= NUM_RESP) { Serial.println("Bad responder id."); return; }
  int n = nPts[i];
  if (n == 0) { Serial.println("No points. Use: cal <id> <metres>"); return; }
  if (n == 1) {
    R[i].calA = 1.0f; R[i].calB = ptTrue[i][0] - ptRaw[i][0];
  } else {
    float sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int k = 0; k < n; k++) {
      sx += ptRaw[i][k]; sy += ptTrue[i][k];
      sxx += ptRaw[i][k] * ptRaw[i][k]; sxy += ptRaw[i][k] * ptTrue[i][k];
    }
    float den = n * sxx - sx * sx;
    if (fabsf(den) < 1e-6f) { Serial.println("Points too similar."); return; }
    R[i].calA = (n * sxy - sx * sy) / den;
    R[i].calB = (sy - R[i].calA * sx) / n;
    float se = 0;
    for (int k = 0; k < n; k++) {
      float e = R[i].calA * ptRaw[i][k] + R[i].calB - ptTrue[i][k];
      se += e * e;
    }
    Serial.printf("Responder %d fit residual RMS: %.3f m (target %.2f m)\n", id, sqrtf(se / n), TARGET_M);
  }
  saveCal(i);
  showCal();
}

void handleSerial() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  int id; float v;
  if (sscanf(line.c_str(), "cal %d %f", &id, &v) == 2)       calibratePoint(id, v);
  else if (sscanf(line.c_str(), "fit %d", &id) == 1)          fitCal(id);
  else if (sscanf(line.c_str(), "clear %d", &id) == 1) {
    if (id >= 1 && id <= NUM_RESP) { nPts[id - 1] = 0; R[id - 1].calA = 1; R[id - 1].calB = 0; saveCal(id - 1); Serial.println("Cleared."); }
  }
  else if (sscanf(line.c_str(), "alt %f", &v) == 1)           { altitudeM = v; Serial.printf("Altitude = %.2f m\n", v); }
  else if (line == "show")                                    showCal();
}

// ---------------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  delay(1000);

  for (int i = 0; i < 4; i++) { R[i] = Resp(); R[i].calA = 1.0f; }
  loadCal();

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20);          // FTM works on 20 MHz
  WiFi.onEvent(onFtmReport, ARDUINO_EVENT_WIFI_FTM_REPORT);

  Serial.println("\nESP32 FTM MULTI-ANCHOR INITIATOR");
  Serial.println("Commands: cal <id> <m> | fit <id> | show | clear <id> | alt <m>");
  Serial.println("Output  : $FTM,ms,d1,d2,...,posA,posB");
  showCal();

  while (!findResponders()) delay(1000);
}

// ---------------------------------------------------------------------
void loop() {
  static int  failCycles = 0, rescanFails = 0;
  static uint32_t cycles = 0;

  handleSerial();

  int okCount = 0;
  for (int i = 0; i < NUM_RESP; i++) {
    handleSerial();
    float raw;
    if (measureOnce(i, raw)) {
      updateFilter(i, R[i].calA * raw + R[i].calB);
      okCount++;
    }
  }

  if (okCount == 0) {
    if (++failCycles >= 5) {                   // nothing heard for 5 cycles: rescan, then restart if hopeless
      Serial.printf("No FTM results | free heap=%u B. Rescanning...\n", (unsigned)ESP.getFreeHeap());
      esp_wifi_ftm_end_session();
      delay(200);
      rescanFails = findResponders() ? 0 : rescanFails + 1;
      if (rescanFails >= 5) {
        Serial.println("Responders lost repeatedly. Restarting...");
        delay(200);
        ESP.restart();                         // calibration is stored in flash
      }
      failCycles = 0;
    }
    delay(50);
    return;
  }
  failCycles = 0;

  // ---- output ----
  Serial.printf("$FTM,%lu", (unsigned long)millis());
  for (int i = 0; i < NUM_RESP; i++) {
    if (R[i].valid && millis() - R[i].lastOk < STALE_MS) Serial.printf(",%.2f", R[i].filt);
    else                                                  Serial.print(",nan");
  }
  float pa, pb;
  if (solvePosition(pa, pb)) Serial.printf(",%.2f,%.2f", pa, pb);
  else                       Serial.print(",nan,nan");
  Serial.println();

  if (++cycles % 50 == 0) Serial.printf("[free heap %u B]\n", (unsigned)ESP.getFreeHeap());
  delay(10);
}

#else
#error "Define ROLE_INITIATOR or ROLE_RESPONDER"
#endif
