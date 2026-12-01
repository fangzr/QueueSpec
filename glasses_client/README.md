# QueueSpec glasses client (RayNeo X3 Pro)

An Android 12 app for RayNeo X3 Pro glasses. A tap on the temple captures a frame and asks the selected preset
question; a swipe changes the question. The edge returns the verified answer, which appears in both eyes next to the
queried frame. Per-query device timings are written to `queuespec_log.jsonl` in the app's files folder.

The app talks to the QueueSpec runtime (`runtime/live.py --http 8765`) over the edge's Wi-Fi hotspot. The edge address
is `EDGE` in `MainActivity.java` (default `http://10.42.0.1:8765`, the NetworkManager hotspot address) and is allowed
for clear-text HTTP in `res/xml/network_security.xml`.

## Build

Android SDK 32 with build tools 33.0.2, Android Gradle Plugin 7.4.2 (Gradle 7.6) and Java 11:

```bash
cd glasses_client
echo "sdk.dir=/path/to/android-sdk" > local.properties
gradle --no-daemon assembleDebug     # app/build/outputs/apk/debug/app-debug.apk
```

## Running a session

1. Start a hotspot on the edge and connect the glasses to it. Connect ADB over USB or Wi-Fi.
2. Copy the APK to `$QS_HOME/glasses_client/queuespec-glass.apk` and run `bash tools/glass.sh install`.
3. Start the edge server: `bash tools/glass.sh edge QueueSpec+2hop <run label> [emulated wearers] [seconds]`.
   Policies: `Cloud-only`, `ISP`, `DSP`, `QueueSpec+2hop`. The cloud model is `GLASS_MODEL` and the model whose traces
   train the predictor is `GLASS_TRACE_MODEL`.
4. Ask from the glasses, or from the edge with `bash tools/glass.sh ask <preset> [run label]`.
5. Collect the client log with `bash tools/glass.sh pull`.

Presets: `go_black`, `go_white`, `gomoku_black`, `gomoku_white`, `object_water_bottle`, `object_calendar`,
`object_poker_cards`, `object_can`, `object_tin`, `object_tissue`, `object_stapler`, `navigation`.

`tools/check_protocol.py` and `tools/ProtocolCheck.java` test the HTTP protocol, including requests the server must
reject. Captured frames are sent to the edge and to the cloud model, so avoid recording bystanders.
