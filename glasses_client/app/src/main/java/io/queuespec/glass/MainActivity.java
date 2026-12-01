package io.queuespec.glass;

import android.Manifest;
import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.graphics.Matrix;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.media.ExifInterface;
import android.net.wifi.WifiInfo;
import android.net.wifi.WifiManager;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.util.TypedValue;
import android.view.Choreographer;
import android.view.GestureDetector;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.view.WindowManager;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Glasses client of the QueueSpec edge. A tap photographs the scene and asks the selected question, a swipe
 * selects another question, and the verified answer appears on both eyes. Every query appends one line with
 * device-side timings to queuespec_log.jsonl in the app's external files folder.
 */
public final class MainActivity extends Activity {
    private static final String EDGE = "http://10.42.0.1:8765";
    private static final int WEARER = 1000;
    private static final int REQ_CAMERA = 7;
    private static final int DEFAULT_ROTATION = 180;  // the stock camera app tags X3 Pro photos with 180 degrees
    private static final int GREEN = Color.rgb(0, 255, 110);
    private static final int AMBER = Color.rgb(255, 190, 0);
    private static final int RED = Color.rgb(255, 80, 60);

    private final Handler ui = new Handler(Looper.getMainLooper());
    private final ExecutorService net = Executors.newSingleThreadExecutor();
    private final EdgeClient edge = new EdgeClient(EDGE);
    private final TextView[] heads = new TextView[2];
    private final TextView[] bodies = new TextView[2];
    private final ImageView[] thumbs = new ImageView[2];  // the frame the answer refers to, shown beside it

    private SharedPreferences prefs;
    private GestureDetector gestures;
    private FrameCamera camera;
    private File logFile;
    private int preset;
    private int seq;
    private boolean busy;
    private String policy = "?";
    private String model = "?";
    private String runLabel = "";
    private String cameraInfo = "camera off";
    private long readySince = -1;  // elapsedRealtime when the preview became ready, -1 while the camera is closed
    private int commandToken;      // a newer ADB command cancels an older one that still waits for the camera
    // ADB only: the next query sends this JPEG from the app's files folder instead of a new photo. Such queries
    // are logged with a "replay" field so that they never mix with measured runs.
    private String replayName;
    private String activeReplay;

    // Power save delays every frame the access point sends to the glasses by up to a beacon interval, which
    // slows the TCP acknowledgements of an upload and the answer itself, so the app holds a Wi-Fi lock while in front.
    private WifiManager wifi;
    private WifiManager.WifiLock wifiLock;
    private WifiManager.WifiLock perfLock;
    private String wifiMode = "none";

    // Gravity in device axes at the moment of capture, logged so that the frame orientation can be checked offline.
    private SensorManager sensors;
    private final float[] gravity = new float[3];
    private boolean haveGravity;
    private float[] shotGravity;
    private final SensorEventListener gravityListener = new SensorEventListener() {
        @Override
        public void onSensorChanged(SensorEvent e) {
            System.arraycopy(e.values, 0, gravity, 0, 3);
            haveGravity = true;
        }

        @Override
        public void onAccuracyChanged(Sensor s, int accuracy) {
        }
    };

    /** ADB commands wait this long after the preview starts, so that exposure and focus have settled. */
    private static final long SETTLE_MS = 1500;
    private static final long COMMAND_TIMEOUT_MS = 10000;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        prefs = getSharedPreferences("glass", MODE_PRIVATE);
        preset = Math.max(0, Math.min(prefs.getInt("preset", 0), Preset.ALL.length - 1));
        seq = prefs.getInt("seq", 0);
        logFile = new File(getExternalFilesDir(null), "queuespec_log.jsonl");
        wifi = (WifiManager) getApplicationContext().getSystemService(Context.WIFI_SERVICE);
        if (wifi != null) {
            // Both locks are held: the system enables low-latency mode where the chip supports it and otherwise
            // falls back to the high-performance lock, which also disables power save.
            wifiLock = wifi.createWifiLock(WifiManager.WIFI_MODE_FULL_LOW_LATENCY, "queuespec-low-latency");
            wifiLock.setReferenceCounted(false);
            perfLock = wifi.createWifiLock(WifiManager.WIFI_MODE_FULL_HIGH_PERF, "queuespec-high-perf");
            perfLock.setReferenceCounted(false);
            wifiMode = "low_latency+high_perf";
        }
        sensors = (SensorManager) getSystemService(Context.SENSOR_SERVICE);
        setContentView(buildEyes());
        gestures = new GestureDetector(this, new GestureDetector.SimpleOnGestureListener() {
            @Override
            public boolean onDown(MotionEvent e) {
                return true;
            }

            @Override
            public boolean onSingleTapUp(MotionEvent e) {
                ask();
                return true;
            }

            @Override
            public boolean onFling(MotionEvent a, MotionEvent b, float vx, float vy) {
                if (a == null || Math.abs(b.getX() - a.getX()) < 40) {
                    return false;
                }
                select(preset + (b.getX() > a.getX() ? 1 : -1));
                return true;
            }
        });
        showIdle();
        handleCommand(getIntent());
    }

    /** The display is 1280x480 with one 640x480 panel per eye, so everything is drawn twice. */
    private View buildEyes() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.HORIZONTAL);
        root.setBackgroundColor(Color.BLACK);
        for (int i = 0; i < 2; i++) {
            LinearLayout eye = new LinearLayout(this);
            eye.setOrientation(LinearLayout.VERTICAL);
            eye.setPadding(44, 40, 44, 40);
            heads[i] = new TextView(this);
            heads[i].setTextSize(TypedValue.COMPLEX_UNIT_PX, 24);
            heads[i].setTextColor(GREEN);
            heads[i].setAlpha(0.8f);
            bodies[i] = new TextView(this);
            bodies[i].setTextSize(TypedValue.COMPLEX_UNIT_PX, 36);
            bodies[i].setTextColor(GREEN);
            thumbs[i] = new ImageView(this);
            thumbs[i].setScaleType(ImageView.ScaleType.FIT_START);
            thumbs[i].setVisibility(View.GONE);
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setPadding(0, 22, 0, 0);
            LinearLayout.LayoutParams tp = new LinearLayout.LayoutParams(256, 192);
            tp.setMargins(0, 6, 20, 0);
            row.addView(thumbs[i], tp);
            row.addView(bodies[i], new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
            eye.addView(heads[i]);
            eye.addView(row);
            root.addView(eye, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1f));
        }
        return root;
    }

    @Override
    protected void onResume() {
        super.onResume();
        WindowInsetsController bars = getWindow().getInsetsController();
        if (bars != null) {
            bars.hide(WindowInsets.Type.systemBars());
            bars.setSystemBarsBehavior(WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
        }
        if (wifiLock != null) {
            wifiLock.acquire();
            perfLock.acquire();
        }
        Sensor g = sensors == null ? null : sensors.getDefaultSensor(Sensor.TYPE_GRAVITY);
        if (g != null) {
            sensors.registerListener(gravityListener, g, SensorManager.SENSOR_DELAY_NORMAL);
        }
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            openCamera();
        } else {
            requestPermissions(new String[] {Manifest.permission.CAMERA}, REQ_CAMERA);
        }
        checkEdge();
    }

    @Override
    protected void onPause() {
        closeCamera();
        if (sensors != null) {
            sensors.unregisterListener(gravityListener);
        }
        if (wifiLock != null && wifiLock.isHeld()) {
            wifiLock.release();
        }
        if (perfLock != null && perfLock.isHeld()) {
            perfLock.release();
        }
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        net.shutdown();
        super.onDestroy();
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] perms, int[] results) {
        if (code != REQ_CAMERA) {
            return;
        }
        if (results.length > 0 && results[0] == PackageManager.PERMISSION_GRANTED) {
            openCamera();
        } else {
            show("Camera permission needed", "Grant it over ADB, then reopen the app.", RED);
        }
    }

    private void openCamera() {
        if (camera != null) {
            return;
        }
        String id = prefs.getString("camera", null);
        int rotation = prefs.getInt("rotation", DEFAULT_ROTATION);
        camera = new FrameCamera(this, id, rotation, (ready, detail) -> ui.post(() -> {
            cameraInfo = detail;
            readySince = ready ? SystemClock.elapsedRealtime() : -1;
            if (!busy) {
                if (ready) {
                    showIdle();
                } else {
                    show("Camera problem", detail, RED);
                }
            }
        }));
        camera.open();
    }

    private void closeCamera() {
        readySince = -1;
        if (camera != null) {
            camera.close();
            camera = null;
        }
    }

    private void checkEdge() {
        net.execute(() -> {
            EdgeClient.Reply r = edge.health();
            ui.post(() -> {
                if (r.error == null && r.code == 200) {
                    try {
                        JSONObject o = new JSONObject(r.body);
                        policy = o.optString("policy", "?");
                        model = o.optString("model", "?");
                    } catch (JSONException e) {
                        policy = "?";
                    }
                } else {
                    policy = "offline";
                }
                if (!busy) {
                    showIdle();
                }
            });
        });
    }

    // ------------------------------------------------------------------ input
    @Override
    public boolean dispatchTouchEvent(MotionEvent e) {
        return gestures.onTouchEvent(e) || super.dispatchTouchEvent(e);
    }

    @Override
    public boolean dispatchGenericMotionEvent(MotionEvent e) {
        return gestures.onTouchEvent(e) || super.dispatchGenericMotionEvent(e);
    }

    @Override
    public boolean onKeyDown(int key, KeyEvent e) {
        switch (key) {
            case KeyEvent.KEYCODE_DPAD_CENTER:
            case KeyEvent.KEYCODE_ENTER:
                ask();
                return true;
            case KeyEvent.KEYCODE_DPAD_RIGHT:
            case KeyEvent.KEYCODE_DPAD_DOWN:
                select(preset + 1);
                return true;
            case KeyEvent.KEYCODE_DPAD_LEFT:
            case KeyEvent.KEYCODE_DPAD_UP:
                select(preset - 1);
                return true;
            default:
                return super.onKeyDown(key, e);
        }
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleCommand(intent);
    }

    /** Commands from ADB, accepted only through the DUMP-protected alias. See README for examples. */
    private void handleCommand(Intent i) {
        if (i == null || i.getComponent() == null || !i.getComponent().getClassName().endsWith(".AdbControl")) {
            return;
        }
        if (i.hasExtra("run")) {
            runLabel = i.getStringExtra("run");
        }
        if (i.hasExtra("preset")) {
            int p = Preset.indexOf(i.getStringExtra("preset"));
            if (p < 0) {
                show("Unknown preset", String.valueOf(i.getStringExtra("preset")), RED);
                return;
            }
            select(p);
        }
        if (i.hasExtra("camera") || i.hasExtra("rotation")) {
            SharedPreferences.Editor ed = prefs.edit();
            if (i.hasExtra("camera")) {
                ed.putString("camera", i.getStringExtra("camera"));
            }
            if (i.hasExtra("rotation")) {
                ed.putInt("rotation", parseRotation(i.getStringExtra("rotation")));
            }
            ed.apply();
            closeCamera();
            ui.postDelayed(this::openCamera, 500);
        }
        String cmd = i.getStringExtra("cmd");
        String replay = i.getStringExtra("replay");
        if (replay != null) {
            if (!replay.matches("[A-Za-z0-9_.-]+\\.jpg")) {
                show("Bad replay name", replay, RED);
                return;
            }
            replayName = replay;
        }
        if ("health".equals(cmd)) {
            checkEdge();
        } else if ("ask".equals(cmd) || "frame".equals(cmd)) {
            // Delivering an intent pauses and resumes the activity, which closes and reopens the camera, so the
            // command waits until the preview is running again and has settled.
            runWhenReady(cmd, ++commandToken, SystemClock.elapsedRealtime());
        }
    }

    private void runWhenReady(String cmd, int token, long since) {
        if (token != commandToken) {
            return;
        }
        long now = SystemClock.elapsedRealtime();
        boolean ready = camera != null && camera.isReady() && readySince >= 0 && !busy;
        if (ready && now - readySince >= SETTLE_MS) {
            if ("ask".equals(cmd)) {
                ask();
            } else {
                testFrame();
            }
        } else if (now - since < COMMAND_TIMEOUT_MS) {
            ui.postDelayed(() -> runWhenReady(cmd, token, since), 100);
        } else {
            show(busy ? "Busy" : "Camera not ready", busy ? "A query is still running" : cameraInfo, RED);
        }
    }

    private static int parseRotation(String s) {
        try {
            int r = Integer.parseInt(s);
            return r == 0 || r == 90 || r == 180 || r == 270 ? r : DEFAULT_ROTATION;
        } catch (NumberFormatException e) {
            return DEFAULT_ROTATION;
        }
    }

    private void select(int p) {
        if (busy) {
            return;
        }
        preset = Math.floorMod(p, Preset.ALL.length);
        prefs.edit().putInt("preset", preset).apply();
        showIdle();
    }

    // ------------------------------------------------------------------ query
    private void ask() {
        if (busy) {
            return;
        }
        final String replay = replayName;
        replayName = null;
        if (replay == null && (camera == null || !camera.isReady())) {
            show("Camera not ready", cameraInfo, RED);
            return;
        }
        busy = true;
        activeReplay = replay;
        shotGravity = haveGravity ? gravity.clone() : null;
        final Preset p = Preset.ALL[preset];
        final int id = ++seq;
        prefs.edit().putInt("seq", seq).apply();
        final long wallMs = System.currentTimeMillis();
        final long t0 = SystemClock.elapsedRealtimeNanos();
        setThumb(null);
        show(p.label, "Capturing", AMBER);
        FrameCamera.Shot shot = (jpeg, w, h, err) -> {
            final long tShot = SystemClock.elapsedRealtimeNanos();
            if (err != null) {
                ui.post(() -> finishQuery(p, id, wallMs, t0, tShot, 0, 0, null, err));
                return;
            }
            final Bitmap thumb = thumbnail(jpeg);
            ui.post(() -> {
                setThumb(thumb);
                show(p.label, "Thinking", AMBER);
            });
            net.execute(() -> {
                EdgeClient.Reply r = edge.query(p.task, p.target, p.toPlay, jpeg, WEARER);
                ui.post(() -> finishQuery(p, id, wallMs, t0, tShot, w, h, r, r.error));
            });
        };
        if (replay != null) {
            net.execute(() -> loadReplay(replay, shot));
        } else {
            camera.capture(shot);
        }
    }

    private void loadReplay(String name, FrameCamera.Shot shot) {
        try {
            byte[] jpeg = Files.readAllBytes(new File(getExternalFilesDir(null), name).toPath());
            BitmapFactory.Options o = new BitmapFactory.Options();
            o.inJustDecodeBounds = true;
            BitmapFactory.decodeByteArray(jpeg, 0, jpeg.length, o);
            shot.done(jpeg, o.outWidth, o.outHeight, o.outWidth > 0 ? null : "replay is not a JPEG");
        } catch (IOException e) {
            shot.done(null, 0, 0, "replay: " + e.getMessage());
        }
    }

    /** A small upright copy of the frame. The camera stores the rotation as an EXIF tag, so it is applied here. */
    private static Bitmap thumbnail(byte[] jpeg) {
        BitmapFactory.Options o = new BitmapFactory.Options();
        o.inSampleSize = 4;
        Bitmap b = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.length, o);
        if (b == null) {
            return null;
        }
        int deg = 0;
        try {
            int tag = new ExifInterface(new ByteArrayInputStream(jpeg))
                    .getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL);
            deg = tag == ExifInterface.ORIENTATION_ROTATE_90 ? 90
                    : tag == ExifInterface.ORIENTATION_ROTATE_180 ? 180
                    : tag == ExifInterface.ORIENTATION_ROTATE_270 ? 270 : 0;
        } catch (IOException e) {
            deg = 0;
        }
        if (deg == 0) {
            return b;
        }
        Matrix m = new Matrix();
        m.postRotate(deg);
        return Bitmap.createBitmap(b, 0, 0, b.getWidth(), b.getHeight(), m, true);
    }

    private void finishQuery(Preset p, int id, long wallMs, long t0, long tShot, int w, int h,
                             EdgeClient.Reply r, String transportError) {
        JSONObject answer = null;
        String error = transportError;
        if (error == null && r != null) {
            try {
                answer = new JSONObject(r.body);
                if (r.code != 200) {
                    error = "HTTP " + r.code + ": " + answer.optString("error");
                } else if (!answer.isNull("error")) {
                    error = answer.optString("error");
                }
            } catch (JSONException e) {
                error = "bad reply (HTTP " + r.code + ")";
            }
        }
        final String shownError = error;
        final JSONObject shownAnswer = answer;
        if (error != null) {
            show(p.label, error, RED);
        } else {
            show(p.label + "  |  " + policy, answer.optString("answer"), GREEN);
        }
        // The text reaches the panel on the frame after the one that draws it, so stamp the time two frames later.
        Choreographer.getInstance().postFrameCallback(f1 ->
                Choreographer.getInstance().postFrameCallback(f2 -> {
                    long tShown = SystemClock.elapsedRealtimeNanos();
                    busy = false;
                    writeLog(p, id, wallMs, t0, tShot, tShown, w, h, r, shownAnswer, shownError);
                }));
    }

    private void writeLog(Preset p, int id, long wallMs, long t0, long tShot, long tShown, int w, int h,
                          EdgeClient.Reply r, JSONObject answer, String error) {
        try {
            JSONObject o = new JSONObject();
            o.put("seq", id).put("run", runLabel).put("policy", policy).put("model", model);
            if (activeReplay != null) {
                o.put("replay", activeReplay);
            }
            o.put("preset", p.id).put("task", p.task);
            o.put("target", p.target == null ? JSONObject.NULL : p.target);
            o.put("to_play", p.toPlay == null ? JSONObject.NULL : p.toPlay);
            o.put("wall_ms", wallMs).put("width", w).put("height", h);
            o.put("capture_ms", ms(tShot - t0)).put("e2e_ms", ms(tShown - t0));
            if (r != null) {
                o.put("http", r.code).put("request_bytes", r.requestBytes);
                o.put("upload_ms", ms(r.uploadNs)).put("wait_ms", ms(r.waitNs)).put("download_ms", ms(r.downloadNs));
            }
            if (answer != null) {
                for (String k : new String[] {"qid", "answer", "latency", "equivalent", "turns", "frame",
                        "edge_upload_ms", "edge_ms"}) {
                    if (answer.has(k)) {
                        o.put(k, answer.get(k));
                    }
                }
            }
            o.put("error", error == null ? JSONObject.NULL : error);
            putLink(o);
            final String line = o.toString() + "\n";
            net.execute(() -> append(line));
        } catch (JSONException e) {
            show("Log error", String.valueOf(e.getMessage()), RED);
        }
    }

    /** Wi-Fi lock, link state and the gravity vector at capture, in Android device axes. */
    private void putLink(JSONObject o) throws JSONException {
        o.put("wifi_lock", wifiLock != null && wifiLock.isHeld() ? wifiMode : "none");
        WifiInfo wi = wifi == null ? null : wifi.getConnectionInfo();
        if (wi != null) {
            o.put("rssi", wi.getRssi()).put("link_mbps", wi.getLinkSpeed());
            o.put("tx_mbps", wi.getTxLinkSpeedMbps()).put("rx_mbps", wi.getRxLinkSpeedMbps());
        }
        if (shotGravity != null) {
            JSONArray g = new JSONArray();
            for (float v : shotGravity) {
                g.put(Math.round(v * 100) / 100.0);
            }
            o.put("gravity", g);
        }
    }

    private static double ms(long ns) {
        return Math.round(ns / 1e4) / 100.0;
    }

    private void append(String line) {
        try (FileOutputStream out = new FileOutputStream(logFile, true)) {
            out.write(line.getBytes(StandardCharsets.UTF_8));
        } catch (IOException e) {
            ui.post(() -> show("Log error", String.valueOf(e.getMessage()), RED));
        }
    }

    /** Saves one frame on the glasses without sending it, to check the camera choice and rotation. */
    private void testFrame() {
        if (busy || camera == null || !camera.isReady()) {
            show("Camera not ready", cameraInfo, RED);
            return;
        }
        busy = true;
        shotGravity = haveGravity ? gravity.clone() : null;
        String metaText;
        try {
            JSONObject meta = new JSONObject();
            meta.put("camera", cameraInfo).put("rotation", prefs.getInt("rotation", DEFAULT_ROTATION));
            putLink(meta);
            metaText = meta.toString() + "\n";
        } catch (JSONException e) {
            metaText = "{}\n";
        }
        final String metaLine = metaText;
        show("Test frame", "Capturing", AMBER);
        camera.capture((jpeg, w, h, err) -> {
            if (err != null) {
                ui.post(() -> {
                    busy = false;
                    show("Test frame", err, RED);
                });
                return;
            }
            net.execute(() -> {
                String msg = w + "x" + h + ", " + jpeg.length / 1024 + " KB saved";
                File dir = getExternalFilesDir(null);
                try (FileOutputStream out = new FileOutputStream(new File(dir, "test_frame.jpg"));
                     FileOutputStream meta = new FileOutputStream(new File(dir, "test_frame.json"))) {
                    out.write(jpeg);
                    meta.write(metaLine.getBytes(StandardCharsets.UTF_8));
                } catch (IOException e) {
                    msg = String.valueOf(e.getMessage());
                }
                final String shown = msg;
                ui.post(() -> {
                    busy = false;
                    show("Test frame", shown, GREEN);
                });
            });
        });
    }

    // ------------------------------------------------------------------ display
    /** Shows the frame in a box of at most 256x240 px that keeps its aspect, so portrait frames leave no gap. */
    private void setThumb(Bitmap b) {
        for (int i = 0; i < 2; i++) {
            if (b != null) {
                float k = Math.min(256f / b.getWidth(), 240f / b.getHeight());
                LinearLayout.LayoutParams tp = (LinearLayout.LayoutParams) thumbs[i].getLayoutParams();
                tp.width = Math.round(b.getWidth() * k);
                tp.height = Math.round(b.getHeight() * k);
                thumbs[i].setLayoutParams(tp);
            }
            thumbs[i].setImageBitmap(b);
            thumbs[i].setVisibility(b == null ? View.GONE : View.VISIBLE);
            bodies[i].setTextSize(TypedValue.COMPLEX_UNIT_PX, b == null ? 36 : 30);
        }
    }

    private void showIdle() {
        setThumb(null);
        String edgeLine = "offline".equals(policy) ? "edge offline" : "edge: " + policy;
        show(edgeLine + "  |  " + cameraInfo, Preset.ALL[preset].label + "\n\nTap to ask, swipe to change",
                "offline".equals(policy) ? AMBER : GREEN);
    }

    private void show(String head, String body, int color) {
        for (int i = 0; i < 2; i++) {
            heads[i].setText(head);
            bodies[i].setText(body);
            bodies[i].setTextColor(color);
        }
    }
}
