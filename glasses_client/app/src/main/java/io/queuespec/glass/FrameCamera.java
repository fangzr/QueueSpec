package io.queuespec.glass;

import android.annotation.SuppressLint;
import android.content.Context;
import android.graphics.ImageFormat;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CameraMetadata;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.params.OutputConfiguration;
import android.hardware.camera2.params.SessionConfiguration;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Size;
import android.view.Surface;

import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.concurrent.Executor;

/** Keeps the camera running so that 3A has converged, and takes one JPEG of about 1920 pixels on request. */
final class FrameCamera {
    interface Shot {
        void done(byte[] jpeg, int width, int height, String error);
    }

    interface State {
        void changed(boolean ready, String detail);
    }

    private static final long SHOT_TIMEOUT_MS = 5000;
    private static final int TARGET_LONG_SIDE = 1920;

    private final CameraManager manager;
    private final String preferredId;
    private final int rotation;
    private final State state;
    private HandlerThread thread;
    private Handler handler;
    private CameraDevice device;
    private CameraCaptureSession session;
    private ImageReader jpegReader;
    private ImageReader previewReader;
    private volatile boolean ready;
    private Shot pending;
    private Runnable watchdog;
    private boolean afContinuous;

    /** @param rotation JPEG rotation in degrees. The stock X3 Pro camera app tags its photos with 180. */
    FrameCamera(Context context, String preferredId, int rotation, State state) {
        this.manager = (CameraManager) context.getSystemService(Context.CAMERA_SERVICE);
        this.preferredId = preferredId;
        this.rotation = rotation;
        this.state = state;
    }

    boolean isReady() {
        return ready;
    }

    @SuppressLint("MissingPermission")
    void open() {
        thread = new HandlerThread("camera");
        thread.start();
        handler = new Handler(thread.getLooper());
        handler.post(() -> {
            try {
                String id = chooseCamera();
                CameraCharacteristics ch = manager.getCameraCharacteristics(id);
                StreamConfigurationMap map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
                Size size = chooseJpegSize(map.getOutputSizes(ImageFormat.JPEG));
                int[] af = ch.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES);
                afContinuous = af != null && Arrays.stream(af)
                        .anyMatch(m -> m == CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
                jpegReader = ImageReader.newInstance(size.getWidth(), size.getHeight(), ImageFormat.JPEG, 2);
                jpegReader.setOnImageAvailableListener(this::onJpeg, handler);
                previewReader = ImageReader.newInstance(640, 480, ImageFormat.YUV_420_888, 3);
                previewReader.setOnImageAvailableListener(r -> {
                    Image img = r.acquireLatestImage();
                    if (img != null) {
                        img.close();
                    }
                }, handler);
                manager.openCamera(id, new CameraDevice.StateCallback() {
                    @Override
                    public void onOpened(CameraDevice d) {
                        device = d;
                        startSession(id, size);
                    }

                    @Override
                    public void onDisconnected(CameraDevice d) {
                        d.close();
                        fail("camera disconnected");
                    }

                    @Override
                    public void onError(CameraDevice d, int code) {
                        d.close();
                        fail("camera error " + code);
                    }
                }, handler);
            } catch (CameraAccessException | RuntimeException e) {
                fail("camera: " + e.getMessage());
            }
        });
    }

    private String chooseCamera() throws CameraAccessException {
        String[] ids = manager.getCameraIdList();
        if (preferredId != null && Arrays.asList(ids).contains(preferredId)) {
            return preferredId;
        }
        String best = null;
        long bestArea = -1;
        for (String id : ids) {
            CameraCharacteristics ch = manager.getCameraCharacteristics(id);
            Integer facing = ch.get(CameraCharacteristics.LENS_FACING);
            StreamConfigurationMap map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            if (facing == null || facing != CameraCharacteristics.LENS_FACING_BACK || map == null) {
                continue;
            }
            Size[] sizes = map.getOutputSizes(ImageFormat.JPEG);
            if (sizes == null) {
                continue;
            }
            for (Size s : sizes) {
                long area = (long) s.getWidth() * s.getHeight();
                if (area > bestArea) {
                    bestArea = area;
                    best = id;
                }
            }
        }
        if (best == null) {
            throw new IllegalStateException("no back camera with JPEG output");
        }
        return best;
    }

    /** The smallest 4:3 size whose long side reaches 1920, or the largest size if there is none. */
    static Size chooseJpegSize(Size[] sizes) {
        Size best = null;
        Size largest = sizes[0];
        for (Size s : sizes) {
            if ((long) s.getWidth() * s.getHeight() > (long) largest.getWidth() * largest.getHeight()) {
                largest = s;
            }
            boolean fourThree = Math.abs(s.getWidth() * 3 - s.getHeight() * 4) <= s.getWidth() / 50;
            if (fourThree && Math.max(s.getWidth(), s.getHeight()) >= TARGET_LONG_SIDE
                    && (best == null || s.getWidth() < best.getWidth())) {
                best = s;
            }
        }
        return best != null ? best : largest;
    }

    private void startSession(String id, Size size) {
        try {
            Executor onCamera = handler::post;
            SessionConfiguration cfg = new SessionConfiguration(SessionConfiguration.SESSION_REGULAR,
                    Arrays.asList(new OutputConfiguration(jpegReader.getSurface()),
                            new OutputConfiguration(previewReader.getSurface())),
                    onCamera, new CameraCaptureSession.StateCallback() {
                        @Override
                        public void onConfigured(CameraCaptureSession s) {
                            session = s;
                            try {
                                CaptureRequest.Builder b = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
                                b.addTarget(previewReader.getSurface());
                                apply3A(b);
                                s.setRepeatingRequest(b.build(), null, handler);
                                ready = true;
                                state.changed(true, "camera " + id + " " + size.getWidth() + "x" + size.getHeight());
                            } catch (CameraAccessException | RuntimeException e) {
                                fail("preview: " + e.getMessage());
                            }
                        }

                        @Override
                        public void onConfigureFailed(CameraCaptureSession s) {
                            fail("camera session failed");
                        }
                    });
            device.createCaptureSession(cfg);
        } catch (CameraAccessException | RuntimeException e) {
            fail("session: " + e.getMessage());
        }
    }

    private void apply3A(CaptureRequest.Builder b) {
        b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO);
        b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON);
        if (afContinuous) {
            b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
        }
    }

    void capture(Shot shot) {
        if (handler == null) {
            shot.done(null, 0, 0, "camera closed");
            return;
        }
        handler.post(() -> {
            if (!ready || pending != null) {
                shot.done(null, 0, 0, ready ? "camera busy" : "camera not ready");
                return;
            }
            pending = shot;
            watchdog = () -> finish(null, 0, 0, "capture timed out");
            handler.postDelayed(watchdog, SHOT_TIMEOUT_MS);
            try {
                CaptureRequest.Builder b = device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
                b.addTarget(jpegReader.getSurface());
                apply3A(b);
                b.set(CaptureRequest.JPEG_QUALITY, (byte) 90);
                b.set(CaptureRequest.JPEG_ORIENTATION, rotation);
                session.capture(b.build(), null, handler);
            } catch (CameraAccessException | RuntimeException e) {
                finish(null, 0, 0, "capture: " + e.getMessage());
            }
        });
    }

    private void onJpeg(ImageReader r) {
        Image img = r.acquireLatestImage();
        if (img == null) {
            return;
        }
        try {
            ByteBuffer buf = img.getPlanes()[0].getBuffer();
            byte[] jpeg = new byte[buf.remaining()];
            buf.get(jpeg);
            finish(jpeg, img.getWidth(), img.getHeight(), null);
        } finally {
            img.close();
        }
    }

    private void finish(byte[] jpeg, int w, int h, String error) {
        Shot s = pending;
        pending = null;
        if (watchdog != null) {
            handler.removeCallbacks(watchdog);
            watchdog = null;
        }
        if (s != null) {
            s.done(jpeg, w, h, error);
        }
    }

    private void fail(String why) {
        ready = false;
        finish(null, 0, 0, why);
        state.changed(false, why);
    }

    void close() {
        ready = false;
        if (handler == null) {
            return;
        }
        Handler h = handler;
        HandlerThread t = thread;
        handler = null;
        thread = null;
        h.post(() -> {
            Shot s = pending;
            pending = null;
            if (watchdog != null) {
                h.removeCallbacks(watchdog);
                watchdog = null;
            }
            if (s != null) {
                s.done(null, 0, 0, "camera closed");
            }
            if (session != null) {
                session.close();
                session = null;
            }
            if (device != null) {
                device.close();
                device = null;
            }
            if (jpegReader != null) {
                jpegReader.close();
                jpegReader = null;
            }
            if (previewReader != null) {
                previewReader.close();
                previewReader = null;
            }
            t.quitSafely();
        });
    }
}
