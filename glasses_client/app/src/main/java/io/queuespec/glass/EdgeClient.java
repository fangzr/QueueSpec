package io.queuespec.glass;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.Base64;

/** HTTP client of the edge runtime. It has no Android imports, so the protocol can be tested on a plain JVM. */
final class EdgeClient {
    static final class Reply {
        int code;
        String body = "";
        String error;
        long requestBytes;
        long uploadNs;
        long waitNs;
        long downloadNs;
    }

    private static final int CHUNK = 16 * 1024;
    private final String base;

    EdgeClient(String base) {
        this.base = base;
    }

    Reply health() {
        Reply r = new Reply();
        HttpURLConnection c = null;
        try {
            c = (HttpURLConnection) new URL(base + "/health").openConnection();
            c.setConnectTimeout(2000);
            c.setReadTimeout(3000);
            r.code = c.getResponseCode();
            r.body = readAll(r.code < 400 ? c.getInputStream() : c.getErrorStream());
        } catch (IOException e) {
            r.error = e.getClass().getSimpleName() + ": " + e.getMessage();
        } finally {
            if (c != null) {
                c.disconnect();
            }
        }
        return r;
    }

    Reply query(String task, String target, String toPlay, byte[] jpeg, int wearer) {
        Reply r = new Reply();
        byte[] body = encode(task, target, toPlay, jpeg, wearer);
        r.requestBytes = body.length;
        HttpURLConnection c = null;
        long t0 = System.nanoTime();
        try {
            c = (HttpURLConnection) new URL(base + "/query").openConnection();
            c.setConnectTimeout(3000);
            c.setReadTimeout(310_000);  // the edge gives up after 300 s
            c.setDoOutput(true);
            c.setRequestMethod("POST");
            c.setRequestProperty("Content-Type", "application/json");
            c.setFixedLengthStreamingMode(body.length);
            try (OutputStream out = c.getOutputStream()) {
                for (int off = 0; off < body.length; off += CHUNK) {
                    out.write(body, off, Math.min(CHUNK, body.length - off));
                }
                out.flush();
            }
            long t1 = System.nanoTime();
            r.uploadNs = t1 - t0;
            r.code = c.getResponseCode();
            long t2 = System.nanoTime();
            r.waitNs = t2 - t1;
            r.body = readAll(r.code < 400 ? c.getInputStream() : c.getErrorStream());
            r.downloadNs = System.nanoTime() - t2;
        } catch (IOException e) {
            r.error = e.getClass().getSimpleName() + ": " + e.getMessage();
        } finally {
            if (c != null) {
                c.disconnect();
            }
        }
        return r;
    }

    static byte[] encode(String task, String target, String toPlay, byte[] jpeg, int wearer) {
        StringBuilder head = new StringBuilder("{\"task\":").append(quote(task));
        head.append(",\"wearer\":").append(wearer);
        if (target != null) {
            head.append(",\"target\":").append(quote(target));
        }
        if (toPlay != null) {
            head.append(",\"to_play\":").append(quote(toPlay));
        }
        head.append(",\"image_b64\":\"");
        byte[] a = head.toString().getBytes(StandardCharsets.UTF_8);
        byte[] b = Base64.getEncoder().encode(jpeg);
        byte[] z = "\"}".getBytes(StandardCharsets.UTF_8);
        byte[] all = new byte[a.length + b.length + z.length];
        System.arraycopy(a, 0, all, 0, a.length);
        System.arraycopy(b, 0, all, a.length, b.length);
        System.arraycopy(z, 0, all, a.length + b.length, z.length);
        return all;
    }

    private static String quote(String s) {
        StringBuilder q = new StringBuilder("\"");
        for (int i = 0; i < s.length(); i++) {
            char ch = s.charAt(i);
            if (ch == '"' || ch == '\\') {
                q.append('\\').append(ch);
            } else if (ch < 0x20) {
                q.append(String.format("\\u%04x", (int) ch));
            } else {
                q.append(ch);
            }
        }
        return q.append('"').toString();
    }

    private static String readAll(InputStream in) throws IOException {
        if (in == null) {
            return "";
        }
        try (InputStream s = in) {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] buf = new byte[4096];
            int n;
            while ((n = s.read(buf)) > 0) {
                out.write(buf, 0, n);
            }
            return new String(out.toByteArray(), StandardCharsets.UTF_8);
        }
    }
}
