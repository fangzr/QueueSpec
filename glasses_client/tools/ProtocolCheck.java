package io.queuespec.glass;

import java.nio.file.Files;
import java.nio.file.Paths;

/** Runs the app's real HTTP client on a plain JVM: every preset once, then an unreachable edge. */
public final class ProtocolCheck {
    public static void main(String[] args) throws Exception {
        EdgeClient edge = new EdgeClient(args[0]);
        byte[] jpeg = Files.readAllBytes(Paths.get(args[1]));
        EdgeClient.Reply h = edge.health();
        if (h.code != 200) {
            throw new IllegalStateException("health failed: " + h.code + " " + h.error);
        }
        System.out.println("HEALTH " + h.body);
        for (Preset p : Preset.ALL) {
            EdgeClient.Reply r = edge.query(p.task, p.target, p.toPlay, jpeg, 1000);
            System.out.printf("QUERY %s code=%d bytes=%d upload=%.1fms wait=%.1fms body=%s%n", p.id, r.code,
                    r.requestBytes, r.uploadNs / 1e6, r.waitNs / 1e6, r.error == null ? r.body : r.error);
            if (r.code != 200 || r.error != null) {
                System.exit(1);
            }
        }
        EdgeClient.Reply dead = new EdgeClient("http://127.0.0.1:9").query("navigation", null, null, jpeg, 1000);
        if (dead.error == null) {
            throw new IllegalStateException("an unreachable edge must return an error");
        }
        System.out.println("UNREACHABLE handled: " + dead.error);
    }
}
