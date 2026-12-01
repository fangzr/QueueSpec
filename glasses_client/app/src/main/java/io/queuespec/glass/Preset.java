package io.queuespec.glass;

/** One question the wearer can ask. The edge turns it into the same query text as the evaluation. */
final class Preset {
    final String id;
    final String task;
    final String target;
    final String toPlay;
    final String label;

    private Preset(String id, String task, String target, String toPlay, String label) {
        this.id = id;
        this.task = task;
        this.target = target;
        this.toPlay = toPlay;
        this.label = label;
    }

    private static Preset game(String task, String color, String name) {
        return new Preset(task + "_" + color, task, null, color, name + ": " + color + " to play");
    }

    private static Preset find(String target) {
        return new Preset("object_" + target.replace(' ', '_'), "object", target, null, "Find: " + target);
    }

    static final Preset[] ALL = {
        game("go", "black", "Go"),
        game("go", "white", "Go"),
        game("gomoku", "black", "Gomoku"),
        game("gomoku", "white", "Gomoku"),
        find("water bottle"),
        find("calendar"),
        find("poker cards"),
        find("can"),
        find("tin"),
        find("tissue"),
        find("stapler"),
        new Preset("navigation", "navigation", null, null, "Navigate: way ahead"),
    };

    static int indexOf(String id) {
        for (int i = 0; i < ALL.length; i++) {
            if (ALL[i].id.equals(id)) {
                return i;
            }
        }
        return -1;
    }
}
