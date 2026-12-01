"""CPU edge tools as pure functions for the CPU worker processes of the live runtime.

The board reader, the Gomoku engine and the walking planner reuse the EdgeTools methods of the trace
collector. Edge state (board, depth, detections) comes in as an argument and changes go back as updates,
so a worker process holds no per-query state.
"""
import time

from tools.edge_tools import EdgeTools, Session

FUNCS = {"read_board": EdgeTools._read_board, "gomoku_best_move": EdgeTools._gomoku_best_move,
         "plan_path": EdgeTools._plan_path}
STATE_KEYS = ("board", "game", "depth", "dets")


def apply_state(sess, state):
    for k, v in state.items():
        setattr(sess, k, v)


def updates(sess, state):
    return {k: getattr(sess, k) for k in STATE_KEYS if getattr(sess, k) is not state.get(k)}


def run(action, image, args, state, to_play):
    sess = Session(image, to_play)
    apply_state(sess, state)
    fn = FUNCS.get(action)
    t0 = time.perf_counter()
    if fn is None:
        res = {"error": f"unknown tool {action}"}
    else:
        try:
            res = fn(None, sess, args)
        except Exception as e:  # noqa: BLE001
            res = {"error": f"{type(e).__name__}: {e}"}
    return res, time.perf_counter() - t0, updates(sess, state)


def warm():
    return True
