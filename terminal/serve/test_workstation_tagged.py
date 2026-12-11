"""Request-scoped Workstation output and cancellation on a shared pipe."""

import queue
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import StrataEngine  # noqa: E402


class WorkstationTaggedTest(unittest.TestCase):
    def test_streams_and_done_are_isolated_when_one_request_stops(self):
        commands, output = queue.Queue(), queue.Queue()
        engine = StrataEngine("unused", [], lazy=True)
        engine.proc = SimpleNamespace(stdout=iter(output.get, None), poll=lambda: None)
        engine.gen = 1
        engine.tagged_queue = True
        engine.tagged_lock = threading.Lock()
        engine.tagged_inbox = {}
        engine.lines = queue.Queue()
        engine.slot_q, engine.slot_busy = [], []
        engine.silence_s = engine.DRAIN_TIMEOUT_S = 5
        engine._send = commands.put
        pump = threading.Thread(target=engine._pump, daemon=True)
        pump.start()

        def consume(token, stop):
            cancel = threading.Event()
            result = []
            for value in engine._generate_tagged([token], 4, {}, cancel, None):
                if value is not None:
                    result.append(value)
                    if stop:
                        cancel.set()
            return result, engine.last

        def frame(tag, text):
            output.put(f"Q {tag} {text}\n")

        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                stopped = pool.submit(consume, 7, True)
                complete = pool.submit(consume, 9, False)
                samples = [commands.get(timeout=3).split() for _ in range(2)]
                tags = {int(sample[-1]): sample[1] for sample in samples}
                a, b = tags[7], tags[9]
                frame(a, "RESUME 1")
                frame(b, "RESUME 0")
                frame(b, "T 91")
                frame(a, "T 71")
                self.assertEqual(commands.get(timeout=3), f"QSTOP {a}")
                frame(b, "T 92")
                frame(a, "DONE 1 1 1 2 cancel 0 0 1")
                frame(b, "DONE 2 1 3 4 length 1 2 0")
                a_tokens, a_stats = stopped.result(timeout=3)
                b_tokens, b_stats = complete.result(timeout=3)
                self.assertEqual(a_tokens, [71])
                self.assertEqual(b_tokens, [91, 92])
                self.assertEqual((a_stats["finish"], a_stats["reused"]), ("cancel", 1))
                self.assertEqual((b_stats["finish"], b_stats["drafts_accepted"]), ("length", 1))
                self.assertTrue(engine.lines.empty())
                self.assertEqual(engine.tagged_inbox, {})
        finally:
            output.put(None)
            pump.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
