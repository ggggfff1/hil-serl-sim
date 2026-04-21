"""Threaded video capture wrapper.

Runs camera reads in a background thread so the main loop never blocks
on a slow camera.  Designed to wrap any capture object that exposes
``read() -> (bool, frame)`` and ``close()`` (e.g. OpenCVCapture, RSCapture).
"""
import queue
import threading
import time
import logging

logger = logging.getLogger(__name__)


class VideoCapture:
    def __init__(self, cap, name=None):
        if name is None:
            name = cap.name
        self.name = name
        self.q = queue.Queue()
        self.cap = cap
        self.last_frame = None
        # self._last_ts = None
        self.t = threading.Thread(target=self._reader)
        self.t.daemon = False
        self.enable = True
        self.t.start()

    def _reader(self):
        while self.enable:
            ret, frame = self.cap.read()
            if not ret:
                break
            # now = time.perf_counter()
            # if self._last_ts is not None:
            #     delta = now - self._last_ts
            #     if delta > 0:
            #         fps = 1.0 / delta
            #         logger.info("Camera '%s' fps: %.2f", self.name, fps)
            # self._last_ts = now
            if not self.q.empty():
                try:
                    self.q.get_nowait()  # discard previous (unprocessed) frame
                except queue.Empty:
                    pass
            self.q.put(frame)
            self.last_frame = frame

    def read(self):
        """Return the latest frame without blocking."""
        try:
            frame = self.q.get_nowait()
            self.last_frame = frame
        except queue.Empty:
            frame = self.last_frame
        return frame

    def read_fresh(self, timeout: float = 0.1):
        """Flush any stale buffered frame and wait for the next fresh one.

        Call this after a sleep / delay to ensure the returned image
        reflects the current physical state rather than a pre-delay capture.

        Falls back to ``read()`` if no new frame arrives within *timeout*.
        """
        # Drain anything already buffered (stale)
        drained = None
        while True:
            try:
                drained = self.q.get_nowait()
            except queue.Empty:
                break

        # Wait for the very next frame produced by the background thread
        try:
            frame = self.q.get(timeout=timeout)
            self.last_frame = frame
            return frame
        except queue.Empty:
            # Background thread didn't deliver in time; best-effort fallback
            if drained is not None:
                self.last_frame = drained
                return drained
            return self.last_frame

    def close(self):
        self.enable = False
        self.t.join()
        self.cap.close()
