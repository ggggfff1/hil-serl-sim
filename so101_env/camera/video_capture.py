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

    def close(self):
        self.enable = False
        self.t.join()
        self.cap.close()
