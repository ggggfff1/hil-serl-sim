"""Threaded video capture wrapper.

Runs camera reads in a background thread so the main loop never blocks
on a slow camera.  Designed to wrap any capture object that exposes
``read() -> (bool, frame)`` and ``close()`` (e.g. OpenCVCapture, RSCapture).
"""
import queue
import threading


class VideoCapture:
    def __init__(self, cap, name=None):
        if name is None:
            name = cap.name
        self.name = name
        self.q = queue.Queue()
        self.cap = cap
        self.t = threading.Thread(target=self._reader)
        self.t.daemon = False
        self.enable = True
        self.t.start()

    def _reader(self):
        while self.enable:
            ret, frame = self.cap.read()
            if not ret:
                break
            if not self.q.empty():
                try:
                    self.q.get_nowait()  # discard previous (unprocessed) frame
                except queue.Empty:
                    pass
            self.q.put(frame)

    def read(self):
        """Return the latest frame (blocks up to 5 s)."""
        return self.q.get(timeout=5)

    def close(self):
        self.enable = False
        self.t.join()
        self.cap.close()
