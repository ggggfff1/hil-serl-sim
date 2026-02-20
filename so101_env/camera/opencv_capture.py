"""OpenCV camera capture for standard USB cameras.

Provides the same interface as RSCapture (read/close) so it can be
wrapped with VideoCapture for threaded, non-blocking operation.
"""
import cv2
import numpy as np


class OpenCVCapture:
    """Capture frames from an OpenCV-compatible camera (USB webcam, etc.).

    Parameters
    ----------
    name : str
        Human-readable name for logging.
    device_id : int or str
        Camera index (0, 1, 2, ...) or device path ("/dev/video0").
    dim : tuple of int
        Desired resolution (width, height).
    fps : int
        Desired frame rate.
    """

    def __init__(self, name: str, device_id=0, dim=(640, 480), fps=30):
        self.name = name
        self.device_id = device_id
        self.dim = dim

        self._cap = cv2.VideoCapture(device_id)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Failed to open camera '{name}' (device {device_id}). "
                "Check connection and device ID."
            )

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, dim[0])
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, dim[1])
        self._cap.set(cv2.CAP_PROP_FPS, fps)
        # Minimize buffer to reduce stale frames (V4L2 backend supports this)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Verify with a test read
        ret, frame = self._cap.read()
        if not ret:
            raise RuntimeError(f"Camera '{name}' opened but failed to read a frame.")

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Camera '{name}': device={device_id}, resolution={actual_w}x{actual_h}")

    def read(self):
        """Read one frame.

        Returns
        -------
        tuple (bool, np.ndarray or None)
            (success, frame_rgb).  Frame is in RGB order.
        """
        ret, frame = self._cap.read()
        if ret:
            return True, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return False, None

    def close(self):
        """Release the camera device."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
