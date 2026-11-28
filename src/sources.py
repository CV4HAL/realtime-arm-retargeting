"""Frame sources: a camera index or a video file (for replay and benchmarks).

`--source 0` (or the old `--camera 0`) opens a camera. `--source path/to/clip.mp4` opens a file.
For files, `--realtime` paces frames at the file's FPS (otherwise they come as fast as the
pipeline takes them, for benchmarks) and `--loop` restarts at the end; without `--loop` the end of
the file ends the run cleanly.
"""
import time
from pathlib import Path

import cv2


def parse_source(value):
    """'0' -> 0 (camera index); anything else -> Path to a video file."""
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if text.lstrip("-").isdigit():
        return int(text)
    return Path(text).expanduser()


class FrameSource:
    def __init__(self, source, realtime=False, loop=False):
        self.source = parse_source(source)
        self.is_file = isinstance(self.source, Path)
        self.realtime = realtime and self.is_file
        self.loop = loop and self.is_file
        self.finished = False
        self.frames_read = 0
        self.loops = 0
        if self.is_file and not self.source.exists():
            raise FileNotFoundError(f"Video file not found: {self.source}")
        self.cap = cv2.VideoCapture(str(self.source) if self.is_file else self.source)
        fps = self.cap.get(cv2.CAP_PROP_FPS) if self.cap.isOpened() else 0.0
        self.fps = fps if fps and fps > 0 else None
        self._period = 1.0 / self.fps if self.fps else None
        self._next = None

    def isOpened(self):
        return self.cap.isOpened()

    def read(self):
        ok, frame = self.cap.read()
        if not ok and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.loops += 1
            ok, frame = self.cap.read()
        if not ok:
            if self.is_file:
                self.finished = True
            return False, None
        self.frames_read += 1
        if self.realtime and self._period:
            now = time.perf_counter()
            if self._next is None:
                self._next = now
            self._next += self._period
            delay = self._next - now
            if delay > 0:
                time.sleep(delay)
        return True, frame

    def describe(self):
        info = {"kind": "file" if self.is_file else "camera",
                "source": str(self.source), "fps": self.fps,
                "realtime": self.realtime, "loop": self.loop}
        if self.cap.isOpened():
            info["width"] = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            info["height"] = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            if self.is_file:
                info["frame_count"] = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return info

    def release(self):
        self.cap.release()
