"""
tracker.py — Real-time vehicle detection and persistent tracking
CodeAlpha AI Internship — Task 4: Object Detection and Tracking

Pipeline:
  Video file → YOLOv8n detection → BoT-SORT/ByteTrack ID assignment
  → OpenCV annotation → live display window
"""

import sys
from pathlib import Path

import cv2
from ultralytics import YOLO


# COCO class indices for the four vehicle categories we care about.
# Anything outside this set (pedestrians, cyclists, animals, …) is
# suppressed at inference time, keeping the tracker focused on traffic.
VEHICLE_CLASSES: dict[int, str] = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

# 20-colour BGR palette.  Cycling by (track_id % 20) gives each vehicle
# a deterministic, visually distinct colour that is stable across frames.
PALETTE: list[tuple[int, int, int]] = [
    (56,  56,  255), (151, 157, 255), (31,  112, 255), (29,  178, 255),
    (49,  210, 207), (10,  249,  72), (23,  204, 146), (134, 219,  61),
    (52,  147,  26), (187, 212,   0), (168, 153,  44), (255, 194,   0),
    (147,  69, 52),  (255, 115, 100), (236,  24,   0), (255,  56, 132),
    (133,   0,  82), (255,  56, 203), (200, 149, 255), (199,  55, 255),
]


class VideoTracker:
    """
    Encapsulates the full YOLOv8 detection + multi-object tracking pipeline.

    Usage
    -----
    tracker = VideoTracker("data/traffic_demo.mp4")
    tracker.run()   # blocks until video ends or user presses 'q'
    """

    def __init__(self, video_path: str, model_name: str = "yolov8n.pt") -> None:
        """
        Parameters
        ----------
        video_path  : Path to the source video file.
        model_name  : YOLOv8 weights filename.  yolov8n.pt (~6 MB) is
                      auto-downloaded from Ultralytics on first run.
        """
        self._validate_video(video_path)

        # VideoCapture wraps the decoded frame stream; index 0 would be webcam.
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise IOError(
                f"OpenCV could not open '{video_path}'. "
                "The file may be corrupt or in an unsupported codec."
            )

        # YOLO() downloads weights if absent, then loads them onto CPU/GPU.
        self.model = YOLO(model_name)
        self.video_path = video_path

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_video(path: str) -> None:
        """Raise FileNotFoundError before OpenCV ever tries to open the file."""
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Video file not found: '{path}'\n"
                "  → Place your traffic footage at data/traffic_demo.mp4"
            )

    @staticmethod
    def _color_for_id(track_id: int) -> tuple[int, int, int]:
        """Return a BGR colour from PALETTE that is stable for a given track ID."""
        return PALETTE[int(track_id) % len(PALETTE)]

    def _annotate_frame(self, frame, results) -> None:
        """
        Draw bounding boxes and text labels onto *frame* in-place.

        Each label shows:  <class>  ID:<n>  <confidence%>
        A filled rectangle behind the text ensures readability on any background.

        Parameters
        ----------
        frame   : BGR numpy array (modified in-place).
        results : Single ultralytics Results object from model.track().
        """
        boxes = results.boxes
        if boxes is None or len(boxes) == 0:
            return

        for box in boxes:
            # model.track() may yield detections before the tracker has
            # assigned an ID (e.g. first appearance).  Skip those boxes.
            if box.id is None:
                continue

            track_id = int(box.id.item())
            cls_idx  = int(box.cls.item())
            conf     = float(box.conf.item())

            # Only annotate the four vehicle classes defined above.
            if cls_idx not in VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            color = self._color_for_id(track_id)

            # ---- bounding box ----------------------------------------
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness=2)

            # ---- label ---------------------------------------------------
            label = f"{VEHICLE_CLASSES[cls_idx]}  ID:{track_id}  {conf:.0%}"
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )

            # Filled background so text is legible over any image region.
            bg_y1 = max(y1 - text_h - baseline - 6, 0)
            cv2.rectangle(
                frame,
                (x1, bg_y1),
                (x1 + text_w + 2, y1),
                color,
                thickness=-1,  # -1 = filled
            )

            # Black text drawn over the coloured background.
            cv2.putText(
                frame,
                label,
                (x1 + 1, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                thickness=2,
                lineType=cv2.LINE_AA,
            )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self) -> None:
        """
        Main inference loop.

        Reads frames sequentially, runs YOLOv8 tracking on each frame,
        annotates the output, and streams it to a named display window.
        Press 'q' at any time to exit cleanly.
        """
        # Source FPS used only for the diagnostic overlay; playback is
        # constrained by actual inference speed, not waitKey delay.
        source_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_idx  = 0

        print("[INFO] Tracker running — press 'q' in the display window to quit.")

        while True:
            ret, frame = self.cap.read()
            if not ret:
                # End of file or a hardware read failure.
                print("[INFO] Video stream ended.")
                break

            # Resize to a fixed display height so 4K/vertical footage fits on
            # standard monitors without clipping.  Aspect ratio is preserved.
            target_height = 800
            target_width  = int(target_height * frame.shape[1] / frame.shape[0])
            frame = cv2.resize(frame, (target_width, target_height))

            # model.track() runs detection + tracker update in a single call.
            #   persist=True  — tells the tracker to carry its state across
            #                   calls, which is what produces stable IDs.
            #   verbose=False — silences per-frame console output.
            #   classes=…     — restricts NMS output to vehicle indices,
            #                   reducing noise and improving tracker accuracy.
            results = self.model.track(
                source=frame,
                persist=True,
                verbose=False,
                classes=list(VEHICLE_CLASSES.keys()),
            )

            # results is always a list with one element when source is a frame.
            self._annotate_frame(frame, results[0])

            cv2.putText(
                frame,
                f"Frame {frame_idx:05d}  |  src {source_fps:.1f} fps",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Vehicle Tracker — CodeAlpha Task 4", frame)
            frame_idx += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] Exit requested by user.")
                break

        self.release()

    def release(self) -> None:
        """Release the VideoCapture handle and close all OpenCV windows."""
        self.cap.release()
        cv2.destroyAllWindows()


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------

def main() -> None:
    VIDEO_PATH = "data/traffic_demo.mp4"

    try:
        tracker = VideoTracker(video_path=VIDEO_PATH)
        tracker.run()
    except (FileNotFoundError, IOError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
