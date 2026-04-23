import math
import time
from typing import List, Optional, Tuple

import cv2

try:
    import mediapipe as mp
except Exception:
    mp = None


LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

EAR_THRESHOLD = 0.21
CLOSED_SECONDS_THRESHOLD = 2.0
ALERT_COOLDOWN_SECONDS = 1.0


def euclidean(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
    return math.dist(p1, p2)


def calculate_ear(eye_points: List[Tuple[int, int]]) -> float:
    p1, p2, p3, p4, p5, p6 = eye_points
    vertical = euclidean(p2, p6) + euclidean(p3, p5)
    horizontal = 2.0 * euclidean(p1, p4)
    if horizontal == 0:
        return 0.0
    return vertical / horizontal


def play_alert() -> None:
    try:
        import winsound

        winsound.Beep(1000, 1200)
    except Exception:
        print("\a\a\a", end="")


class BaseEyeDetector:
    def process(self, frame) -> Tuple[bool, bool, str]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class MediaPipeFaceMeshDetector(BaseEyeDetector):
    def __init__(self) -> None:
        self._mp_face_mesh = mp.solutions.face_mesh
        self._face_mesh = self._mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def _eye_points(self, landmarks, eye_indices: List[int], w: int, h: int) -> List[Tuple[int, int]]:
        points = []
        for idx in eye_indices:
            lm = landmarks[idx]
            points.append((int(lm.x * w), int(lm.y * h)))
        return points

    def process(self, frame) -> Tuple[bool, bool, str]:
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return False, False, "Face not found"

        landmarks = results.multi_face_landmarks[0].landmark
        left_eye_points = self._eye_points(landmarks, LEFT_EYE_IDX, w, h)
        right_eye_points = self._eye_points(landmarks, RIGHT_EYE_IDX, w, h)

        left_ear = calculate_ear(left_eye_points)
        right_ear = calculate_ear(right_eye_points)
        avg_ear = (left_ear + right_ear) / 2.0

        for pt in left_eye_points + right_eye_points:
            cv2.circle(frame, pt, 2, (0, 255, 0), -1)

        eyes_closed = avg_ear < EAR_THRESHOLD
        return True, eyes_closed, f"EAR: {avg_ear:.3f}"

    def close(self) -> None:
        self._face_mesh.close()


class HaarCascadeEyeDetector(BaseEyeDetector):
    def __init__(self) -> None:
        face_xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        eye_xml = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"

        self.face_cascade = cv2.CascadeClassifier(face_xml)
        self.eye_cascade = cv2.CascadeClassifier(eye_xml)

        if self.face_cascade.empty() or self.eye_cascade.empty():
            raise RuntimeError("Haar cascade files could not be loaded.")

    def process(self, frame) -> Tuple[bool, bool, str]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(80, 80),
        )

        if len(faces) == 0:
            return False, False, "Face not found"

        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 180, 0), 2)

        roi_gray = gray[y : y + h, x : x + w]
        roi_color = frame[y : y + h, x : x + w]

        eyes = self.eye_cascade.detectMultiScale(
            roi_gray,
            scaleFactor=1.1,
            minNeighbors=7,
            minSize=(18, 18),
        )

        for ex, ey, ew, eh in eyes[:2]:
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)

        eyes_closed = len(eyes) == 0
        return True, eyes_closed, f"Eyes detected: {len(eyes)}"


def create_detector() -> Tuple[BaseEyeDetector, str]:
    if mp is not None and hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
        try:
            return MediaPipeFaceMeshDetector(), "MediaPipe FaceMesh"
        except Exception as exc:
            print(f"MediaPipe FaceMesh is not available ({exc}), using Haar fallback.")

    return HaarCascadeEyeDetector(), "OpenCV HaarCascade"


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera could not be opened. Check camera permissions and connection.")
        return

    try:
        detector, backend_name = create_detector()
    except Exception as exc:
        print(f"Error while creating detector: {exc}")
        cap.release()
        return

    print(f"Using backend: {backend_name}")

    closed_start_time: Optional[float] = None
    last_alert_time = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Could not read frame.")
            break

        frame = cv2.flip(frame, 1)
        face_found, eyes_closed, metric_text = detector.process(frame)

        now = time.time()
        status_text = "Face not found"
        status_color = (0, 0, 255)

        if face_found:
            if eyes_closed:
                if closed_start_time is None:
                    closed_start_time = now
                closed_duration = now - closed_start_time
                status_text = f"Eyes closed: {closed_duration:.1f}s"
                status_color = (0, 165, 255)

                if (
                    closed_duration >= CLOSED_SECONDS_THRESHOLD
                    and now - last_alert_time >= ALERT_COOLDOWN_SECONDS
                ):
                    play_alert()
                    last_alert_time = now
                    status_text = "ALERT! EYES HAVE BEEN CLOSED TOO LONG"
                    status_color = (0, 0, 255)
            else:
                closed_start_time = None
                status_text = "Eyes are open"
                status_color = (0, 255, 0)
        else:
            closed_start_time = None

        cv2.putText(
            frame,
            f"Backend: {backend_name}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (220, 220, 220),
            2,
        )
        cv2.putText(
            frame,
            metric_text,
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            status_text,
            (20, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            status_color,
            2,
        )
        cv2.putText(
            frame,
            "Exit: press Q",
            (20, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
        )

        cv2.imshow("Eye Closure Detection", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    detector.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
