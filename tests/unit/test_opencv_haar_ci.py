from pathlib import Path
import cv2


def test_opencv_haar_cascade_available() -> None:
    cascade_dir = Path(cv2.data.haarcascades)
    assert cascade_dir.exists(), f"Missing haarcascades dir: {cascade_dir}"

    cascade_path = cascade_dir / "haarcascade_frontalface_default.xml"
    assert cascade_path.exists(), f"Missing cascade xml: {cascade_path}"

    classifier = cv2.CascadeClassifier(str(cascade_path))
    assert not classifier.empty(), "Failed to load Haar cascade classifier"
