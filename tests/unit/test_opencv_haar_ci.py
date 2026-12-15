import importlib.metadata as md
import cv2
import numpy as np
from doc_auth.deepfake.face_detector import _load_face_cascade, detect_faces


def test_opencv_package_and_runtime_version_match() -> None:
    dists = {d.metadata["Name"] for d in md.distributions() if d.metadata.get("Name")}
    pkg_name = next((p for p in ("opencv-python-headless", "opencv-python") if p in dists), None)
    assert pkg_name is not None, f"OpenCV package not found in: {sorted(dists)}"

    pkg_ver = md.version(pkg_name)
    rt_ver = cv2.__version__
    assert pkg_ver.startswith("4.10.0"), pkg_ver
    assert rt_ver.startswith("4.10.0"), rt_ver
    assert pkg_ver.startswith(rt_ver), f"Version mismatch: pkg={pkg_ver} vs runtime={rt_ver}"


def test_haar_face_cascade_loads_and_runs_on_blank_frame() -> None:
    cascade = _load_face_cascade()
    assert cascade is not None and not cascade.empty()
    faces = detect_faces(np.zeros((160, 160, 3), dtype=np.uint8))
    assert isinstance(faces, list)
