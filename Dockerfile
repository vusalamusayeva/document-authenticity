FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    APP_HOST=0.0.0.0 \
    APP_PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    tesseract-ocr-eng \
    tesseract-ocr-aze \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.lock ./
COPY src/ ./src/
COPY api/ ./api/
COPY configs/ ./configs/
COPY models/ ./models/

RUN pip install --no-cache-dir -r requirements.lock \
    && pip install --no-cache-dir --no-build-isolation --no-deps . \
    && python -c "import importlib.metadata as md, cv2, numpy as np; dists = {d.metadata['Name'] for d in md.distributions() if d.metadata.get('Name')}; pkg_name = next((p for p in ('opencv-python-headless', 'opencv-python') if p in dists), None); assert pkg_name is not None, 'OpenCV package not installed'; pkg_ver = md.version(pkg_name); rt_ver = cv2.__version__; assert pkg_ver.startswith('4.10.0'), f'Bad pkg ver: {pkg_ver}'; assert rt_ver.startswith('4.10.0'), f'Bad runtime ver: {rt_ver}'; assert pkg_ver.startswith(rt_ver), f'Pkg/runtime mismatch: {pkg_ver} vs {rt_ver}'; from doc_auth.deepfake.face_detector import _load_face_cascade, detect_faces; cascade = _load_face_cascade(); assert not cascade.empty(), 'Haar cascade empty'; faces = detect_faces(np.zeros((160, 160, 3), dtype=np.uint8)); assert isinstance(faces, list); print('IMAGE_OPENCV_HAAR_OK', 'pkg=' + pkg_ver, 'runtime=' + rt_ver)"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/tmp_uploads /app/outputs \
    && chown -R appuser:appuser /app
USER appuser

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
