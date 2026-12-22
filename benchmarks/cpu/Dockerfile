# Build from the directory created by bundle.sh with wheels in wheels/.
# The final image includes the model and requires no network or GPU.
FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS deps
COPY wheels/ /wheels/
COPY requirements-linux.txt /requirements.txt
RUN python -m pip install --disable-pip-version-check --no-cache-dir --target=/deps \
    --only-binary=:all: --no-compile --no-index --find-links=/wheels --require-hashes -r /requirements.txt

FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
WORKDIR /opt/moss
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY --from=deps /deps /usr/local/lib/python3.12/site-packages/
# setup.sh deliberately creates private files on the host. The image must
# work with both the unprivileged default and a caller-supplied Docker UID.
COPY --chmod=0444 *.py README.md SHA256SUMS Dockerfile requirements-linux.txt ./
COPY --chmod=0444 licenses/*.txt ./licenses/
COPY --chmod=0555 bin/ ./bin/
COPY --chmod=0444 models/mixed.gguf models/campplus.onnx ./models/
# BuildKit can apply the file mode to newly created parent directories, too.
RUN chmod 0555 /opt/moss /opt/moss/licenses /opt/moss/models
USER 10001:10001
RUN sha256sum -c SHA256SUMS && \
    test -x bin/avx2/moss-transcribe && test -x bin/avx512/moss-transcribe && test -x bin/amx/moss-transcribe && \
    python -c 'import numpy, scipy.optimize, rapidfuzz, onnxruntime'
WORKDIR /work
ENTRYPOINT ["python", "/opt/moss/launch.py"]
CMD ["--help"]
