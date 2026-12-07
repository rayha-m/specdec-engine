# CPU image for the specdec-engine API server.
#
#   docker build -t specdec .
#   docker run -p 8000:8000 -v "$PWD/models:/models:ro" specdec
#   then open http://localhost:8000/docs
#
# Model files are NOT baked into the image (GPT-2 XL alone is 6 GB): they're
# mounted at /models, so one image works with any models you've exported.
# Pick them with -e TARGET_MODEL=... -e DRAFT_MODEL=... (file names without .bin).
#
# Two stages: the first has the C++ compiler and builds libspecdec; the second
# copies only the finished library, so the final image has no build tools.

FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ cmake make \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt ./
COPY include include
COPY src src
COPY tests tests
COPY tools tools
COPY scripts scripts
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j --target specdec

FROM python:3.12-slim
# libgomp1: the OpenMP runtime (multi-core CPU). curl: for the health check.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir "fastapi>=0.110" "uvicorn>=0.29" "tiktoken>=0.7"
# Download GPT-2's tokenizer vocabulary now, so the container needs no internet.
ENV TIKTOKEN_CACHE_DIR=/app/tiktoken-cache
RUN python -c "import tiktoken; tiktoken.get_encoding('gpt2')"
COPY python/specdec /app/specdec
COPY --from=build /src/build/libspecdec.so /app/specdec/libspecdec.so

ENV PYTHONPATH=/app \
    MODEL_DIR=/models \
    DEVICE=cpu \
    TARGET_MODEL=gpt2 \
    DRAFT_MODEL=distilgpt2
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "specdec.server:app", "--host", "0.0.0.0", "--port", "8000"]
