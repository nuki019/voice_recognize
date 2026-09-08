FROM nvidia/cuda:12.4.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/.cache/huggingface \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    MODELSCOPE_OFFLINE=1 \
    MODELSCOPE_CACHE=/workspace/.cache/modelscope \
    PYTHONPATH=/workspace

WORKDIR /workspace

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3.10 python3.10-venv python3-pip \
       libsndfile1 ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && python3.10 -m venv /opt/venv

ENV PATH=/opt/venv/bin:$PATH
COPY requirements-lock.txt /workspace/requirements-lock.txt
RUN pip install --upgrade pip==24.3.1 \
    && pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchaudio==2.5.1 \
    && pip install -r /workspace/requirements-lock.txt \
    && pip check

COPY run_test.py config.json generate_model_inventory.py demo_input.jsonl demo_run_test.sh demo.sh /workspace/
COPY config/ /workspace/config/
COPY runtime/ /workspace/runtime/
COPY runtime/ /workspace/src/
COPY model/ /workspace/model/
COPY doc/ /workspace/doc/
COPY compatibility/ /workspace/compatibility/
COPY README.md model/model_manifest.json /workspace/

RUN chmod +x /workspace/demo_run_test.sh /workspace/demo.sh \
    && python -m py_compile /workspace/run_test.py /workspace/runtime/r2g4_runtime.py /workspace/runtime/text_postprocess.py \
    && python /workspace/run_test.py --input /workspace/demo_input.jsonl --output /tmp/demo.json \
       --runtime-report /tmp/demo.runtime.json --backend stub --backend-config '{"content":""}'

ENTRYPOINT ["python", "/workspace/run_test.py"]
