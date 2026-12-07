FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY plato_loop ./plato_loop
COPY eccs_wiki ./eccs_wiki
COPY visuals ./visuals
COPY paper ./paper
COPY cartridges ./cartridges
COPY experiments/results ./experiments/results

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir safetensors numpy && \
    pip install --no-cache-dir --no-deps -e .

EXPOSE 8765

CMD ["sh", "-c", "python3 -m eccs_wiki.server --host 0.0.0.0 --port ${PORT:-8765}"]
