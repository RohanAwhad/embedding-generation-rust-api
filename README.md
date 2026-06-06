# Embedding Generation API

OpenAI-compatible embedding API in Rust using ONNX Runtime. Serves sentence-transformer models via axum, with ONNX inference on CPU. Supports dynamic batching, mean pooling with attention masking, and L2 normalization.

## Quickstart

### 1. Export model to ONNX

```bash
pip install torch transformers onnx
python3 export_model.py
```

Downloads `sentence-transformers/all-mpnet-base-v2` (768-dim) and exports to `models/all-mpnet-base-v2/`.

### 2. Run the server

```bash
cargo run --release
```

Server starts on `http://0.0.0.0:3000`.

### 3. Generate embeddings

```bash
curl http://localhost:3000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello world", "model": "all-mpnet-base-v2"}'
```

Batch:

```bash
curl http://localhost:3000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": ["text one", "text two"], "model": "all-mpnet-base-v2"}'
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/healthcheck` | Service health + loaded model name |
| GET | `/v1/models` | List available models |
| POST | `/v1/embeddings` | Generate embeddings (OpenAI-compatible) |
| GET | `/docs` | OpenAPI Swagger UI |

### POST `/v1/embeddings`

```json
{
  "input": "string or [\"string\", ...]",
  "model": "all-mpnet-base-v2"
}
```

Response:

```json
{
  "object": "list",
  "data": [
    {
      "object": "embedding",
      "index": 0,
      "embedding": [0.0123, -0.0456, ...]
    }
  ],
  "model": "all-mpnet-base-v2",
  "usage": {
    "prompt_tokens": 6,
    "total_tokens": 6
  }
}
```

## Configuration

| Env var | Default | Description |
|---------|---------|-------------|
| `MODEL_PATH` | `models/all-mpnet-base-v2` | Directory containing `model.onnx` + `tokenizer.json` |
| `MODEL_NAME` | `all-mpnet-base-v2` | Model name returned in API responses |
| `BIND_ADDR` | `0.0.0.0:3000` | Address to bind the server |

## Architecture

```
POST /v1/embeddings
  → axum handler (JSON deserialization)
  → tokenizer.encode_batch()          // HuggingFace tokenizers
  → session.run()                     // ONNX Runtime CPU inference
  → mean_pooling()                    // Attention-masked mean over sequence dim
  → l2_normalize()                    // Unit-length normalization
  → JSON response
```

- **Model**: ONNX Runtime (`ort`) with graph optimization level 3
- **Tokenizer**: HuggingFace `tokenizers` crate (Rust native)
- **Server**: axum 0.8 + tokio
- **Docs**: utoipa OpenAPI + Swagger UI

## Hardware Acceleration

Benchmarked CoreML EP (Apple GPU + ANE) and NEON SIMD on Apple M4. See `docs/benchmark-report.md` for full results. Summary:

- **CoreML EP**: ~2x slower than CPU (dynamic ONNX axes cause compilation failure; every op falls back to CPU)
- **NEON SIMD**: No speedup over LLVM-autovectorized scalar code
- **CPU EP** remains optimal for this model

## Model Size

The ONNX model file is ~418 MB and is gitignored (`/models` directory). The `export_model.py` script is also gitignored (requires a Python venv with torch/transformers).

## Build

```bash
cargo build --release
```

Requires Rust 1.88+.

### Tests

```bash
cargo test
cargo clippy -- -D warnings
cargo fmt --check
```

GitHub Actions CI runs fmt + clippy + check on push to master. A pre-commit hook is also configured.
