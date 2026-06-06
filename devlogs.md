# Devlogs

## 2026-06-05 — Initial implementation

- Scaffolded Rust project with axum + ort + tokenizers + utoipa
- Implemented 4 endpoints: `/healthcheck`, `/v1/models`, `/v1/embeddings`, `/docs`
- API follows OpenAI embeddings format (single/batch input, usage stats, error responses)
- ONNX inference via `ort` v2.0.0-rc.12 (needed ndarray version sync to 0.17)
- Tokenization via HuggingFace `tokenizers` crate
- Swagger UI via `utoipa-swagger-ui` v9 (v8 only supports axum 0.7)
- Session wrapped in `Arc<Mutex<>>` since `Session::run` requires `&mut self`
- Model config via env vars: `MODEL_PATH`, `MODEL_NAME`, `BIND_ADDR`

**Pending:** test with actual ONNX model file; add `encoding_format: base64` support
