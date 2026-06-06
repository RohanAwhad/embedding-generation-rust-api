mod embedding;

use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::{Arc, Mutex};
use utoipa::{OpenApi, ToSchema};
use utoipa_swagger_ui::SwaggerUi;

use embedding::EmbeddingModel;

#[derive(Clone)]
struct AppState {
    model: Arc<Mutex<EmbeddingModel>>,
}

#[derive(OpenApi)]
#[openapi(
    paths(healthcheck, list_models, create_embedding),
    components(schemas(
        EmbeddingRequest, EmbeddingResponse, EmbeddingData, Usage,
        ModelsResponse, ModelInfo, HealthResponse,
    )),
    tags(
        (name = "Embeddings", description = "Embedding generation API")
    )
)]
struct ApiDoc;

#[derive(Serialize, ToSchema)]
struct HealthResponse {
    status: String,
    model: String,
}

#[derive(Serialize, ToSchema)]
struct ModelsResponse {
    object: String,
    data: Vec<ModelInfo>,
}

#[derive(Serialize, ToSchema)]
struct ModelInfo {
    id: String,
    object: String,
    owned_by: String,
}

#[derive(Deserialize, ToSchema)]
struct EmbeddingRequest {
    input: Input,
    model: String,
}

#[derive(Deserialize, ToSchema)]
#[serde(untagged)]
enum Input {
    Single(String),
    Multiple(Vec<String>),
}

#[derive(Serialize, ToSchema)]
struct EmbeddingResponse {
    object: String,
    data: Vec<EmbeddingData>,
    model: String,
    usage: Usage,
}

#[derive(Serialize, ToSchema)]
struct EmbeddingData {
    object: String,
    index: u32,
    embedding: Vec<f32>,
}

#[derive(Serialize, ToSchema)]
struct Usage {
    prompt_tokens: u32,
    total_tokens: u32,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: ErrorDetail,
}

#[derive(Serialize)]
struct ErrorDetail {
    message: String,
    #[serde(rename = "type")]
    error_type: String,
}

#[utoipa::path(
    get,
    path = "/healthcheck",
    tag = "Embeddings",
    responses(
        (status = 200, description = "Service is healthy", body = HealthResponse)
    )
)]
async fn healthcheck(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let model = state.model.lock().unwrap();
    Json(HealthResponse {
        status: "ok".into(),
        model: model.name.clone(),
    })
}

#[utoipa::path(
    get,
    path = "/v1/models",
    tag = "Embeddings",
    responses(
        (status = 200, description = "List available models", body = ModelsResponse)
    )
)]
async fn list_models(State(state): State<Arc<AppState>>) -> Json<ModelsResponse> {
    let model = state.model.lock().unwrap();
    Json(ModelsResponse {
        object: "list".into(),
        data: vec![ModelInfo {
            id: model.name.clone(),
            object: "model".into(),
            owned_by: "local".into(),
        }],
    })
}

#[utoipa::path(
    post,
    path = "/v1/embeddings",
    tag = "Embeddings",
    request_body = EmbeddingRequest,
    responses(
        (status = 200, description = "Embeddings generated successfully", body = EmbeddingResponse),
        (status = 400, description = "Invalid request")
    )
)]
async fn create_embedding(
    State(state): State<Arc<AppState>>,
    Json(req): Json<EmbeddingRequest>,
) -> impl IntoResponse {
    let mut model = state.model.lock().unwrap();

    if req.model != model.name {
        let error = ErrorResponse {
            error: ErrorDetail {
                message: format!(
                    "Model '{}' not found. Available model: '{}'",
                    req.model, model.name
                ),
                error_type: "invalid_request_error".into(),
            },
        };
        return (StatusCode::BAD_REQUEST, Json(error)).into_response();
    }

    let texts: Vec<String> = match req.input {
        Input::Single(text) => vec![text],
        Input::Multiple(texts) => texts,
    };

    let prompt_tokens: u32 = texts
        .iter()
        .map(|t| model.count_tokens(t).unwrap_or(0))
        .sum();

    match model.embed(&texts) {
        Ok(embeddings) => {
            let data: Vec<EmbeddingData> = embeddings
                .into_iter()
                .enumerate()
                .map(|(i, embedding)| EmbeddingData {
                    object: "embedding".into(),
                    index: i as u32,
                    embedding,
                })
                .collect();

            let response = EmbeddingResponse {
                object: "list".into(),
                data,
                model: model.name.clone(),
                usage: Usage {
                    prompt_tokens,
                    total_tokens: prompt_tokens,
                },
            };

            (StatusCode::OK, Json(response)).into_response()
        }
        Err(e) => {
            let error = ErrorResponse {
                error: ErrorDetail {
                    message: format!("Embedding failed: {e}"),
                    error_type: "server_error".into(),
                },
            };
            (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response()
        }
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();

    let model_path = std::env::var("MODEL_PATH")
        .unwrap_or_else(|_| "models/all-mpnet-base-v2".to_string());
    let model_name = std::env::var("MODEL_NAME")
        .unwrap_or_else(|_| "all-mpnet-base-v2".to_string());

    tracing::info!("Loading model from: {}", model_path);
    let model = Arc::new(Mutex::new(EmbeddingModel::load(
        Path::new(&model_path),
        &model_name,
    )?));
    tracing::info!("Model '{}' loaded successfully", model_name);

    let state = Arc::new(AppState { model });

    let app = Router::new()
        .merge(SwaggerUi::new("/docs").url("/api-docs/openapi.json", ApiDoc::openapi()))
        .route("/healthcheck", get(healthcheck))
        .route("/v1/models", get(list_models))
        .route("/v1/embeddings", post(create_embedding))
        .with_state(state);

    let bind_addr = std::env::var("BIND_ADDR").unwrap_or_else(|_| "0.0.0.0:3000".to_string());
    tracing::info!("Starting server on {}", bind_addr);

    let listener = tokio::net::TcpListener::bind(&bind_addr).await?;
    axum::serve(listener, app).await?;

    Ok(())
}
