use anyhow::{Context, Result};
use ndarray::Array2;
use ort::{
    session::{builder::GraphOptimizationLevel, Session},
    value::Value,
};
use std::path::Path;

use tokenizers::Tokenizer;

pub struct EmbeddingModel {
    session: Session,
    tokenizer: Tokenizer,
    pub name: String,
}

impl EmbeddingModel {
    pub fn load(model_dir: &Path, name: &str) -> Result<Self> {
        let onnx_path = model_dir.join("model.onnx");
        let tokenizer_path = model_dir.join("tokenizer.json");

        let session = Session::builder()
            .map_err(|e| anyhow::anyhow!("Failed to create session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("Failed to set optimization level: {e}"))?
            .commit_from_file(onnx_path)
            .map_err(|e| anyhow::anyhow!("Failed to load ONNX model: {e}"))?;

        let mut tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {e}"))?;

        tokenizer.with_padding(None);
        let _ = tokenizer.with_truncation(None);

        Ok(Self {
            session,
            tokenizer,
            name: name.to_string(),
        })
    }

    pub fn count_tokens(&self, text: &str) -> Result<u32> {
        let encoding = self
            .tokenizer
            .encode(text.to_string(), true)
            .map_err(|e| anyhow::anyhow!("Tokenization failed: {e}"))?;
        Ok(encoding.len() as u32)
    }

    pub fn embed(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(vec![]);
        }

        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|e| anyhow::anyhow!("Tokenization failed: {e}"))?;

        let batch_size = texts.len();
        let max_len = encodings.iter().map(|e| e.len()).max().unwrap_or(0);

        let mut input_ids = Array2::<i64>::zeros((batch_size, max_len));
        let mut attention_mask = Array2::<i64>::zeros((batch_size, max_len));
        let mut token_type_ids = Array2::<i64>::zeros((batch_size, max_len));

        for (i, encoding) in encodings.iter().enumerate() {
            let ids = encoding.get_ids();
            let mask = encoding.get_attention_mask();
            let type_ids = encoding.get_type_ids();
            let len = ids.len();

            for j in 0..len {
                input_ids[[i, j]] = ids[j] as i64;
                attention_mask[[i, j]] = mask[j] as i64;
                token_type_ids[[i, j]] = type_ids[j] as i64;
            }
        }

        let outputs = self.session.run(ort::inputs![
            "input_ids" => Value::from_array(input_ids.clone().into_dyn())
                .map_err(|e| anyhow::anyhow!("Failed to create input tensor: {e}"))?,
            "attention_mask" => Value::from_array(attention_mask.clone().into_dyn())
                .map_err(|e| anyhow::anyhow!("Failed to create attention mask tensor: {e}"))?,
            "token_type_ids" => Value::from_array(token_type_ids.into_dyn())
                .map_err(|e| anyhow::anyhow!("Failed to create token type ids tensor: {e}"))?,
        ])?;

        let (_name, value) = outputs.iter().next().context("Model produced no outputs")?;
        let (_shape, data) = value
            .try_extract_tensor::<f32>()
            .context("Failed to extract output tensor")?;

        let hidden_dim = _shape.last().copied().unwrap_or(768) as usize;
        let embeddings = mean_pooling(data, &attention_mask, batch_size, max_len, hidden_dim);
        let embeddings = l2_normalize(&embeddings, batch_size);

        Ok(embeddings)
    }
}

fn mean_pooling(
    hidden: &[f32],
    attention_mask: &Array2<i64>,
    batch_size: usize,
    seq_len: usize,
    hidden_dim: usize,
) -> Vec<Vec<f32>> {
    let mut result = Vec::with_capacity(batch_size);

    for i in 0..batch_size {
        let mut sum = vec![0.0f32; hidden_dim];
        let mut count = 0.0f32;
        for j in 0..seq_len {
            if attention_mask[[i, j]] == 1 {
                let offset = (i * seq_len + j) * hidden_dim;
                let src = &hidden[offset..offset + hidden_dim];
                for (s, &val) in sum.iter_mut().zip(src.iter()) {
                    *s += val;
                }
                count += 1.0;
            }
        }
        if count > 0.0 {
            for s in sum.iter_mut() {
                *s /= count;
            }
        }
        result.push(sum);
    }

    result
}

fn l2_normalize(embeddings: &[Vec<f32>], batch_size: usize) -> Vec<Vec<f32>> {
    let mut result = Vec::with_capacity(batch_size);

    for embedding in embeddings.iter().take(batch_size) {
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        let normalized: Vec<f32> = if norm > 1e-12 {
            embedding.iter().map(|x| x / norm).collect()
        } else {
            embedding.clone()
        };
        result.push(normalized);
    }

    result
}
