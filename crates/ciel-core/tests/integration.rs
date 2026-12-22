//! Integration tests for the engine.
//!
//! Generation tests need a real GGUF model. Set `CIEL_TEST_MODEL` to a model
//! path to run them; otherwise they are skipped (no failure).
//!
//!   CIEL_TEST_MODEL=models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf cargo test -p ciel-core -- --nocapture

use std::time::Instant;

use ciel_core::engine::{Engine, ModelConfig};
use ciel_core::types::{ChatMessage, FinishReason, GenEvent, GenerationParams, Role};

fn model_path() -> Option<std::path::PathBuf> {
    std::env::var("CIEL_TEST_MODEL")
        .ok()
        .map(std::path::PathBuf::from)
}

/// Spawn an engine with the test model loaded, or None when skipped.
async fn loaded_engine() -> Option<Engine> {
    let path = model_path()?;
    if !path.exists() {
        eprintln!("skip: CIEL_TEST_MODEL={} does not exist", path.display());
        return None;
    }
    let engine = Engine::spawn().ok()?;
    let cfg = ModelConfig {
        path,
        n_ctx: 1024,
        ..Default::default()
    };
    engine.load(cfg).await.ok()?;
    Some(engine)
}

/// Collect all events of a generation into (text, finish, completion_tokens).
async fn generate(
    engine: &Engine,
    prompt: &str,
    params: GenerationParams,
) -> (String, FinishReason, usize) {
    let messages = vec![ChatMessage {
        role: Role::User,
        content: prompt.into(),
    }];
    let mut rx = engine.generate(messages, params).expect("generate");
    let mut text = String::new();
    let mut finish = FinishReason::Length;
    let mut tokens = 0;
    while let Some(ev) = rx.recv().await {
        match ev {
            GenEvent::Token { piece } => text.push_str(&piece),
            GenEvent::Done {
                stats,
                finish_reason,
            } => {
                finish = finish_reason;
                tokens = stats.completion_tokens;
            }
            GenEvent::Error { message } => panic!("generation error: {message}"),
        }
    }
    (text, finish, tokens)
}

fn greedy() -> GenerationParams {
    GenerationParams {
        temperature: 0.0,
        seed: 42,
        max_tokens: 24,
        ..Default::default()
    }
}

#[tokio::test]
async fn generate_produces_text() {
    let Some(mut engine) = loaded_engine().await else {
        eprintln!("SKIPPED (set CIEL_TEST_MODEL)");
        return;
    };
    let start = Instant::now();
    let (text, finish, tokens) =
        generate(&engine, "Reply with exactly one word: apple", greedy()).await;
    assert!(tokens > 0, "expected some completion tokens");
    assert!(
        !text.trim().is_empty(),
        "expected non-empty text, got {text:?}"
    );
    assert!(matches!(finish, FinishReason::Eos | FinishReason::Length));
    println!(
        "generated {tokens} tokens in {:?}: {text:?}",
        start.elapsed()
    );
    engine.shutdown();
}

#[tokio::test]
async fn deterministic_at_temperature_zero() {
    let Some(mut engine) = loaded_engine().await else {
        eprintln!("SKIPPED");
        return;
    };
    let (a, _, _) = generate(&engine, "Say hello in one short sentence.", greedy()).await;
    let (b, _, _) = generate(&engine, "Say hello in one short sentence.", greedy()).await;
    assert_eq!(a, b, "greedy decoding with same seed must be deterministic");
    engine.shutdown();
}

#[tokio::test]
async fn stop_sequence_is_trimmed_from_output() {
    let Some(mut engine) = loaded_engine().await else {
        eprintln!("SKIPPED");
        return;
    };
    let mut params = greedy();
    params.max_tokens = 32;
    params.stop = vec!["2".into()];
    let (text, finish, _) = generate(
        &engine,
        "Count from 1 upward, separated by spaces: 1",
        params,
    )
    .await;
    assert_eq!(
        finish,
        FinishReason::Stop,
        "expected stop reason, got {finish:?}; text: {text:?}"
    );
    assert!(
        !text.contains('2'),
        "stop sequence must not appear in output: {text:?}"
    );
    engine.shutdown();
}

#[tokio::test]
async fn embeddings_returns_vector() {
    let Some(mut engine) = loaded_engine().await else {
        eprintln!("SKIPPED");
        return;
    };
    let results = engine
        .embeddings(vec!["hello world".into(), "second text".into()])
        .await
        .expect("embeddings should work");
    assert_eq!(results.len(), 2);
    for r in &results {
        assert!(!r.embedding.is_empty(), "embedding must not be empty");
        assert!(r.embedding.iter().all(|x| x.is_finite()));
        assert!(r.tokens > 0);
    }
    // different texts -> different vectors (sanity, not a strict requirement)
    assert_ne!(results[0].embedding, results[1].embedding);
    engine.shutdown();
}

#[tokio::test]
async fn embeddings_without_model_errors() {
    let mut engine = Engine::spawn().unwrap();
    let err = engine.embeddings(vec!["hi".into()]).await.unwrap_err();
    assert!(matches!(err, ciel_core::error::CielError::ModelNotLoaded));
    engine.shutdown();
}
