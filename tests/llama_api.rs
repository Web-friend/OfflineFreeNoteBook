//! Real llama.cpp API test. Ignored by default because it needs an actual
//! GGUF model on disk:
//!
//! ```powershell
//! $env:BOOKRAG_TEST_GGUF = "C:\models\qwen2.5-vl-3b-q4_k_m.gguf"
//! cargo test --features llama-inference --test llama_api -- --ignored --nocapture
//! ```
#![cfg(feature = "llama-inference")]

use androidapp::inference::{InferenceEngine, LlamaInferenceEngine};

#[test]
#[ignore = "needs a real GGUF model; set BOOKRAG_TEST_GGUF and run with --ignored"]
fn llama_cpp_loads_a_gguf_and_generates_a_reply() {
    let model_path = std::env::var("BOOKRAG_TEST_GGUF")
        .expect("set BOOKRAG_TEST_GGUF to a GGUF file for this ignored test");
    let engine = LlamaInferenceEngine::new(model_path);

    engine.check_model_loads().expect("backend + model load");

    let reply = engine
        .generate(&[androidapp::inference::ConversationMessage::new(
            "user",
            "Say hello in three words.",
        )])
        .expect("generation should produce a reply");
    assert!(!reply.trim().is_empty(), "reply must not be empty");
}
