use std::{
    fmt::Debug,
    fs,
    path::Path,
    sync::{Arc, Mutex},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConversationMessage {
    pub role: String,
    pub content: String,
}

impl ConversationMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// Synchronous seam between the UI/pipeline and a model backend. The real
/// llama.cpp engine and the test fakes both implement this trait.
pub trait InferenceEngine: Send + Sync {
    fn generate(&self, messages: &[ConversationMessage]) -> Result<String, String>;
}

pub enum InferenceUpdate {
    Token(String),
    Reset,
    /// Number of retrieved passages included in this turn's prompt.
    ContextUsed(usize),
}

pub const GENERATION_STOPPED: &str = "Generation stopped by user.";

/// Cooperative cancellation token: set it to stop generation between
/// tokens. The inference thread itself is never killed.
pub type GenerationCancel = Arc<std::sync::atomic::AtomicBool>;

pub fn new_generation_cancel() -> GenerationCancel {
    Arc::new(std::sync::atomic::AtomicBool::new(false))
}

/// Deterministic fake engine for tests and previews: records every call and
/// always returns the canned reply (or an error if the reply is empty).
#[derive(Clone)]
pub struct MockInferenceEngine {
    reply: String,
    calls: Arc<Mutex<Vec<Vec<ConversationMessage>>>>,
}

impl MockInferenceEngine {
    pub fn new(reply: impl Into<String>) -> Self {
        Self {
            reply: reply.into(),
            calls: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn calls(&self) -> Vec<Vec<ConversationMessage>> {
        self.calls.lock().expect("mock call log poisoned").clone()
    }
}

impl Debug for MockInferenceEngine {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MockInferenceEngine")
            .field("reply", &self.reply)
            .finish_non_exhaustive()
    }
}

impl InferenceEngine for MockInferenceEngine {
    fn generate(&self, messages: &[ConversationMessage]) -> Result<String, String> {
        self.calls
            .lock()
            .expect("mock call log poisoned")
            .push(messages.to_vec());
        if self.reply.trim().is_empty() {
            return Err("MockInferenceEngine was given an empty reply.".to_string());
        }
        Ok(self.reply.clone())
    }
}

/// Engine used when the crate was built without the `llama-inference`
/// feature (host tests, desktop/web previews).
pub struct UnavailableInferenceEngine;

impl InferenceEngine for UnavailableInferenceEngine {
    fn generate(&self, _messages: &[ConversationMessage]) -> Result<String, String> {
        Err("This build has no local model engine. Rebuild with the `llama-inference` feature on Android.".to_string())
    }
}

/// Reads the first four bytes of a file and checks the GGUF magic. This is
/// the cheap preflight the Android bridge also performs before copying a
/// model into private storage.
pub fn validate_gguf_header(model_path: &Path) -> Result<(), String> {
    use std::io::Read;

    let mut file = fs::File::open(model_path)
        .map_err(|error| format!("Could not open the selected GGUF model: {error}"))?;
    let mut magic = [0_u8; 4];
    file.read_exact(&mut magic)
        .map_err(|error| format!("The selected GGUF model is too short or unreadable: {error}"))?;
    if &magic != b"GGUF" {
        return Err("The selected file is not a GGUF model (missing GGUF header).".to_string());
    }
    Ok(())
}

#[cfg(feature = "llama-inference")]
pub use llama_engine::{
    generate_reply, generate_reply_stream, unload_model, LlamaEmbedder, LlamaInferenceEngine,
};

#[cfg(feature = "llama-inference")]
mod llama_engine {
    use super::{
        ConversationMessage, GenerationCancel, InferenceEngine, InferenceUpdate,
        GENERATION_STOPPED,
    };
    use futures_channel::oneshot;
    use llama_cpp_2::{
        context::params::LlamaContextParams,
        llama_backend::LlamaBackend,
        llama_batch::LlamaBatch,
        model::{params::LlamaModelParams, LlamaChatMessage, LlamaModel},
        sampling::LlamaSampler,
        token::LlamaToken,
    };
    use std::{
        fs,
        path::{Path, PathBuf},
        sync::{mpsc, Mutex},
        thread,
        time::SystemTime,
    };

    const CONTEXT_SIZE: u32 = 2048;
    const MAX_GENERATED_TOKENS: usize = 256;
    const BATCH_SIZE: usize = 512;

    /// Real on-device engine backed by llama.cpp.
    #[derive(Clone, Debug)]
    pub struct LlamaInferenceEngine {
        model_path: PathBuf,
    }

    impl LlamaInferenceEngine {
        pub fn new(model_path: impl Into<PathBuf>) -> Self {
            Self {
                model_path: model_path.into(),
            }
        }

        pub fn model_path(&self) -> &Path {
            &self.model_path
        }

        /// Loads the backend and model once and reports both are usable.
        /// Used by the ignored llama.cpp API test (`tests/llama_api.rs`).
        pub fn check_model_loads(&self) -> Result<(), String> {
            super::validate_gguf_header(&self.model_path)?;
            let backend = LlamaBackend::init()
                .map_err(|error| format!("Could not initialize llama.cpp: {error}"))?;
            LlamaModel::load_from_file(
                &backend,
                &self.model_path,
                &LlamaModelParams::default().with_n_gpu_layers(0),
            )
            .map_err(|error| format!("Could not load the GGUF model: {error}"))?;
            Ok(())
        }
    }

    /// Local GGUF embedding model behind the ingestion `Embedder` trait.
    /// The model is loaded once and cached behind a lock; any failure
    /// returns a zero vector of the expected dimension (the chunk is still
    /// stored and remains findable via BM25) instead of aborting ingestion.
    pub struct LlamaEmbedder {
        model_path: PathBuf,
        dimension: usize,
        cached: std::sync::Mutex<Option<(LlamaBackend, LlamaModel)>>,
    }

    impl LlamaEmbedder {
        pub fn new(model_path: impl Into<PathBuf>, dimension: usize) -> Self {
            Self {
                model_path: model_path.into(),
                dimension: dimension.max(1),
                cached: std::sync::Mutex::new(None),
            }
        }
    }

    impl crate::ingestion::Embedder for LlamaEmbedder {
        fn embed(&self, text: &str) -> Vec<f32> {
            let fallback = vec![0.0_f32; self.dimension];
            let mut guard = match self.cached.lock() {
                Ok(guard) => guard,
                Err(_) => return fallback,
            };
            if guard.is_none() {
                return match (|| {
                    super::validate_gguf_header(&self.model_path)?;
                    let backend = LlamaBackend::init()
                        .map_err(|error| format!("Could not initialize llama.cpp: {error}"))?;
                    let model = LlamaModel::load_from_file(
                        &backend,
                        &self.model_path,
                        &LlamaModelParams::default().with_n_gpu_layers(0),
                    )
                    .map_err(|error| format!("Could not load the embedding model: {error}"))?;
                    *guard = Some((backend, model));
                    Ok::<(), String>(())
                })() {
                    Ok(()) => fallback.clone(),
                    Err(error) => {
                        eprintln!("Embedding model unavailable, using zero vectors: {error}");
                        return fallback;
                    }
                };
            }
            let (backend, model) = guard.as_ref().expect("model cached above");
            let tokens = model.vocab().tokenize(text.as_bytes(), true, true);
            let tokens: Vec<LlamaToken> = tokens.into_iter().take(BATCH_SIZE).collect();
            if tokens.is_empty() {
                return fallback;
            }
            let params = LlamaContextParams::default()
                .with_n_ctx(std::num::NonZeroU32::new(1024))
                .with_n_batch(BATCH_SIZE as u32)
                .with_embeddings(true);
            let mut context = match model.new_context(backend, params) {
                Ok(context) => context,
                Err(error) => {
                    eprintln!("Could not create embedding context: {error}");
                    return fallback;
                }
            };
            let mut batch = LlamaBatch::new(BATCH_SIZE, 1);
            for (position, token) in tokens.iter().enumerate() {
                if batch
                    .add(*token, position as i32, &[0], false)
                    .is_err()
                {
                    return fallback;
                }
            }
            if context.decode(&mut batch).is_err() {
                return fallback;
            }
            match context.embeddings_seq_ith(0) {
                Ok(embedding) if !embedding.is_empty() => embedding.to_vec(),
                _ => fallback,
            }
        }
    }

    impl InferenceEngine for LlamaInferenceEngine {
        fn generate(&self, messages: &[ConversationMessage]) -> Result<String, String> {
            // Each call loads a fresh model and drops it (plus its context)
            // on return, so a crashed/failed generation can never poison a
            // cached model. Rust panics from llama.cpp bindings are caught
            // and turned into a plain error the caller can retry from.
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                super::validate_gguf_header(&self.model_path)?;
                let backend = LlamaBackend::init()
                    .map_err(|error| format!("Could not initialize llama.cpp: {error}"))?;
                let model = LlamaModel::load_from_file(
                    &backend,
                    &self.model_path,
                    &LlamaModelParams::default().with_n_gpu_layers(0),
                )
                .map_err(|error| format!("Could not load the GGUF model: {error}"))?;
                generate_with_model(
                &backend,
                &model,
                messages,
                None,
                &std::sync::atomic::AtomicBool::new(false),
            )
            }))
            .unwrap_or_else(|_| {
                Err("The local model crashed during generation; it was unloaded. Try again."
                    .to_string())
            })
        }
    }

    enum WorkerMessage {
        Generate {
            model_path: PathBuf,
            messages: Vec<ConversationMessage>,
            updates: Option<futures_channel::mpsc::UnboundedSender<InferenceUpdate>>,
            cancel: GenerationCancel,
            reply: oneshot::Sender<Result<String, String>>,
        },
        /// Drops the cached model/context so the next request reloads the
        /// GGUF from disk with a clean state.
        Unload {
            reply: oneshot::Sender<()>,
        },
    }

    static WORKER: Mutex<Option<mpsc::Sender<WorkerMessage>>> = Mutex::new(None);

    fn spawn_worker() -> Result<mpsc::Sender<WorkerMessage>, String> {
        let (sender, receiver) = mpsc::channel();
        thread::Builder::new()
            .name("local-llama-inference".to_string())
            .spawn(move || inference_worker(receiver))
            .map_err(|error| format!("Could not start the local inference worker: {error}"))?;
        Ok(sender)
    }

    fn worker_sender() -> Result<mpsc::Sender<WorkerMessage>, String> {
        let mut slot = WORKER.lock().map_err(|_| "Inference worker lock poisoned.".to_string())?;
        match slot.as_ref() {
            Some(sender) => Ok(sender.clone()),
            None => {
                let sender = spawn_worker()?;
                *slot = Some(sender.clone());
                Ok(sender)
            }
        }
    }

    fn forget_worker() {
        if let Ok(mut slot) = WORKER.lock() {
            *slot = None;
        }
    }

    /// Frees the cached model. The next question reloads it from disk.
    pub async fn unload_model() {
        if let Ok(sender) = worker_sender() {
            let (reply, done) = oneshot::channel();
            if sender.send(WorkerMessage::Unload { reply }).is_ok() {
                let _ = done.await;
            }
        }
    }

    pub async fn generate_reply(
        model_path: String,
        messages: Vec<ConversationMessage>,
    ) -> Result<String, String> {
        generate_reply_inner(model_path, messages, None, None).await
    }

    pub async fn generate_reply_stream(
        model_path: String,
        messages: Vec<ConversationMessage>,
        updates: futures_channel::mpsc::UnboundedSender<InferenceUpdate>,
        cancel: GenerationCancel,
    ) -> Result<String, String> {
        generate_reply_inner(model_path, messages, Some(updates), Some(cancel)).await
    }

    async fn generate_reply_inner(
        model_path: String,
        messages: Vec<ConversationMessage>,
        updates: Option<futures_channel::mpsc::UnboundedSender<InferenceUpdate>>,
        cancel: Option<GenerationCancel>,
    ) -> Result<String, String> {
        let cancel = cancel.unwrap_or_else(super::new_generation_cancel);
        // Fail-safe: if the worker thread died mid-request (panic/OOM in
        // llama.cpp), forget it, respawn a fresh one, and retry once. The
        // fresh worker has no cached model, so the retry reloads the GGUF.
        let mut last_error = String::new();
        for _attempt in 0..2 {
            let sender = worker_sender()?;
            let (reply, response) = oneshot::channel();
            if sender
                .send(WorkerMessage::Generate {
                    model_path: PathBuf::from(model_path.clone()),
                    messages: messages.clone(),
                    updates: updates.clone(),
                    cancel: cancel.clone(),
                    reply,
                })
                .is_err()
            {
                forget_worker();
                last_error = "The local inference worker stopped.".to_string();
                if let Some(updates) = &updates {
                    let _ = updates.unbounded_send(InferenceUpdate::Reset);
                }
                continue;
            }
            match response.await {
                Ok(result) => return result,
                Err(_) => {
                    forget_worker();
                    last_error =
                        "The local inference worker stopped before replying.".to_string();
                    if let Some(updates) = &updates {
                        let _ = updates.unbounded_send(InferenceUpdate::Reset);
                    }
                }
            }
        }
        Err(format!(
            "{last_error} The model was unloaded; try asking again."
        ))
    }

    fn inference_worker(receiver: mpsc::Receiver<WorkerMessage>) {
        // A panic during backend init kills this thread; the caller's
        // respawn-and-retry logic in `generate_reply` recovers.
        let backend = LlamaBackend::init();
        let mut loaded_model: Option<(PathBuf, u64, Option<SystemTime>, LlamaModel)> = None;

        while let Ok(message) = receiver.recv() {
            match message {
                WorkerMessage::Unload { reply } => {
                    // Dropping the model frees its tensors; context/batch
                    // are per-request and already dropped at this point.
                    loaded_model = None;
                    let _ = reply.send(());
                }
                WorkerMessage::Generate {
                    model_path,
                    messages,
                    updates,
                    cancel,
                    reply,
                } => {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        backend
                            .as_ref()
                            .map_err(|error| format!("Could not initialize llama.cpp: {error}"))
                            .and_then(|backend| {
                                load_model_if_needed(backend, &model_path, &mut loaded_model)?;
                                let model = &loaded_model
                                    .as_ref()
                                    .expect("model is loaded after load_model_if_needed")
                                    .3;
                                generate_with_model(
                                    backend,
                                    model,
                                    &messages,
                                    updates.as_ref(),
                                    &cancel,
                                )
                            })
                    }));
                    let result = match result {
                        Ok(result) => result,
                        Err(_) => Err(
                            "The local model crashed during generation.".to_string()
                        ),
                    };
                    let user_stopped = matches!(&result, Err(error) if error == GENERATION_STOPPED);
                    if result.is_err() && !user_stopped {
                        // Fail-safe: never keep a model that just errored or
                        // crashed mid-query in memory. Unload it so the next
                        // question reloads a clean copy from disk. A user
                        // stop is a clean cooperative cancel: the model and
                        // worker stay alive and reusable.
                        loaded_model = None;
                    }
                    let _ = reply.send(result);
                }
            }
        }
    }

    fn load_model_if_needed(
        backend: &LlamaBackend,
        model_path: &Path,
        loaded_model: &mut Option<(PathBuf, u64, Option<SystemTime>, LlamaModel)>,
    ) -> Result<(), String> {
        let metadata = fs::metadata(model_path)
            .map_err(|error| format!("Could not access the selected GGUF model: {error}"))?;
        if !metadata.is_file() || metadata.len() < 4 {
            return Err("The selected GGUF model is missing or empty.".to_string());
        }

        let modified = metadata.modified().ok();
        let already_loaded = loaded_model
            .as_ref()
            .map(|(path, length, last_modified, _)| {
                path == model_path && *length == metadata.len() && *last_modified == modified
            })
            .unwrap_or(false);

        if !already_loaded {
            let model = LlamaModel::load_from_file(
                backend,
                model_path,
                &LlamaModelParams::default().with_n_gpu_layers(0),
            )
            .map_err(|error| format!("Could not load the GGUF model: {error}"))?;
            *loaded_model = Some((model_path.to_path_buf(), metadata.len(), modified, model));
        }

        Ok(())
    }

    fn generate_with_model(
        backend: &LlamaBackend,
        model: &LlamaModel,
        messages: &[ConversationMessage],
        updates: Option<&futures_channel::mpsc::UnboundedSender<InferenceUpdate>>,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<String, String> {
        if messages.is_empty() {
            return Err("Enter a question before generating a response.".to_string());
        }

        let prompt_tokens = build_prompt(model, messages)?;
        if prompt_tokens.is_empty() {
            return Err("The conversation produced an empty model prompt.".to_string());
        }

        let context_params = LlamaContextParams::default()
            .with_n_ctx(std::num::NonZeroU32::new(CONTEXT_SIZE))
            .with_n_batch(BATCH_SIZE as u32)
            .with_n_threads(
                thread::available_parallelism()
                    .map_or(2, |count| count.get().min(4))
                    .try_into()
                    .unwrap_or(4),
            );
        let mut context = model
            .new_context(backend, context_params)
            .map_err(|error| format!("Could not create a model context: {error}"))?;
        let mut batch = LlamaBatch::new(BATCH_SIZE, 1);

        for (index, token) in prompt_tokens.iter().enumerate() {
            let position = i32::try_from(index)
                .map_err(|error| format!("The prompt is too long to process: {error}"))?;
            batch
                .add(*token, position, &[0], index + 1 == prompt_tokens.len())
                .map_err(|error| format!("Could not queue prompt tokens: {error}"))?;

            if batch.n_tokens() as usize == BATCH_SIZE || index + 1 == prompt_tokens.len() {
                context
                    .decode(&mut batch)
                    .map_err(|error| format!("Could not evaluate the prompt: {error}"))?;
                batch.clear();
            }
        }

        let vocab = model.vocab();
        let mut sampler = LlamaSampler::chain_simple([
            LlamaSampler::top_k(40),
            LlamaSampler::top_p(0.9, 1),
            LlamaSampler::temp(0.7),
            LlamaSampler::dist(42),
        ]);
        let mut output = Vec::new();
        let mut streamed_bytes = 0;
        let mut token = sampler.sample(&context, -1);

        for generated in 0..MAX_GENERATED_TOKENS {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(GENERATION_STOPPED.to_string());
            }
            if vocab.is_eog(token) {
                break;
            }

            output.extend(vocab.token_to_piece(token, false, None));
            if let Some(updates) = updates {
                let valid_bytes = match std::str::from_utf8(&output) {
                    Ok(text) => text.len(),
                    Err(error) => error.valid_up_to(),
                };
                if valid_bytes > streamed_bytes {
                    let chunk = std::str::from_utf8(&output[streamed_bytes..valid_bytes])
                        .expect("the generated text prefix is valid UTF-8")
                        .to_string();
                    let _ = updates.unbounded_send(InferenceUpdate::Token(chunk));
                    streamed_bytes = valid_bytes;
                }
            }
            let position = prompt_tokens
                .len()
                .checked_add(generated)
                .and_then(|position| i32::try_from(position).ok())
                .ok_or_else(|| "The conversation exceeded the model context.".to_string())?;
            batch
                .add(token, position, &[0], true)
                .map_err(|error| format!("Could not queue generated token: {error}"))?;
            context
                .decode(&mut batch)
                .map_err(|error| format!("Could not generate the next token: {error}"))?;
            batch.clear();
            token = sampler.sample(&context, -1);
        }

        let response = String::from_utf8_lossy(&output).trim().to_string();
        if let Some(updates) = updates {
            if streamed_bytes < output.len() {
                let tail = String::from_utf8_lossy(&output[streamed_bytes..]).into_owned();
                let _ = updates.unbounded_send(InferenceUpdate::Token(tail));
            }
        }
        if response.is_empty() {
            return Err("The model returned an empty response.".to_string());
        }
        Ok(response)
    }

    fn build_prompt(
        model: &LlamaModel,
        messages: &[ConversationMessage],
    ) -> Result<Vec<LlamaToken>, String> {
        let template = model
            .chat_template(None)
            .map_err(|error| format!("Could not read the GGUF chat template: {error}"))?;
        let mut retained = messages.to_vec();

        loop {
            let chat = retained
                .iter()
                .map(|message| {
                    LlamaChatMessage::new(message.role.clone(), message.content.clone())
                        .map_err(|error| format!("Could not format the conversation: {error}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let prompt = model
                .apply_chat_template(&template, &chat, true)
                .map_err(|error| format!("Could not apply the model chat template: {error}"))?;
            let tokens = model.vocab().tokenize(prompt.as_bytes(), true, true);
            let max_prompt_tokens = CONTEXT_SIZE as usize - MAX_GENERATED_TOKENS;
            if tokens.len() <= max_prompt_tokens {
                return Ok(tokens);
            }

            if !trim_oldest_turn(&mut retained) {
                return Err("The question is too long for the model context.".to_string());
            }
        }
    }

    fn trim_oldest_turn(messages: &mut Vec<ConversationMessage>) -> bool {
        super::trim_oldest_turn(messages)
    }
}

#[cfg(not(feature = "llama-inference"))]
pub async fn unload_model() {}

#[cfg(not(feature = "llama-inference"))]
pub async fn generate_reply(
    _model_path: String,
    _messages: Vec<ConversationMessage>,
) -> Result<String, String> {
    Err("This build has no local model engine. Rebuild with the `llama-inference` feature on Android.".to_string())
}

#[cfg(not(feature = "llama-inference"))]
pub async fn generate_reply_stream(
    _model_path: String,
    _messages: Vec<ConversationMessage>,
    _updates: futures_channel::mpsc::UnboundedSender<InferenceUpdate>,
    _cancel: GenerationCancel,
) -> Result<String, String> {
    Err("This build has no local model engine. Rebuild with the `llama-inference` feature on Android.".to_string())
}

/// Drops the oldest user+assistant pair so a long conversation fits the
/// model context. Returns `false` when only the current question remains.
pub fn trim_oldest_turn(messages: &mut Vec<ConversationMessage>) -> bool {
    let oldest_user = messages.iter().position(|message| message.role == "user");
    let last_user = messages.iter().rposition(|message| message.role == "user");
    match (oldest_user, last_user) {
        (Some(oldest), Some(last)) if oldest < last => {
            messages.remove(oldest);
            if messages
                .get(oldest)
                .map(|message| message.role == "assistant")
                .unwrap_or(false)
            {
                messages.remove(oldest);
            }
            true
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn trimming_context_preserves_system_prompt_and_current_question() {
        let mut messages = vec![
            ConversationMessage::new("system", "system"),
            ConversationMessage::new("user", "old question"),
            ConversationMessage::new("assistant", "old answer"),
            ConversationMessage::new("user", "current question"),
        ];

        assert!(trim_oldest_turn(&mut messages));
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[1].content, "current question");
        assert!(!trim_oldest_turn(&mut messages));
    }

    #[test]
    fn gguf_header_validation_accepts_magic_and_rejects_other_files() {
        let directory = std::env::temp_dir().join(format!("bookrag-gguf-test-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("create temp dir");
        let valid_path = directory.join("valid.gguf");
        let invalid_path = directory.join("invalid.bin");
        std::fs::write(&valid_path, b"GGUF\x03\x00\x00\x00").expect("write valid gguf");
        let mut invalid = std::fs::File::create(&invalid_path).expect("create invalid file");
        invalid.write_all(b"NOPE").expect("write invalid magic");

        assert!(validate_gguf_header(&valid_path).is_ok());
        assert!(validate_gguf_header(&invalid_path).is_err());
        assert!(validate_gguf_header(&directory.join("missing.gguf")).is_err());

        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn mock_engine_records_calls_and_returns_canned_reply() {
        let engine = MockInferenceEngine::new("canned answer");
        let messages = vec![ConversationMessage::new("user", "hello?")];

        assert_eq!(engine.generate(&messages).expect("mock reply"), "canned answer");
        assert_eq!(engine.calls(), vec![messages]);
        assert!(MockInferenceEngine::new("").generate(&[]).is_err());
        assert!(UnavailableInferenceEngine.generate(&[]).is_err());
    }
}
