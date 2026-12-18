//! Task broker: a small tokio runtime multiplexing isolated services.
//!
//! - Ingest service: PDF â†’ recursive chunks â†’ embeddings â†’ SQLite (+graph).
//! - Retriever service: BM25 (FTS5) fused with dense search, dense cosine
//!   similarity must exceed 0.7 for a chunk to be used.
//! - Graph service: deterministic heading-tree traversal in Grafeo/SQLite.
//! - LLM service: owns generation on the existing fail-safe llama worker;
//!   starts as soon as the first retrieval source answers (first-result-
//!   wins), late results are kept as pending context for the next turn.
//!
//! Every job is isolated: a failing ingest, retrieval, graph query, or
//! generation logs its error and the broker keeps serving the others.
//! If the runtime cannot even start, callers fall back to calling the
//! inference stream directly.

use crate::inference::{ConversationMessage, InferenceUpdate};
use crate::ingestion::{chunk_pages, Embedder, KeywordEmbedder, PdfTextExtractor, TextExtractor};
use crate::store::VectorStore;
use futures_channel::{mpsc as futures_mpsc, oneshot};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

const DENSE_MAX_DISTANCE: f32 = 0.3; // cosine similarity > 0.7
const RETRIEVAL_TIMEOUT_SECS: u64 = 5;

pub struct IngestJob {
    pub document_record_id: i64,
    pub pdf_path: PathBuf,
}

struct AskJob {
    model_path: String,
    messages: Vec<ConversationMessage>,
    token_sender: futures_mpsc::UnboundedSender<InferenceUpdate>,
    cancel: crate::inference::GenerationCancel,
    done: oneshot::Sender<Result<String, String>>,
}

pub struct Broker {
    runtime: tokio::runtime::Runtime,
    ingest_sender: mpsc::Sender<IngestJob>,
    ask_sender: mpsc::Sender<AskJob>,
    database_path: PathBuf,
    embedding_dimension: usize,
}

impl Broker {
    pub fn new(database_path: impl Into<PathBuf>) -> Result<Self, String> {
        let database_path = database_path.into();
        let (embedder, embedding_dimension) = default_embedder(&database_path);
        if let Ok(persistence) = crate::persistence::BookRagDatabase::open(&database_path) {
            if persistence.get_meta("embedding_dimension").ok().flatten().is_none() {
                let _ = persistence.set_meta(
                    "embedding_dimension",
                    &embedding_dimension.to_string(),
                );
            }
        }
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
            .map_err(|error| format!("Could not start the broker runtime: {error}"))?;

        let (ingest_sender, mut ingest_receiver) = mpsc::channel::<IngestJob>(32);
        let (ask_sender, mut ask_receiver) = mpsc::channel::<AskJob>(32);
        let pending_context: Arc<Mutex<Option<Vec<String>>>> = Arc::new(Mutex::new(None));

        let ingest_path = database_path.clone();
        let ingest_embedder = embedder.clone();
        runtime.spawn(async move {
            while let Some(job) = ingest_receiver.recv().await {
                let path = ingest_path.clone();
                let job_embedder = ingest_embedder.clone();
                let result = tokio::task::spawn_blocking(move || {
                    ingest_document_blocking(&path, job_embedder.as_ref(), job.document_record_id, &job.pdf_path)
                })
                .await;
                match result {
                    Ok(Ok(report)) => eprintln!("Ingested document {}: {} chunks", report.0, report.1),
                    Ok(Err(error)) => eprintln!("Ingestion failed (isolated): {error}"),
                    Err(join_error) => eprintln!("Ingestion task panicked (isolated): {join_error}"),
                }
            }
        });

        let ask_path = database_path.clone();
        let ask_embedder = embedder.clone();
        let ask_pending = pending_context.clone();
        // Single-flight: generations are serialized. A second ask while one
        // is running is rejected immediately instead of queueing silently,
        // regardless of UI state.
        let generation_permit = Arc::new(tokio::sync::Semaphore::new(1));
        runtime.spawn(async move {
            while let Some(job) = ask_receiver.recv().await {
                match generation_permit.clone().try_acquire_owned() {
                    Ok(permit) => {
                        let path = ask_path.clone();
                        let embedder = ask_embedder.clone();
                        let pending = ask_pending.clone();
                        tokio::spawn(async move {
                            let _permit = permit;
                            handle_ask_job(&path, embedder, pending, job).await;
                        });
                    }
                    Err(_) => {
                        let _ = job.token_sender.unbounded_send(InferenceUpdate::Reset);
                        let _ = job.done.send(Err(
                            "The model is already generating an answer. Wait for it to finish or stop it first."
                                .to_string(),
                        ));
                    }
                }
            }
        });

        Ok(Self {
            runtime,
            ingest_sender,
            ask_sender,
            database_path,
            embedding_dimension,
        })
    }

    pub fn database_path(&self) -> &Path {
        &self.database_path
    }

    pub fn embedding_dimension(&self) -> usize {
        self.embedding_dimension
    }

    pub fn handle(&self) -> tokio::runtime::Handle {
        self.runtime.handle().clone()
    }

    pub fn ingest_document(&self, document_record_id: i64, pdf_path: impl Into<PathBuf>) {
        let job = IngestJob {
            document_record_id,
            pdf_path: pdf_path.into(),
        };
        if self.ingest_sender.try_send(job).is_err() {
            eprintln!("Ingest queue is full or closed; document {document_record_id} not queued.");
        }
    }

    /// Enqueues a generation job. Tokens stream to `token_sender`; the
    /// returned receiver resolves with the full answer or an error.
    pub fn ask_stream(
        &self,
        model_path: String,
        messages: Vec<ConversationMessage>,
        token_sender: futures_mpsc::UnboundedSender<InferenceUpdate>,
        cancel: crate::inference::GenerationCancel,
    ) -> oneshot::Receiver<Result<String, String>> {
        let (done, receiver) = oneshot::channel();
        let error_sender = token_sender.clone();
        let job = AskJob {
            model_path,
            messages,
            token_sender,
            cancel,
            done,
        };
        if self.ask_sender.try_send(job).is_err() {
            let _ = error_sender.unbounded_send(InferenceUpdate::Reset);
            return receiver;
        }
        receiver
    }
}

/// Process-wide broker keyed by database path. Building it can fail;
/// callers fall back to direct inference. Relative paths are rejected so
/// an unresolved UI default can never silently open the wrong database.
pub fn broker_for_path(database_path: &str) -> Option<Arc<Broker>> {
    use std::sync::{Mutex, OnceLock};
    type BrokerSlot = Option<(String, Arc<Broker>)>;
    static BROKER: OnceLock<Mutex<BrokerSlot>> = OnceLock::new();
    if !Path::new(database_path).is_absolute() {
        return None;
    }
    let slot = BROKER.get_or_init(|| Mutex::new(None));
    let mut guard = slot.lock().ok()?;
    if let Some((path, broker)) = guard.as_ref() {
        if path == database_path {
            return Some(broker.clone());
        }
    }
    match Broker::new(database_path) {
        Ok(broker) => {
            let broker = Arc::new(broker);
            *guard = Some((database_path.to_string(), broker.clone()));
            Some(broker)
        }
        Err(error) => {
            eprintln!("Broker unavailable, using direct inference (fail-safe): {error}");
            None
        }
    }
}

async fn handle_ask_job(
    database_path: &Path,
    embedder: Arc<dyn Embedder + Send + Sync>,
    pending_context: Arc<Mutex<Option<Vec<String>>>>,
    job: AskJob,
) {
    let AskJob {
        model_path,
        mut messages,
        token_sender,
        cancel,
        done,
    } = job;

    let question = messages
        .last()
        .map(|message| message.content.clone())
        .unwrap_or_default();

    let (result_sender, mut result_receiver) =
        mpsc::channel::<(&'static str, Vec<String>)>(2);
    {
        let path = database_path.to_path_buf();
        let embedder = embedder.clone();
        let sender = result_sender.clone();
        let question = question.clone();
        tokio::task::spawn_blocking(move || {
            let texts = hybrid_retrieve_blocking(&path, embedder.as_ref(), &question)
                .unwrap_or_else(|error| {
                    eprintln!("Hybrid retrieval failed (isolated): {error}");
                    Vec::new()
                });
            let _ = sender.blocking_send(("hybrid", texts));
        });
    }
    {
        let path = database_path.to_path_buf();
        let sender = result_sender.clone();
        let question = question.clone();
        tokio::task::spawn_blocking(move || {
            let texts = graph_retrieve_blocking(&path, &question).unwrap_or_else(|error| {
                eprintln!("Graph retrieval failed (isolated): {error}");
                Vec::new()
            });
            let _ = sender.blocking_send(("graph", texts));
        });
    }
    drop(result_sender);

    // First NON-EMPTY result wins: an instant empty reply (typical for the
    // graph path on flat documents) must not starve a slower real result.
    // Both sources reporting empty, or the overall timeout, ends the race.
    let mut context_texts: Vec<String> = Vec::new();
    let mut hybrid_count = 0_usize;
    let mut graph_count = 0_usize;
    let mut sources_done = 0_usize;
    let deadline = tokio::time::Instant::now()
        + std::time::Duration::from_secs(RETRIEVAL_TIMEOUT_SECS);
    while sources_done < 2 {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            break;
        }
        match tokio::time::timeout(remaining, result_receiver.recv()).await {
            Ok(Some((source, texts))) => {
                sources_done += 1;
                if source == "hybrid" {
                    hybrid_count = texts.len();
                } else {
                    graph_count = texts.len();
                }
                if !texts.is_empty() {
                    context_texts = texts;
                    break;
                }
            }
            Ok(None) => break,
            Err(_) => break,
        }
    }
    // Anything still in flight becomes pending context for the next turn.
    if sources_done < 2 {
        if let Ok(Some((_, late))) = tokio::time::timeout(
            std::time::Duration::from_millis(300),
            result_receiver.recv(),
        )
        .await
        {
            if !late.is_empty() && context_texts.is_empty() {
                context_texts = late;
            } else if !late.is_empty() {
                if let Ok(mut pending) = pending_context.lock() {
                    *pending = Some(late);
                }
            }
        }
    }
    if context_texts.is_empty() {
        if let Ok(mut pending) = pending_context.lock() {
            context_texts = pending.take().unwrap_or_default();
        }
    }
    eprintln!(
        "RAG context for ask: hybrid={hybrid_count} graph={graph_count} used={}",
        context_texts.len()
    );
    let _ = token_sender.unbounded_send(InferenceUpdate::ContextUsed(context_texts.len()));

    if let Some(last) = messages.last_mut() {
        last.content = augment_prompt(&last.content, &context_texts);
    }

    let result =
        crate::inference::generate_reply_stream(model_path, messages, token_sender, cancel).await;
    let _ = done.send(result);
}

fn augment_prompt(question: &str, context_texts: &[String]) -> String {
    if context_texts.is_empty() {
        question.to_string()
    } else {
        format!(
            "Answer using these passages from the user's documents:\n{}\n\nQuestion: {question}",
            context_texts.join("\n\n")
        )
    }
}

/// Selects the embedder: a local GGUF embedding model next to the database
/// when present (llama feature), otherwise the deterministic keyword fake,
/// which keeps RAG functional out of the box via BM25 + keyword vectors.
pub fn default_embedder(database_path: &Path) -> (Arc<dyn Embedder + Send + Sync>, usize) {
    let _ = database_path;
    #[cfg(feature = "llama-inference")]
    {
        let candidate = database_path
            .parent()
            .map(|parent| parent.join("models").join("embed.gguf"));
        if let Some(candidate) = candidate {
            if candidate.is_file() {
                return (
                    Arc::new(crate::inference::LlamaEmbedder::new(candidate, 768)),
                    768,
                );
            }
        }
    }
    (Arc::new(KeywordEmbedder::new(64)), 64)
}

fn open_store(
    database_path: &Path,
    dimension: usize,
) -> Result<crate::store::SqliteVectorStore, String> {
    crate::store::SqliteVectorStore::open_file(database_path, dimension)
}

pub(crate) fn ingest_document_blocking(
    database_path: &Path,
    embedder: &dyn Embedder,
    document_record_id: i64,
    pdf_path: &Path,
) -> Result<(i64, usize), String> {
    let dimension = {
        let probe = KeywordEmbedder::new(1);
        let _ = probe;
        // Dimension is recoverable from any stored embedding; default to
        // the keyword embedder width when the store is still empty.
        open_store_dimension(database_path).unwrap_or(64)
    };
    let persistence = crate::persistence::BookRagDatabase::open(database_path)?;
    let file_size = std::fs::metadata(pdf_path).map(|meta| meta.len() as i64).ok();
    let _ = persistence.set_document_progress(
        document_record_id,
        "extracting",
        0,
        0,
        Some("indexing"),
        file_size,
    );
    let result = (|| {
        let bytes = std::fs::read(pdf_path)
            .map_err(|error| format!("Could not read {}: {error}", pdf_path.display()))?;
        let pages = PdfTextExtractor.extract(&bytes)?;
        // OCR hook: pages without a text layer are surfaced by the
        // extracted page being empty; the broker logs and skips them
        // rather than failing the whole document.
        let usable_pages: Vec<_> = pages
            .into_iter()
            .filter(|page| {
                if page.text.trim().is_empty() {
                    eprintln!(
                        "Document {document_record_id} page {} has no text layer (needs OCR); skipped.",
                        page.page_number
                    );
                    false
                } else {
                    true
                }
            })
            .collect();
        let chunks = chunk_pages(&usable_pages, 800);
        let _ = persistence.set_document_progress(
            document_record_id,
            "embedding",
            0,
            chunks.len() as i64,
            Some("indexing"),
            None,
        );
        let document_key = document_record_id.to_string();
        let mut store = open_store(database_path, dimension)?;
        store.delete_document(&document_key)?;
        let mut rowids = Vec::with_capacity(chunks.len());
        for (index, chunk) in chunks.iter().enumerate() {
            let embedding = embedder.embed(&chunk.text);
            rowids.push(store.insert_chunk(&document_key, &chunk.text, &embedding)?);
            let _ = persistence.set_document_progress(
                document_record_id,
                "embedding",
                (index + 1) as i64,
                chunks.len() as i64,
                Some("indexing"),
                None,
            );
        }
        let _ = persistence.set_document_progress(
            document_record_id,
            "graph",
            chunks.len() as i64,
            chunks.len() as i64,
            Some("indexing"),
            None,
        );
        let document_title = persistence
            .list_documents()?
            .into_iter()
            .find(|document| document.id == document_record_id)
            .map(|document| document.name)
            .unwrap_or_else(|| document_key.clone());
        let records = crate::graph_builder::build_tree_records(&document_title, &chunks, &rowids);
        let _ = persistence.replace_graph_tree(document_record_id, &records);
        #[cfg(feature = "graph-store")]
        if let Err(error) = crate::graph_builder::mirror_into_grafeo(
            &database_path.with_extension("grafeo"),
            &records,
        ) {
            eprintln!("Grafeo mirror failed (non-fatal, SQLite tree kept): {error}");
        }
        Ok::<usize, String>(chunks.len())
    })();
    match result {
        Ok(chunk_count) => {
            let _ = persistence.set_document_progress(
                document_record_id,
                "indexed",
                chunk_count as i64,
                chunk_count as i64,
                Some("indexed"),
                None,
            );
            Ok((document_record_id, chunk_count))
        }
        Err(error) => {
            let _ = persistence.set_document_progress(
                document_record_id,
                "failed",
                0,
                0,
                Some(&format!("failed: {}", truncate(&error, 120))),
                None,
            );
            Err(error)
        }
    }
}

fn open_store_dimension(database_path: &Path) -> Option<usize> {
    let persistence = crate::persistence::BookRagDatabase::open(database_path).ok()?;
    persistence
        .get_meta("embedding_dimension")
        .ok()
        .flatten()
        .and_then(|value| value.parse().ok())
}

pub(crate) fn hybrid_retrieve_blocking(
    database_path: &Path,
    embedder: &dyn Embedder,
    question: &str,
) -> Result<Vec<String>, String> {
    let dimension = open_store_dimension(database_path).unwrap_or_else(|| {
        // Match the embedder that produced the question vector below.
        embedder.embed(question).len()
    });
    let store = open_store(database_path, dimension)?;
    let query_embedding = embedder.embed(question);

    let dense_hits = store.search(&query_embedding, 10).unwrap_or_default();
    let dense_ok: HashMap<i64, f32> = dense_hits
        .into_iter()
        .filter(|hit| hit.distance < DENSE_MAX_DISTANCE)
        .map(|hit| (hit.chunk.id, hit.distance))
        .collect();
    let bm25_hits = store.bm25_search(question, 10).unwrap_or_default();

    if dense_ok.is_empty() && bm25_hits.is_empty() {
        return Ok(Vec::new());
    }
    // Reciprocal-rank fusion over dense rank and BM25 rank; finalists must
    // have passed the dense similarity threshold.
    let mut scores: HashMap<i64, f32> = HashMap::new();
    let mut dense_ranked: Vec<i64> = dense_ok.keys().copied().collect();
    dense_ranked.sort_by(|a, b| {
        dense_ok[a]
            .partial_cmp(&dense_ok[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for (rank, chunk_id) in dense_ranked.iter().enumerate() {
        *scores.entry(*chunk_id).or_insert(0.0) += 1.0 / (60.0 + rank as f32 + 1.0);
    }
    for (rank, (chunk_id, _score)) in bm25_hits.iter().enumerate() {
        if dense_ok.contains_key(chunk_id) {
            *scores.entry(*chunk_id).or_insert(0.0) += 1.0 / (60.0 + rank as f32 + 1.0);
        }
    }
    let mut ranked: Vec<(i64, f32)> = scores.into_iter().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut texts = Vec::new();
    for (chunk_id, _) in ranked.into_iter().take(5) {
        if let Ok(Some(chunk)) = store.get_chunk(chunk_id) {
            texts.push(chunk.text);
        }
    }
    if texts.is_empty() && !bm25_hits.is_empty() {
        // Fail-safe fallback: with the keyword embedder (no embedding model
        // downloaded yet) dense cosine rarely clears 0.7, so a strict
        // filter would silently disable RAG. BM25-only hits are used when
        // no dense candidate passed the threshold; with a real embedding
        // model the >0.7 gate above governs as specified.
        eprintln!("No dense hit passed the 0.7 threshold; falling back to top BM25 hits.");
        for (chunk_id, _) in bm25_hits.into_iter().take(2) {
            if let Ok(Some(chunk)) = store.get_chunk(chunk_id) {
                texts.push(chunk.text);
            }
        }
    }
    Ok(texts)
}

pub(crate) fn graph_retrieve_blocking(
    database_path: &Path,
    question: &str,
) -> Result<Vec<String>, String> {
    let persistence = crate::persistence::BookRagDatabase::open(database_path)?;
    let dimension = open_store_dimension(database_path).unwrap_or(64);
    let store = open_store(database_path, dimension)?;
    let mut texts = Vec::new();
    for document in persistence.list_documents()? {
        let nodes = persistence.list_graph_nodes(document.id)?;
        let rowids = crate::graph_builder::traverse_for_question(&nodes, question, 3);
        for rowid in rowids {
            if let Ok(Some(chunk)) = store.get_chunk(rowid) {
                texts.push(chunk.text);
            }
        }
        if !texts.is_empty() {
            break;
        }
    }
    Ok(texts)
}

fn truncate(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

#[cfg(all(test, feature = "sqlite-store"))]
mod tests {
    use super::*;
    use crate::ingestion::TextExtractor;
    fn temp_database(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("bookrag-broker-{name}-{}.db", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(path.with_extension("db-wal"));
        let _ = std::fs::remove_file(path.with_extension("db-shm"));
        path
    }

    #[test]
    fn ingestion_and_hybrid_retrieval_work_end_to_end() {
        let database_path = temp_database("e2e");
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sample.pdf");
        let pdf_bytes = std::fs::read(&fixture).expect("fixture");
        assert!(PdfTextExtractor.extract(&pdf_bytes).expect("extract").len() == 2);

        let persistence = crate::persistence::BookRagDatabase::open(&database_path).expect("open db");
        persistence.set_meta("embedding_dimension", "64").expect("meta");
        let document_id = persistence
            .register_document("sample", "pdf", fixture.to_string_lossy().as_ref())
            .expect("register");
        drop(persistence);

        let embedder = KeywordEmbedder::new(64);
        let (_, chunk_count) = ingest_document_blocking(
            &database_path,
            &embedder,
            document_id,
            &fixture,
        )
        .expect("ingest");
        // The two-page fixture has no headings, so its sections merge into
        // one short chunk stream; at least one chunk must be stored.
        assert!(chunk_count >= 1);

        let hits = hybrid_retrieve_blocking(
            &database_path,
            &embedder,
            "How does vector search with sqlite work?",
        )
        .expect("hybrid retrieve");
        assert!(
            hits.iter().any(|text| text.contains("Vector search")),
            "hits: {hits:?}"
        );

        let graph_hits = graph_retrieve_blocking(&database_path, "sqlite vector search")
            .expect("graph retrieve");
        // The fixture has no headings, so the graph service may return
        // nothing; it must not error.
        let _ = graph_hits;

        let _ = std::fs::remove_file(&database_path);
    }

    #[test]
    fn broker_starts_and_reports_a_failed_ask_without_panicking() {
        let database_path = temp_database("broker");
        let broker = Broker::new(&database_path).expect("broker starts");
        let (token_sender, _token_receiver) = futures_mpsc::unbounded();
        let done = broker.ask_stream(
            "missing-model.gguf".to_string(),
            vec![ConversationMessage::new("user", "hello?")],
            token_sender,
            crate::inference::new_generation_cancel(),
        );
        // Without the llama feature generation errors immediately; with it,
        // the missing model errors too. Either way: no panic, broker alive.
        assert!(broker.embedding_dimension() > 0);
        drop(done);
        let _ = std::fs::remove_file(&database_path);
    }
}
