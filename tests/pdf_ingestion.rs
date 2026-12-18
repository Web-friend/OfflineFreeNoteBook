use androidapp::inference::MockInferenceEngine;
use androidapp::ingestion::{
    answer_question, chunk_text, ingest_pdf, Embedder, InMemoryVectorStore, KeywordEmbedder,
    PdfTextExtractor, TextExtractor,
};
use androidapp::store::VectorStore;
use std::path::PathBuf;

fn fixture_bytes() -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sample.pdf");
    assert!(path.exists(), "mock PDF fixture must exist at {path:?}");
    std::fs::read(&path).expect("read mock PDF fixture")
}

#[test]
fn mock_pdf_fixture_extracts_known_text_per_page() {
    let pages = PdfTextExtractor.extract(&fixture_bytes()).expect("extract fixture");
    assert_eq!(pages.len(), 2);
    assert_eq!(pages[0].page_number, 1);
    assert!(
        pages[0].text.contains("Offline RAG on Android"),
        "page 1 text: {}",
        pages[0].text
    );
    assert!(
        pages[0].text.contains("fully offline"),
        "page 1 text: {}",
        pages[0].text
    );
    assert!(
        pages[1].text.contains("Vector search with sqlite"),
        "page 2 text: {}",
        pages[1].text
    );
}

#[test]
fn corrupt_pdf_bytes_are_rejected_cleanly() {
    assert!(PdfTextExtractor.extract(b"").is_err());
    assert!(PdfTextExtractor.extract(b"not a pdf at all").is_err());
    assert!(PdfTextExtractor
        .extract(b"%PDF-1.4 garbage")
        .is_err());
}

#[test]
fn pdf_ingests_into_the_mock_store_and_answers_from_it() {
    let embedder = KeywordEmbedder::new(64);
    let mut store = InMemoryVectorStore::new();

    let report = ingest_pdf(
        &mut store,
        &embedder,
        &PdfTextExtractor,
        "sample",
        &fixture_bytes(),
        120,
    )
    .expect("ingest fixture");
    assert_eq!(report.pages, 2);
    assert!(report.chunks >= 2);
    assert_eq!(store.count().expect("count"), report.chunks);

    let hits = store
        .search(&embedder.embed("How does vector search with sqlite work?"), 1)
        .expect("search");
    assert!(
        hits[0].chunk.text.contains("Vector search"),
        "top hit should be the sqlite page, got: {}",
        hits[0].chunk.text
    );

    let engine = MockInferenceEngine::new("Chunks are ranked by cosine similarity.");
    let answer = answer_question(
        &store,
        &embedder,
        &engine,
        "How does vector search with sqlite work?",
        2,
    )
    .expect("answer from mock engine");
    assert_eq!(answer, "Chunks are ranked by cosine similarity.");
    let prompt = engine
        .calls()[0]
        .last()
        .expect("prompt message")
        .content
        .clone();
    assert!(prompt.contains("Vector search"));
    assert!(prompt.contains("Question: How does vector search"));
}

#[test]
fn reingesting_a_document_replaces_its_chunks() {
    let embedder = KeywordEmbedder::default();
    let mut store = InMemoryVectorStore::new();
    let bytes = fixture_bytes();

    let first = ingest_pdf(&mut store, &embedder, &PdfTextExtractor, "doc", &bytes, 120)
        .expect("first ingest");
    let second = ingest_pdf(&mut store, &embedder, &PdfTextExtractor, "doc", &bytes, 120)
        .expect("second ingest");
    assert_eq!(first.chunks, second.chunks);
    assert_eq!(store.count().expect("count"), first.chunks);
}

#[test]
fn chunking_a_long_page_splits_without_losing_words() {
    let text = (0..60)
        .map(|index| format!("word{index}"))
        .collect::<Vec<_>>()
        .join(" ");
    let chunks = chunk_text(&text, 50, 10);
    assert!(chunks.len() > 3);
    assert!(chunks.iter().all(|chunk| chunk.len() <= 50));
    assert!(chunks.first().expect("first").starts_with("word0"));
    assert!(chunks.last().expect("last").contains("word59"));
}

#[cfg(feature = "sqlite-store")]
#[test]
fn pdf_ingests_into_the_sqlite_store_on_host() {
    use androidapp::store::SqliteVectorStore;

    let embedder = KeywordEmbedder::new(64);
    let mut store = SqliteVectorStore::open_in_memory(embedder.dimension()).expect("open store");
    let report = ingest_pdf(
        &mut store,
        &embedder,
        &PdfTextExtractor,
        "sample",
        &fixture_bytes(),
        120,
    )
    .expect("ingest into sqlite");
    assert!(report.chunks >= 2);
    let hits = store
        .search(&embedder.embed("offline llama model on Android"), 1)
        .expect("search sqlite");
    assert!(hits[0].chunk.text.contains("offline"));
}
