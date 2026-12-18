use crate::inference::{ConversationMessage, InferenceEngine};
use crate::store::{cosine_distance, DocumentChunk, SearchHit, VectorStore};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractedPage {
    pub page_number: usize,
    pub text: String,
}

/// Turns raw file bytes into per-page text.
pub trait TextExtractor {
    fn extract(&self, bytes: &[u8]) -> Result<Vec<ExtractedPage>, String>;
}

/// PDF extraction backed by the pure-Rust `lopdf` crate (fits Android: no
/// native libraries). Image-only/scanned pages yield empty text.
pub struct PdfTextExtractor;

impl TextExtractor for PdfTextExtractor {
    fn extract(&self, bytes: &[u8]) -> Result<Vec<ExtractedPage>, String> {
        if bytes.is_empty() {
            return Err("The PDF is empty.".to_string());
        }
        let document = lopdf::Document::load_mem(bytes)
            .map_err(|error| format!("Could not read the PDF: {error}"))?;
        let page_numbers: Vec<u32> = document.get_pages().keys().copied().collect();
        let mut pages = Vec::with_capacity(page_numbers.len());
        for page_number in page_numbers {
            let text = document
                .extract_text(&[page_number])
                .map_err(|error| format!("Could not extract text from page {page_number}: {error}"))?;
            pages.push(ExtractedPage {
                page_number: page_number as usize,
                text,
            });
        }
        pages.sort_by_key(|page| page.page_number);
        Ok(pages)
    }
}

/// Turns text into embedding vectors.
pub trait Embedder {
    fn embed(&self, text: &str) -> Vec<f32>;
}

/// Deterministic bag-of-words embedder for tests and previews: each word is
/// hashed (FNV-1a) into a bucket, so texts sharing vocabulary land close
/// together. It carries no semantics â€” the real embedder is a GGUF model.
pub struct KeywordEmbedder {
    dimension: usize,
}

impl KeywordEmbedder {
    pub fn new(dimension: usize) -> Self {
        Self { dimension }
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }
}

impl Default for KeywordEmbedder {
    fn default() -> Self {
        Self::new(64)
    }
}

impl Embedder for KeywordEmbedder {
    fn embed(&self, text: &str) -> Vec<f32> {
        let mut vector = vec![0.0_f32; self.dimension.max(1)];
        for word in text.split_whitespace() {
            let mut hash: u32 = 0x811c_9dc5;
            for byte in word.to_lowercase().bytes() {
                hash ^= u32::from(byte);
                hash = hash.wrapping_mul(0x0100_0193);
            }
            let bucket = (hash as usize) % vector.len();
            vector[bucket] += 1.0;
        }
        let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
        if norm > 0.0 {
            for value in &mut vector {
                *value /= norm;
            }
        }
        vector
    }
}

const CHUNK_SEPARATORS: [&str; 5] = ["\n\n", "\n", ". ", " ", ""];

/// Recursive character chunking: split on the coarsest separator present,
/// recursively split oversize pieces on finer separators, then merge small
/// pieces back up to `max_chars` carrying an overlap tail into each chunk.
pub fn chunk_text(text: &str, max_chars: usize, overlap_chars: usize) -> Vec<String> {
    let max_chars = max_chars.max(1);
    let segments = recursive_segments(text, max_chars, &CHUNK_SEPARATORS);
    merge_segments_with_overlap(&segments, max_chars, overlap_chars.min(max_chars.saturating_sub(1)))
}

fn recursive_segments(text: &str, max_chars: usize, separators: &[&str]) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.len() <= max_chars || separators.is_empty() {
        return if trimmed.len() > max_chars {
            hard_split(trimmed, max_chars)
        } else {
            vec![trimmed.to_string()]
        };
    }
    let (separator, rest) = separators.split_first().expect("non-empty separators");
    if separator.is_empty() {
        return trimmed
            .chars()
            .collect::<Vec<char>>()
            .chunks(max_chars.max(1))
            .map(|chunk| chunk.iter().collect::<String>())
            .filter(|piece| !piece.trim().is_empty())
            .collect();
    }
    if !trimmed.contains(separator) {
        return recursive_segments(trimmed, max_chars, rest);
    }
    let mut segments = Vec::new();
    for piece in trimmed.split(separator) {
        segments.extend(recursive_segments(piece, max_chars, rest));
    }
    segments
}

fn hard_split(text: &str, max_chars: usize) -> Vec<String> {
    text.chars()
        .collect::<Vec<char>>()
        .chunks(max_chars.max(1))
        .map(|chunk| chunk.iter().collect::<String>())
        .filter(|piece| !piece.trim().is_empty())
        .collect()
}

fn merge_segments_with_overlap(
    segments: &[String],
    max_chars: usize,
    overlap_chars: usize,
) -> Vec<String> {
    let joined_len = |window: &[String]| -> usize {
        window.iter().map(|part| part.len()).sum::<usize>() + window.len().saturating_sub(1)
    };
    if segments.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut start = 0_usize;
    while start < segments.len() {
        let mut end = start;
        while end < segments.len() && joined_len(&segments[start..=end]) <= max_chars {
            end += 1;
        }
        if end == start {
            end = start + 1;
        }
        chunks.push(segments[start..end].join(" "));
        if end >= segments.len() {
            break;
        }
        // Carry an overlap tail of the finished chunk into the next one,
        // always advancing at least one segment so the loop progresses.
        let mut next = end - 1;
        while next > start && joined_len(&segments[next..end]) <= overlap_chars {
            next -= 1;
        }
        if joined_len(&segments[next..end]) > overlap_chars {
            next += 1;
        }
        start = next.max(start + 1);
    }
    chunks
}

/// One chunk plus the heading path it was found under (empty for
/// unorganized documents).
#[derive(Clone, Debug, PartialEq)]
pub struct TextChunk {
    pub text: String,
    pub heading_path: Vec<String>,
}

fn heading_level(line: &str) -> Option<usize> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.len() > 90 {
        return None;
    }
    if let Some(stripped) = trimmed.strip_prefix('#') {
        let level = stripped.chars().take_while(|character| *character == '#').count() + 1;
        if stripped.trim().starts_with('#') || stripped.starts_with(' ') {
            return Some(level.min(3));
        }
        return None;
    }
    let lower = trimmed.to_lowercase();
    if lower.starts_with("chapter ") || lower.starts_with("part ") {
        return Some(1);
    }
    if lower.starts_with("section ") || lower.starts_with("subsection ") {
        return Some(2);
    }
    let letters: Vec<char> = trimmed.chars().filter(|character| character.is_alphabetic()).collect();
    let words = trimmed.split_whitespace().count();
    if letters.len() >= 4
        && words <= 10
        && !trimmed.ends_with('.')
        && letters.iter().all(|character| character.is_uppercase())
    {
        return Some(2);
    }
    None
}

/// Splits extracted pages into (heading_path, text) sections. Documents
/// without recognizable headings yield one section with an empty path.
pub fn split_into_sections(pages: &[ExtractedPage]) -> Vec<(Vec<String>, String)> {
    let mut sections: Vec<(Vec<String>, String)> = Vec::new();
    let mut path: Vec<String> = Vec::new();
    let mut current = String::new();
    let flush = |path: &mut Vec<String>, current: &mut String, sections: &mut Vec<(Vec<String>, String)>| {
        if !current.trim().is_empty() {
            sections.push((path.clone(), std::mem::take(current)));
        }
    };
    for page in pages {
        for line in page.text.lines() {
            if let Some(level) = heading_level(line) {
                flush(&mut path, &mut current, &mut sections);
                path.truncate(level.saturating_sub(1));
                while path.len() < level.saturating_sub(1) {
                    path.push(String::new());
                }
                if path.len() == level.saturating_sub(1) {
                    path.push(line.trim().trim_start_matches('#').trim().to_string());
                } else {
                    path[level - 1] = line.trim().trim_start_matches('#').trim().to_string();
                }
            } else {
                current.push_str(line);
                current.push('\n');
            }
        }
        current.push('\n');
    }
    flush(&mut path, &mut current, &mut sections);
    if sections.is_empty() {
        Vec::new()
    } else {
        sections
    }
}

/// Chunks every section recursively, keeping each chunk's heading path.
pub fn chunk_pages(pages: &[ExtractedPage], max_chars: usize) -> Vec<TextChunk> {
    let mut chunks = Vec::new();
    for (heading_path, section_text) in split_into_sections(pages) {
        for text in chunk_text(&section_text, max_chars, max_chars / 4) {
            chunks.push(TextChunk {
                text,
                heading_path: heading_path.clone(),
            });
        }
    }
    chunks
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IngestReport {
    pub document_id: String,
    pub pages: usize,
    pub chunks: usize,
}

/// Extracts, chunks, embeds, and stores one PDF. Re-ingesting the same
/// `document_id` replaces its previous chunks.
pub fn ingest_pdf<S: VectorStore>(
    store: &mut S,
    embedder: &dyn Embedder,
    extractor: &dyn TextExtractor,
    document_id: &str,
    pdf_bytes: &[u8],
    chunk_max_chars: usize,
) -> Result<IngestReport, String> {
    let pages = extractor.extract(pdf_bytes)?;
    store.delete_document(document_id)?;

    let mut chunk_count = 0_usize;
    for chunk in chunk_pages(&pages, chunk_max_chars) {
        let embedding = embedder.embed(&chunk.text);
        store.insert_chunk(document_id, &chunk.text, &embedding)?;
        chunk_count += 1;
    }
    Ok(IngestReport {
        document_id: document_id.to_string(),
        pages: pages.len(),
        chunks: chunk_count,
    })
}

/// Retrieves the chunks most similar to the question and asks the engine to
/// answer using only those passages.
pub fn answer_question<S: VectorStore>(
    store: &S,
    embedder: &dyn Embedder,
    engine: &dyn InferenceEngine,
    question: &str,
    limit: usize,
) -> Result<String, String> {
    if question.trim().is_empty() {
        return Err("Enter a question before asking the notebook.".to_string());
    }
    let hits = store.search(&embedder.embed(question), limit)?;
    let context = hits
        .iter()
        .map(|hit| hit.chunk.text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let prompt = if context.is_empty() {
        question.to_string()
    } else {
        format!("Answer using these passages from the document:\n{context}\n\nQuestion: {question}")
    };
    engine.generate(&[
        ConversationMessage::new(
            "system",
            "You are a helpful assistant running offline on the user's device. Answer clearly and accurately.",
        ),
        ConversationMessage::new("user", prompt),
    ])
}

/// Dependency-free `VectorStore` fake: keeps chunks in a Vec and ranks by
/// cosine distance. Used by host tests and UI previews.
#[derive(Default)]
pub struct InMemoryVectorStore {
    chunks: Vec<DocumentChunk>,
    next_id: i64,
}

impl InMemoryVectorStore {
    pub fn new() -> Self {
        Self {
            chunks: Vec::new(),
            next_id: 1,
        }
    }
}

impl VectorStore for InMemoryVectorStore {
    fn insert_chunk(
        &mut self,
        document_id: &str,
        text: &str,
        embedding: &[f32],
    ) -> Result<i64, String> {
        let id = self.next_id;
        self.next_id += 1;
        self.chunks.push(DocumentChunk {
            id,
            document_id: document_id.to_string(),
            text: text.to_string(),
            embedding: embedding.to_vec(),
        });
        Ok(id)
    }

    fn get_chunk(&self, chunk_id: i64) -> Result<Option<DocumentChunk>, String> {
        Ok(self.chunks.iter().find(|chunk| chunk.id == chunk_id).cloned())
    }

    fn update_chunk(
        &mut self,
        chunk_id: i64,
        text: &str,
        embedding: &[f32],
    ) -> Result<bool, String> {
        match self.chunks.iter_mut().find(|chunk| chunk.id == chunk_id) {
            Some(chunk) => {
                chunk.text = text.to_string();
                chunk.embedding = embedding.to_vec();
                Ok(true)
            }
            None => Ok(false),
        }
    }

    fn delete_chunk(&mut self, chunk_id: i64) -> Result<bool, String> {
        let before = self.chunks.len();
        self.chunks.retain(|chunk| chunk.id != chunk_id);
        Ok(self.chunks.len() != before)
    }

    fn delete_document(&mut self, document_id: &str) -> Result<usize, String> {
        let before = self.chunks.len();
        self.chunks.retain(|chunk| chunk.document_id != document_id);
        Ok(before - self.chunks.len())
    }

    fn count(&self) -> Result<usize, String> {
        Ok(self.chunks.len())
    }

    fn search(&self, query_embedding: &[f32], limit: usize) -> Result<Vec<SearchHit>, String> {
        let mut hits = Vec::new();
        for chunk in &self.chunks {
            hits.push(SearchHit {
                distance: cosine_distance(query_embedding, &chunk.embedding)?,
                chunk: chunk.clone(),
            });
        }
        hits.sort_by(|a, b| {
            a.distance
                .partial_cmp(&b.distance)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate(limit);
        Ok(hits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunking_never_cuts_words_and_keeps_every_word() {
        let text = "one two three four five six seven eight nine ten eleven twelve";
        let chunks = chunk_text(text, 20, 5);

        assert!(chunks.len() > 1);
        for chunk in &chunks {
            assert!(chunk.len() <= 20.max("eleven twelve".len()), "{chunk}");
            for word in chunk.split_whitespace() {
                assert!(text.split_whitespace().any(|expected| expected == word));
            }
        }
        assert!(chunks.last().expect("last chunk").contains("twelve"));
    }

    #[test]
    fn keyword_embedder_gives_similar_texts_a_smaller_distance() {
        let embedder = KeywordEmbedder::new(64);
        let query = embedder.embed("cats chase mice");
        let similar = embedder.embed("cats and mice");
        let different = embedder.embed("quantum chromodynamics equations");

        let similar_distance = cosine_distance(&query, &similar).expect("distance");
        let different_distance = cosine_distance(&query, &different).expect("distance");
        assert!(similar_distance < different_distance);
        assert_eq!(embedder.dimension(), 64);
    }

    #[test]
    fn in_memory_store_supports_the_full_crud_cycle() {
        let mut store = InMemoryVectorStore::new();
        let id = store
            .insert_chunk("doc", "hello world", &[1.0, 0.0])
            .expect("insert");
        assert_eq!(store.count().expect("count"), 1);
        assert_eq!(
            store.get_chunk(id).expect("get").expect("chunk").text,
            "hello world"
        );
        assert!(store
            .update_chunk(id, "hello android", &[0.0, 1.0])
            .expect("update"));
        let hits = store.search(&[0.0, 1.0], 5).expect("search");
        assert_eq!(hits[0].chunk.id, id);
        assert!(store.delete_chunk(id).expect("delete"));
        assert_eq!(store.count().expect("count"), 0);
    }
}
