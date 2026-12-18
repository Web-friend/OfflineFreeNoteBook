

#[cfg(feature = "sqlite-store")]
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub struct DocumentChunk {
    pub id: i64,
    pub document_id: String,
    pub text: String,
    pub embedding: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SearchHit {
    pub chunk: DocumentChunk,
    pub distance: f32,
}

/// Storage seam for embedded document chunks. The SQLite implementation
/// below is the on-device store; `InMemoryVectorStore` (in `ingestion`)
/// is the dependency-free fake used by host tests.
pub trait VectorStore {
    fn insert_chunk(
        &mut self,
        document_id: &str,
        text: &str,
        embedding: &[f32],
    ) -> Result<i64, String>;

    fn get_chunk(&self, chunk_id: i64) -> Result<Option<DocumentChunk>, String>;

    fn update_chunk(
        &mut self,
        chunk_id: i64,
        text: &str,
        embedding: &[f32],
    ) -> Result<bool, String>;

    fn delete_chunk(&mut self, chunk_id: i64) -> Result<bool, String>;

    /// Deletes every chunk of a document; returns how many were removed.
    fn delete_document(&mut self, document_id: &str) -> Result<usize, String>;

    fn count(&self) -> Result<usize, String>;

    /// Nearest neighbours first. Distance is cosine distance:
    /// 0 is identical, 1 is unrelated, 2 is opposite.
    fn search(&self, query_embedding: &[f32], limit: usize) -> Result<Vec<SearchHit>, String>;
}

pub fn cosine_distance(left: &[f32], right: &[f32]) -> Result<f32, String> {
    if left.len() != right.len() {
        return Err(format!(
            "Embedding dimensions differ: {} vs {}.",
            left.len(),
            right.len()
        ));
    }
    let mut dot = 0.0_f32;
    let mut left_norm = 0.0_f32;
    let mut right_norm = 0.0_f32;
    for (a, b) in left.iter().zip(right) {
        dot += a * b;
        left_norm += a * a;
        right_norm += b * b;
    }
    let denominator = left_norm.sqrt() * right_norm.sqrt();
    if denominator == 0.0 {
        return Ok(1.0);
    }
    Ok(1.0 - dot / denominator)
}

#[cfg(feature = "sqlite-store")]
fn serialize_embedding(embedding: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(embedding.len() * 4);
    for value in embedding {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

#[cfg(feature = "sqlite-store")]
fn deserialize_embedding(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

#[cfg(feature = "sqlite-store")]
pub(crate) fn register_sqlite_vec_extension() {
    use std::sync::Once;
    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| {
        // SAFETY: sqlite3_auto_extension only stores the function pointer;
        // sqlite3_vec_init has the C signature sqlite-vec expects.
        unsafe {
            rusqlite::ffi::sqlite3_auto_extension(Some(std::mem::transmute::<
                *const (),
                unsafe extern "C" fn(
                    *mut rusqlite::ffi::sqlite3,
                    *mut *mut std::ffi::c_char,
                    *const rusqlite::ffi::sqlite3_api_routines,
                ) -> i32,
            >(sqlite_vec::sqlite3_vec_init as *const ())));
        }
    });
}

#[cfg(feature = "sqlite-store")]
/// SQLite + sqlite-vec store. Chunks live in a plain table; embeddings live
/// in a `vec0` virtual table keyed by the chunk id.
#[cfg(feature = "sqlite-store")]
pub struct SqliteVectorStore {
    connection: rusqlite::Connection,
    dimension: usize,
}

#[cfg(feature = "sqlite-store")]
impl SqliteVectorStore {
    pub fn open_in_memory(dimension: usize) -> Result<Self, String> {
        // Auto-extensions only apply to connections opened after registration.
        register_sqlite_vec_extension();
        Self::open(rusqlite::Connection::open_in_memory(), dimension)
    }

    pub fn open_file(path: impl AsRef<Path>, dimension: usize) -> Result<Self, String> {
        register_sqlite_vec_extension();
        Self::open(rusqlite::Connection::open(path), dimension)
    }

    fn open(
        connection: Result<rusqlite::Connection, rusqlite::Error>,
        dimension: usize,
    ) -> Result<Self, String> {
        if dimension == 0 {
            return Err("Embedding dimension must be greater than zero.".to_string());
        }
        register_sqlite_vec_extension();
        let connection = connection.map_err(|error| error.to_string())?;
        connection
            .execute_batch(
                "PRAGMA journal_mode=WAL;
                 PRAGMA busy_timeout=5000;
                 CREATE TABLE IF NOT EXISTS chunks (
                     id INTEGER PRIMARY KEY,
                     document_id TEXT NOT NULL,
                     text TEXT NOT NULL
                 );
                 CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
                 CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(text, content='chunks', content_rowid='id');
                 INSERT INTO chunk_fts(chunk_fts) VALUES ('rebuild');",
            )
            .map_err(|error| error.to_string())?;
        let create_vec = format!(
            "CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(embedding float[{dimension}])"
        );
        connection
            .execute(&create_vec, [])
            .map_err(|error| error.to_string())?;
        Ok(Self {
            connection,
            dimension,
        })
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    fn check_dimension(&self, embedding: &[f32]) -> Result<(), String> {
        if embedding.len() != self.dimension {
            return Err(format!(
                "Embedding has {} dimensions; this store expects {}.",
                embedding.len(),
                self.dimension
            ));
        }
        Ok(())
    }

    /// BM25 sparse retrieval via SQLite FTS5's built-in `bm25()` ranking.
    /// Lower score is a better match (FTS5 convention). Returns chunk ids
    /// best-first with their scores; empty when no term matches.
    pub fn bm25_search(&self, query: &str, limit: usize) -> Result<Vec<(i64, f32)>, String> {
        let terms: Vec<String> = query
            .split(|character: char| !character.is_alphanumeric())
            .filter(|term| !term.is_empty())
            .map(|term| format!("\"{}\"", term.replace('"', "")))
            .collect();
        if terms.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let match_expression = terms.join(" OR ");
        let mut statement = self
            .connection
            .prepare(
                "SELECT rowid, bm25(chunk_fts) AS score FROM chunk_fts
                 WHERE chunk_fts MATCH ?1 ORDER BY score LIMIT ?2",
            )
            .map_err(|error| error.to_string())?;
        let rows = statement
            .query_map((match_expression, limit as i64), |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, f32>(1)?))
            })
            .map_err(|error| error.to_string())?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())
    }
}

#[cfg(feature = "sqlite-store")]
impl VectorStore for SqliteVectorStore {
    fn insert_chunk(
        &mut self,
        document_id: &str,
        text: &str,
        embedding: &[f32],
    ) -> Result<i64, String> {
        self.check_dimension(embedding)?;
        let transaction = self
            .connection
            .transaction()
            .map_err(|error| error.to_string())?;
        transaction
            .execute(
                "INSERT INTO chunks (document_id, text) VALUES (?1, ?2)",
                (document_id, text),
            )
            .map_err(|error| error.to_string())?;
        let chunk_id = transaction.last_insert_rowid();
        transaction
            .execute(
                "INSERT INTO vec_chunks (rowid, embedding) VALUES (?1, ?2)",
                (chunk_id, serialize_embedding(embedding)),
            )
            .map_err(|error| error.to_string())?;
        transaction
            .execute(
                "INSERT INTO chunk_fts (rowid, text) VALUES (?1, ?2)",
                (chunk_id, text),
            )
            .map_err(|error| error.to_string())?;
        transaction.commit().map_err(|error| error.to_string())?;
        Ok(chunk_id)
    }

    fn get_chunk(&self, chunk_id: i64) -> Result<Option<DocumentChunk>, String> {
        let mut statement = self
            .connection
            .prepare(
                "SELECT c.id, c.document_id, c.text, v.embedding
                 FROM chunks c JOIN vec_chunks v ON v.rowid = c.id
                 WHERE c.id = ?1",
            )
            .map_err(|error| error.to_string())?;
        let mut rows = statement
            .query((chunk_id,))
            .map_err(|error| error.to_string())?;
        match rows.next().map_err(|error| error.to_string())? {
            Some(row) => {
                let embedding_bytes: Vec<u8> = row.get(3).map_err(|error| error.to_string())?;
                Ok(Some(DocumentChunk {
                    id: row.get(0).map_err(|error| error.to_string())?,
                    document_id: row.get(1).map_err(|error| error.to_string())?,
                    text: row.get(2).map_err(|error| error.to_string())?,
                    embedding: deserialize_embedding(&embedding_bytes),
                }))
            }
            None => Ok(None),
        }
    }

    fn update_chunk(
        &mut self,
        chunk_id: i64,
        text: &str,
        embedding: &[f32],
    ) -> Result<bool, String> {
        self.check_dimension(embedding)?;
        let transaction = self
            .connection
            .transaction()
            .map_err(|error| error.to_string())?;
        let updated = transaction
            .execute(
                "UPDATE chunks SET text = ?1 WHERE id = ?2",
                (text, chunk_id),
            )
            .map_err(|error| error.to_string())?;
        if updated == 0 {
            return Ok(false);
        }
        transaction
            .execute(
                "UPDATE vec_chunks SET embedding = ?1 WHERE rowid = ?2",
                (serialize_embedding(embedding), chunk_id),
            )
            .map_err(|error| error.to_string())?;
        transaction
            .execute(
                "UPDATE chunk_fts SET text = ?1 WHERE rowid = ?2",
                (text, chunk_id),
            )
            .map_err(|error| error.to_string())?;
        transaction.commit().map_err(|error| error.to_string())?;
        Ok(true)
    }

    fn delete_chunk(&mut self, chunk_id: i64) -> Result<bool, String> {
        let transaction = self
            .connection
            .transaction()
            .map_err(|error| error.to_string())?;
        let deleted = transaction
            .execute("DELETE FROM chunks WHERE id = ?1", (chunk_id,))
            .map_err(|error| error.to_string())?;
        if deleted == 0 {
            return Ok(false);
        }
        transaction
            .execute("DELETE FROM vec_chunks WHERE rowid = ?1", (chunk_id,))
            .map_err(|error| error.to_string())?;
        transaction
            .execute("DELETE FROM chunk_fts WHERE rowid = ?1", (chunk_id,))
            .map_err(|error| error.to_string())?;
        transaction.commit().map_err(|error| error.to_string())?;
        Ok(true)
    }

    fn delete_document(&mut self, document_id: &str) -> Result<usize, String> {
        let transaction = self
            .connection
            .transaction()
            .map_err(|error| error.to_string())?;
        let mut statement = transaction
            .prepare("SELECT id FROM chunks WHERE document_id = ?1")
            .map_err(|error| error.to_string())?;
        let ids: Vec<i64> = statement
            .query_map((document_id,), |row| row.get(0))
            .map_err(|error| error.to_string())?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())?;
        drop(statement);
        for chunk_id in &ids {
            transaction
                .execute("DELETE FROM vec_chunks WHERE rowid = ?1", (chunk_id,))
                .map_err(|error| error.to_string())?;
            transaction
                .execute("DELETE FROM chunk_fts WHERE rowid = ?1", (chunk_id,))
                .map_err(|error| error.to_string())?;
        }
        let deleted = transaction
            .execute(
                "DELETE FROM chunks WHERE document_id = ?1",
                (document_id,),
            )
            .map_err(|error| error.to_string())?;
        transaction.commit().map_err(|error| error.to_string())?;
        Ok(deleted)
    }

    fn count(&self) -> Result<usize, String> {
        self.connection
            .query_row("SELECT COUNT(*) FROM chunks", [], |row| row.get::<_, i64>(0))
            .map(|count| count as usize)
            .map_err(|error| error.to_string())
    }

    fn search(&self, query_embedding: &[f32], limit: usize) -> Result<Vec<SearchHit>, String> {
        self.check_dimension(query_embedding)?;
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut statement = self
            .connection
            .prepare(
                "SELECT c.id, c.document_id, c.text, v.embedding,
                        vec_distance_cosine(v.embedding, ?1) AS distance
                 FROM vec_chunks v JOIN chunks c ON c.id = v.rowid
                 WHERE v.embedding MATCH ?1 AND k = ?2
                 ORDER BY distance",
            )
            .map_err(|error| error.to_string())?;
        let query_bytes = serialize_embedding(query_embedding);
        let mut rows = statement
            .query((query_bytes.as_slice(), limit as i64))
            .map_err(|error| error.to_string())?;
        let mut hits = Vec::new();
        while let Some(row) = rows.next().map_err(|error| error.to_string())? {
            let embedding_bytes: Vec<u8> = row.get(3).map_err(|error| error.to_string())?;
            hits.push(SearchHit {
                chunk: DocumentChunk {
                    id: row.get(0).map_err(|error| error.to_string())?,
                    document_id: row.get(1).map_err(|error| error.to_string())?,
                    text: row.get(2).map_err(|error| error.to_string())?,
                    embedding: deserialize_embedding(&embedding_bytes),
                },
                distance: row.get(4).map_err(|error| error.to_string())?,
            });
        }
        Ok(hits)
    }
}
