//! Single-file SQLite persistence (`bookrag.db`): user profile,
//! conversations, messages, turn pairs, documents, and graph nodes.
//!
//! The turn pairing `{"randomUUID":[HumanMessageID, AIMessageID]}` from the
//! design is stored as a proper `conversation_turns` row with foreign keys
//! to both messages, which keeps it queryable and transactional.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub const MAX_USER_NAME_CHARS: usize = 30;

#[derive(Clone, Debug, PartialEq)]
pub struct Conversation {
    pub id: i64,
    pub title: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StoredMessage {
    pub id: i64,
    pub message_type: String,
    pub content: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StoredDocument {
    pub id: i64,
    pub name: String,
    pub extension: String,
    pub path: String,
    pub status: String,
    pub stage: String,
    pub chunks_done: i64,
    pub chunks_total: i64,
    pub size_bytes: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GraphNodeRecord {
    pub id: i64,
    pub parent_id: Option<i64>,
    pub kind: String,
    pub title: String,
    pub chunk_rowid: Option<i64>,
    pub depth: i64,
}

fn new_turn_uuid() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let counter = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    let mut state = nanos ^ counter.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    format!(
        "{:08x}-{:04x}-4{:03x}-{:04x}-{:012x}",
        (next() >> 32) as u32,
        (next() >> 48) as u16,
        (next() & 0x0fff) as u16,
        0x8000 | ((next() >> 50) as u16 & 0x3fff),
        next() & 0xffff_ffff_ffff
    )
}

pub struct BookRagDatabase {
    connection: rusqlite::Connection,
}

impl BookRagDatabase {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        crate::store::register_sqlite_vec_extension();
        let connection = rusqlite::Connection::open(path).map_err(|error| error.to_string())?;
        connection
            .execute_batch("PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;")
            .map_err(|error| error.to_string())?;
        let database = Self { connection };
        database.migrate()?;
        Ok(database)
    }
    pub fn open_in_memory() -> Result<Self, String> {
        crate::store::register_sqlite_vec_extension();
        let connection =
            rusqlite::Connection::open_in_memory().map_err(|error| error.to_string())?;
        let database = Self { connection };
        database.migrate()?;
        Ok(database)
    }

    fn migrate(&self) -> Result<(), String> {
        // open_in_memory shares the DDL above via a second connection path:
        // run it by reopening the same statements through execute_batch on
        // this connection (idempotent IF NOT EXISTS).
        self.connection
            .execute_batch(
                "PRAGMA foreign_keys=ON;
                 CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                 CREATE TABLE IF NOT EXISTS users (
                     id INTEGER PRIMARY KEY CHECK (id = 1),
                     name TEXT NOT NULL CHECK (length(name) BETWEEN 1 AND 30)
                 );
                 CREATE TABLE IF NOT EXISTS conversations (
                     conv_id INTEGER PRIMARY KEY AUTOINCREMENT,
                     user_id INTEGER NOT NULL DEFAULT 1 REFERENCES users(id),
                     title TEXT NOT NULL,
                     created_at TEXT NOT NULL DEFAULT (datetime('now'))
                 );
                 CREATE TABLE IF NOT EXISTS messages (
                     message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                     conv_id INTEGER NOT NULL REFERENCES conversations(conv_id) ON DELETE CASCADE,
                     type TEXT NOT NULL CHECK (type IN ('HumanMessage', 'AIMessage')),
                     content TEXT NOT NULL,
                     seq INTEGER NOT NULL
                 );
                 CREATE TABLE IF NOT EXISTS conversation_turns (
                     turn_uuid TEXT PRIMARY KEY,
                     conv_id INTEGER NOT NULL REFERENCES conversations(conv_id) ON DELETE CASCADE,
                     human_message_id INTEGER NOT NULL REFERENCES messages(message_id),
                     ai_message_id INTEGER NOT NULL REFERENCES messages(message_id)
                 );
                 CREATE TABLE IF NOT EXISTS documents (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     name TEXT NOT NULL,
                     extension TEXT NOT NULL,
                     path TEXT NOT NULL,
                     status TEXT NOT NULL DEFAULT 'imported',
                     stage TEXT NOT NULL DEFAULT 'queued',
                     chunks_done INTEGER NOT NULL DEFAULT 0,
                     chunks_total INTEGER NOT NULL DEFAULT 0,
                     size_bytes INTEGER NOT NULL DEFAULT 0,
                     created_at TEXT NOT NULL DEFAULT (datetime('now'))
                 );
                 CREATE TABLE IF NOT EXISTS graph_nodes (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                     parent_id INTEGER REFERENCES graph_nodes(id) ON DELETE CASCADE,
                     kind TEXT NOT NULL,
                     title TEXT NOT NULL,
                     chunk_rowid INTEGER,
                     depth INTEGER NOT NULL DEFAULT 0
                 );",
            )
            .map_err(|error| error.to_string())?;
        self.add_document_progress_columns()
    }

    fn add_document_progress_columns(&self) -> Result<(), String> {
        let mut statement = self
            .connection
            .prepare("PRAGMA table_info(documents)")
            .map_err(|error| error.to_string())?;
        let existing: Vec<String> = statement
            .query_map([], |row| row.get::<_, String>(1))
            .map_err(|error| error.to_string())?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())?;
        for (column, definition) in [
            ("stage", "TEXT NOT NULL DEFAULT 'queued'"),
            ("chunks_done", "INTEGER NOT NULL DEFAULT 0"),
            ("chunks_total", "INTEGER NOT NULL DEFAULT 0"),
            ("size_bytes", "INTEGER NOT NULL DEFAULT 0"),
        ] {
            if !existing.iter().any(|name| name == column) {
                self.connection
                    .execute(&format!("ALTER TABLE documents ADD COLUMN {column} {definition}"), [])
                    .map_err(|error| error.to_string())?;
            }
        }
        Ok(())
    }

    pub fn user_name(&self) -> Result<String, String> {
        let mut statement = self
            .connection
            .prepare("SELECT name FROM users WHERE id = 1")
            .map_err(|error| error.to_string())?;
        let mut rows = statement.query([]).map_err(|error| error.to_string())?;
        match rows.next().map_err(|error| error.to_string())? {
            Some(row) => row.get(0).map_err(|error| error.to_string()),
            None => Ok("User".to_string()),
        }
    }

    pub fn set_user_name(&self, name: &str) -> Result<(), String> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err("Name must not be empty.".to_string());
        }
        if trimmed.chars().count() > MAX_USER_NAME_CHARS {
            return Err(format!(
                "Name must be at most {MAX_USER_NAME_CHARS} characters."
            ));
        }
        self.connection
            .execute(
                "INSERT INTO users (id, name) VALUES (1, ?1)
                 ON CONFLICT(id) DO UPDATE SET name = excluded.name",
                (trimmed,),
            )
            .map_err(|error| error.to_string())?;
        Ok(())
    }

    pub fn create_conversation(&self, title: &str) -> Result<i64, String> {
        let transaction = self
            .connection
            .unchecked_transaction()
            .map_err(|error| error.to_string())?;
        transaction
            .execute(
                "INSERT INTO users (id, name) VALUES (1, 'User') ON CONFLICT(id) DO NOTHING",
                [],
            )
            .map_err(|error| error.to_string())?;
        transaction
            .execute(
                "INSERT INTO conversations (title) VALUES (?1)",
                (title.trim().if_empty("Untitled session"),),
            )
            .map_err(|error| error.to_string())?;
        let id = transaction.last_insert_rowid();
        transaction.commit().map_err(|error| error.to_string())?;
        Ok(id)
    }

    pub fn list_conversations(&self) -> Result<Vec<Conversation>, String> {
        let mut statement = self
            .connection
            .prepare("SELECT conv_id, title FROM conversations ORDER BY conv_id")
            .map_err(|error| error.to_string())?;
        let rows = statement
            .query_map([], |row| {
                Ok(Conversation {
                    id: row.get(0)?,
                    title: row.get(1)?,
                })
            })
            .map_err(|error| error.to_string())?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())
    }

    /// Appends one human+AI exchange as a turn: both messages and the pair
    /// row land in a single transaction, or none of them do.
    pub fn append_turn(
        &self,
        conv_id: i64,
        human_content: &str,
        ai_content: &str,
    ) -> Result<(String, i64, i64), String> {
        let transaction = self
            .connection
            .unchecked_transaction()
            .map_err(|error| error.to_string())?;
        let next_seq: i64 = transaction
            .query_row(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM messages WHERE conv_id = ?1",
                (conv_id,),
                |row| row.get(0),
            )
            .map_err(|error| error.to_string())?;
        transaction
            .execute(
                "INSERT INTO messages (conv_id, type, content, seq) VALUES (?1, 'HumanMessage', ?2, ?3)",
                (conv_id, human_content, next_seq),
            )
            .map_err(|error| error.to_string())?;
        let human_id = transaction.last_insert_rowid();
        transaction
            .execute(
                "INSERT INTO messages (conv_id, type, content, seq) VALUES (?1, 'AIMessage', ?2, ?3)",
                (conv_id, ai_content, next_seq + 1),
            )
            .map_err(|error| error.to_string())?;
        let ai_id = transaction.last_insert_rowid();
        let turn_uuid = new_turn_uuid();
        transaction
            .execute(
                "INSERT INTO conversation_turns (turn_uuid, conv_id, human_message_id, ai_message_id) VALUES (?1, ?2, ?3, ?4)",
                (turn_uuid.clone(), conv_id, human_id, ai_id),
            )
            .map_err(|error| error.to_string())?;
        transaction.commit().map_err(|error| error.to_string())?;
        Ok((turn_uuid, human_id, ai_id))
    }

    pub fn list_messages(&self, conv_id: i64) -> Result<Vec<StoredMessage>, String> {
        let mut statement = self
            .connection
            .prepare(
                "SELECT message_id, type, content FROM messages WHERE conv_id = ?1 ORDER BY seq",
            )
            .map_err(|error| error.to_string())?;
        let rows = statement
            .query_map((conv_id,), |row| {
                Ok(StoredMessage {
                    id: row.get(0)?,
                    message_type: row.get(1)?,
                    content: row.get(2)?,
                })
            })
            .map_err(|error| error.to_string())?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())
    }

    pub fn delete_conversation(&self, conv_id: i64) -> Result<bool, String> {
        self.connection
            .execute(
                "DELETE FROM conversations WHERE conv_id = ?1",
                (conv_id,),
            )
            .map_err(|error| error.to_string())
            .map(|deleted| deleted > 0)
    }

    pub fn register_document(
        &self,
        name: &str,
        extension: &str,
        path: &str,
    ) -> Result<i64, String> {
        self.connection
            .execute(
                "INSERT INTO documents (name, extension, path) VALUES (?1, ?2, ?3)",
                (name, extension, path),
            )
            .map_err(|error| error.to_string())?;
        Ok(self.connection.last_insert_rowid())
    }

    pub fn update_conversation_title(&self, conv_id: i64, title: &str) -> Result<(), String> {
        let trimmed = title.trim();
        if trimmed.is_empty() {
            return Err("Conversation title must not be empty.".to_string());
        }
        self.connection
            .execute(
                "UPDATE conversations SET title = ?1 WHERE conv_id = ?2",
                (trimmed, conv_id),
            )
            .map_err(|error| error.to_string())?;
        Ok(())
    }

    /// One-time import of a legacy localStorage session: creates the
    /// conversation and appends every answered pair as a turn.
    pub fn import_legacy_session(
        &self,
        title: &str,
        pairs: &[(String, String)],
    ) -> Result<i64, String> {
        let conv_id = self.create_conversation(title)?;
        for (question, answer) in pairs {
            self.append_turn(conv_id, question, answer)?;
        }
        Ok(conv_id)
    }

    pub fn set_document_progress(
        &self,
        document_id: i64,
        stage: &str,
        chunks_done: i64,
        chunks_total: i64,
        status: Option<&str>,
        size_bytes: Option<i64>,
    ) -> Result<(), String> {
        self.connection
            .execute(
                "UPDATE documents SET stage = ?1, chunks_done = ?2, chunks_total = ?3,
                    status = COALESCE(?4, status), size_bytes = COALESCE(?5, size_bytes)
                 WHERE id = ?6",
                (
                    stage,
                    chunks_done,
                    chunks_total,
                    status,
                    size_bytes,
                    document_id,
                ),
            )
            .map_err(|error| error.to_string())?;
        Ok(())
    }

    /// Deletes a document everywhere in the database (graph nodes cascade
    /// via FK; chunks/vec/fts rows use the numeric id as document key).
    /// Returns the file path so the caller can unlink it. Idempotent.
    pub fn delete_document_cascade(&self, document_id: i64) -> Result<Option<String>, String> {
        use rusqlite::OptionalExtension;
        let path: Option<String> = self
            .connection
            .query_row(
                "SELECT path FROM documents WHERE id = ?1",
                (document_id,),
                |row| row.get(0),
            )
            .optional()
            .map_err(|error| error.to_string())?;
        let Some(path) = path else {
            return Ok(None);
        };
        let key = document_id.to_string();
        let table_exists = |transaction: &rusqlite::Transaction, name: &str| -> bool {
            transaction
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE name = ?1",
                    (name,),
                    |row| row.get::<_, i64>(0),
                )
                .map(|count| count > 0)
                .unwrap_or(false)
        };
        let transaction = self
            .connection
            .unchecked_transaction()
            .map_err(|error| error.to_string())?;
        // Chunk tables are created lazily by the vector store; a fresh
        // database may not have them yet, which must not fail deletion.
        if table_exists(&transaction, "chunks") {
            let mut statement = transaction
                .prepare("SELECT id FROM chunks WHERE document_id = ?1")
                .map_err(|error| error.to_string())?;
            let chunk_ids: Vec<i64> = statement
                .query_map((key.clone(),), |row| row.get(0))
                .map_err(|error| error.to_string())?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|error| error.to_string())?;
            drop(statement);
            for chunk_id in &chunk_ids {
                if table_exists(&transaction, "vec_chunks") {
                    transaction
                        .execute("DELETE FROM vec_chunks WHERE rowid = ?1", (chunk_id,))
                        .map_err(|error| error.to_string())?;
                }
                if table_exists(&transaction, "chunk_fts") {
                    transaction
                        .execute("DELETE FROM chunk_fts WHERE rowid = ?1", (chunk_id,))
                        .map_err(|error| error.to_string())?;
                }
            }
            transaction
                .execute("DELETE FROM chunks WHERE document_id = ?1", (key,))
                .map_err(|error| error.to_string())?;
        }
        transaction
            .execute("DELETE FROM documents WHERE id = ?1", (document_id,))
            .map_err(|error| error.to_string())?;
        transaction.commit().map_err(|error| error.to_string())?;
        Ok(Some(path))
    }

    pub fn set_document_status(&self, document_id: i64, status: &str) -> Result<(), String> {
        self.connection
            .execute(
                "UPDATE documents SET status = ?1 WHERE id = ?2",
                (status, document_id),
            )
            .map_err(|error| error.to_string())?;
        Ok(())
    }

    pub fn list_documents(&self) -> Result<Vec<StoredDocument>, String> {
        let mut statement = self
            .connection
            .prepare("SELECT id, name, extension, path, status, stage, chunks_done, chunks_total, size_bytes FROM documents ORDER BY id")
            .map_err(|error| error.to_string())?;
        let rows = statement
            .query_map([], |row| {
                Ok(StoredDocument {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    extension: row.get(2)?,
                    path: row.get(3)?,
                    status: row.get(4)?,
                    stage: row.get(5)?,
                    chunks_done: row.get(6)?,
                    chunks_total: row.get(7)?,
                    size_bytes: row.get(8)?,
                })
            })
            .map_err(|error| error.to_string())?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())
    }

    /// Replaces a document's graph tree (used after (re-)ingestion).
    pub fn replace_graph_tree(
        &self,
        document_id: i64,
        nodes: &[GraphNodeRecord],
    ) -> Result<(), String> {
        let transaction = self
            .connection
            .unchecked_transaction()
            .map_err(|error| error.to_string())?;
        transaction
            .execute(
                "DELETE FROM graph_nodes WHERE document_id = ?1",
                (document_id,),
            )
            .map_err(|error| error.to_string())?;
        let mut ids: Vec<i64> = Vec::with_capacity(nodes.len());
        for node in nodes {
            let parent = node.parent_id.map(|index| ids[index as usize]);
            transaction
                .execute(
                    "INSERT INTO graph_nodes (document_id, parent_id, kind, title, chunk_rowid, depth) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    (
                        document_id,
                        parent,
                        &node.kind,
                        &node.title,
                        node.chunk_rowid,
                        node.depth,
                    ),
                )
                .map_err(|error| error.to_string())?;
            ids.push(transaction.last_insert_rowid());
        }
        transaction.commit().map_err(|error| error.to_string())?;
        Ok(())
    }

    pub fn list_graph_nodes(&self, document_id: i64) -> Result<Vec<GraphNodeRecord>, String> {
        let mut statement = self
            .connection
            .prepare(
                "SELECT id, parent_id, kind, title, chunk_rowid, depth FROM graph_nodes WHERE document_id = ?1 ORDER BY id",
            )
            .map_err(|error| error.to_string())?;
        let rows = statement
            .query_map((document_id,), |row| {
                Ok(GraphNodeRecord {
                    id: row.get(0)?,
                    parent_id: row.get(1)?,
                    kind: row.get(2)?,
                    title: row.get(3)?,
                    chunk_rowid: row.get(4)?,
                    depth: row.get(5)?,
                })
            })
            .map_err(|error| error.to_string())?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())
    }

    pub fn set_meta(&self, key: &str, value: &str) -> Result<(), String> {
        self.connection
            .execute(
                "INSERT INTO meta (key, value) VALUES (?1, ?2) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
            .map_err(|error| error.to_string())?;
        Ok(())
    }

    pub fn get_meta(&self, key: &str) -> Result<Option<String>, String> {
        let mut statement = self
            .connection
            .prepare("SELECT value FROM meta WHERE key = ?1")
            .map_err(|error| error.to_string())?;
        let mut rows = statement.query((key,)).map_err(|error| error.to_string())?;
        match rows.next().map_err(|error| error.to_string())? {
            Some(row) => Ok(Some(row.get(0).map_err(|error| error.to_string())?)),
            None => Ok(None),
        }
    }
}

trait IfEmpty {
    fn if_empty<'a>(&'a self, fallback: &'a str) -> &'a str;
}

impl IfEmpty for str {
    fn if_empty<'a>(&'a self, fallback: &'a str) -> &'a str {
        if self.is_empty() {
            fallback
        } else {
            self
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_name_is_capped_at_30_characters() {
        let database = BookRagDatabase::open_in_memory().expect("open");
        assert_eq!(database.user_name().expect("default"), "User");
        database.set_user_name("motaz").expect("set name");
        assert_eq!(database.user_name().expect("read"), "motaz");
        assert!(database.set_user_name(&"x".repeat(31)).is_err());
        assert!(database.set_user_name("  ").is_err());
        assert_eq!(database.user_name().expect("unchanged"), "motaz");
    }

    #[test]
    fn turns_pair_human_and_ai_messages_with_foreign_keys() {
        let database = BookRagDatabase::open_in_memory().expect("open");
        let conv_id = database.create_conversation("RAG notes").expect("create");
        let (turn_uuid, human_id, ai_id) = database
            .append_turn(conv_id, "What is BM25?", "A sparse ranking function.")
            .expect("append turn");
        assert!(!turn_uuid.is_empty());
        assert_ne!(human_id, ai_id);

        let messages = database.list_messages(conv_id).expect("list");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].message_type, "HumanMessage");
        assert_eq!(messages[0].content, "What is BM25?");
        assert_eq!(messages[1].message_type, "AIMessage");
        assert_eq!(messages[1].id, ai_id);

        database.delete_conversation(conv_id).expect("delete");
        assert!(database.list_messages(conv_id).expect("list").is_empty());
    }

    #[test]
    fn conversation_title_updates_persist() {
        let database = BookRagDatabase::open_in_memory().expect("open");
        let conv_id = database.create_conversation("Old title").expect("create");
        database
            .update_conversation_title(conv_id, "Renamed by user")
            .expect("rename");
        let rows = database.list_conversations().expect("list");
        assert_eq!(rows[0].title, "Renamed by user");
        assert!(database.update_conversation_title(conv_id, "   ").is_err());
    }

    #[test]
    fn legacy_import_creates_conversation_with_turns() {
        let database = BookRagDatabase::open_in_memory().expect("open");
        let conv_id = database
            .import_legacy_session(
                "Spring Boot",
                &[("What is Spring?".to_string(), "A Java framework.".to_string())],
            )
            .expect("import");
        let messages = database.list_messages(conv_id).expect("messages");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].content, "A Java framework.");
    }

    #[test]
    fn document_progress_and_cascade_delete() {
        let database = BookRagDatabase::open_in_memory().expect("open");
        let document_id = database
            .register_document("paper", "pdf", "/files/documents/paper.pdf")
            .expect("register");
        database
            .set_document_progress(document_id, "embedding", 3, 10, Some("indexing"), Some(2048))
            .expect("progress");
        let documents = database.list_documents().expect("list");
        assert_eq!(documents[0].stage, "embedding");
        assert_eq!(documents[0].chunks_done, 3);
        assert_eq!(documents[0].chunks_total, 10);
        assert_eq!(documents[0].size_bytes, 2048);
        assert_eq!(documents[0].status, "indexing");

        let removed_path = database
            .delete_document_cascade(document_id)
            .expect("cascade delete");
        assert_eq!(removed_path.as_deref(), Some("/files/documents/paper.pdf"));
        assert!(database.list_documents().expect("list").is_empty());
        // Idempotent: deleting again reports nothing removed.
        assert_eq!(
            database.delete_document_cascade(document_id).expect("again"),
            None
        );
    }

    #[test]
    fn documents_and_graph_tree_round_trip() {
        let database = BookRagDatabase::open_in_memory().expect("open");
        let document_id = database
            .register_document("paper", "pdf", "/files/documents/paper.pdf")
            .expect("register");
        database
            .set_document_status(document_id, "indexed")
            .expect("status");
        let documents = database.list_documents().expect("list");
        assert_eq!(documents[0].status, "indexed");
        assert_eq!(documents[0].extension, "pdf");

        database
            .replace_graph_tree(
                document_id,
                &[
                    GraphNodeRecord {
                        id: 0,
                        parent_id: None,
                        kind: "Document".to_string(),
                        title: "paper".to_string(),
                        chunk_rowid: None,
                        depth: 0,
                    },
                    GraphNodeRecord {
                        id: 0,
                        parent_id: Some(0),
                        kind: "Chunk".to_string(),
                        title: "intro".to_string(),
                        chunk_rowid: Some(42),
                        depth: 1,
                    },
                ],
            )
            .expect("save tree");
        let nodes = database.list_graph_nodes(document_id).expect("nodes");
        assert_eq!(nodes.len(), 2);
        assert_eq!(nodes[1].parent_id, Some(nodes[0].id));
        assert_eq!(nodes[1].chunk_rowid, Some(42));
    }
}
