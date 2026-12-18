use androidapp::ingestion::InMemoryVectorStore;
use androidapp::store::VectorStore;

#[test]
fn in_memory_store_orders_nearest_chunks_first() {
    let mut store = InMemoryVectorStore::new();
    store.insert_chunk("doc", "far away", &[0.0, 1.0]).expect("insert far");
    let near_id = store
        .insert_chunk("doc", "nearby match", &[0.99, 0.01])
        .expect("insert near");

    let hits = store.search(&[1.0, 0.0], 2).expect("search");
    assert_eq!(hits[0].chunk.id, near_id);
    assert!(hits[0].distance < hits[1].distance);
}

#[test]
fn in_memory_store_rejects_mismatched_dimensions() {
    let mut store = InMemoryVectorStore::new();
    store.insert_chunk("doc", "two dims", &[1.0, 0.0]).expect("insert");
    assert!(store.search(&[1.0, 0.0, 0.0], 5).is_err());
}

#[cfg(feature = "sqlite-store")]
mod sqlite {
    use super::*;
    use androidapp::store::SqliteVectorStore;

    #[test]
    fn sqlite_store_supports_full_crud_and_knn_search() {
        let mut store = SqliteVectorStore::open_in_memory(2).expect("open store");
        assert_eq!(store.dimension(), 2);

        let first_id = store
            .insert_chunk("doc-a", "the cat sat", &[1.0, 0.0])
            .expect("insert first");
        let second_id = store
            .insert_chunk("doc-a", "quantum fields", &[0.0, 1.0])
            .expect("insert second");
        store
            .insert_chunk("doc-b", "another topic", &[0.7, 0.7])
            .expect("insert third");
        assert_eq!(store.count().expect("count"), 3);

        let fetched = store.get_chunk(first_id).expect("get").expect("chunk");
        assert_eq!(fetched.text, "the cat sat");
        assert_eq!(fetched.document_id, "doc-a");
        assert_eq!(fetched.embedding, vec![1.0, 0.0]);

        let hits = store.search(&[1.0, 0.0], 2).expect("search");
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].chunk.id, first_id);
        assert!(hits[0].distance < hits[1].distance);

        assert!(store
            .update_chunk(second_id, "quantum chromodynamics", &[0.9, 0.1])
            .expect("update"));
        let updated = store.get_chunk(second_id).expect("get").expect("chunk");
        assert_eq!(updated.text, "quantum chromodynamics");
        assert_eq!(updated.embedding, vec![0.9, 0.1]);
        // The exact-match first chunk still ranks first; the updated second
        // chunk is now the runner-up instead of the unrelated third chunk.
        let hits = store.search(&[1.0, 0.0], 2).expect("search after update");
        assert_eq!(hits[0].chunk.id, first_id);
        assert_eq!(hits[1].chunk.id, second_id);

        assert!(store.delete_chunk(first_id).expect("delete chunk"));
        assert_eq!(store.count().expect("count"), 2);
        assert!(store.get_chunk(first_id).expect("get deleted").is_none());
        assert!(!store.delete_chunk(first_id).expect("delete again"));

        let removed = store.delete_document("doc-a").expect("delete document");
        assert_eq!(removed, 1);
        assert_eq!(store.count().expect("count"), 1);
    }

    #[test]
    fn sqlite_store_rejects_wrong_dimension_embeddings() {
        let mut store = SqliteVectorStore::open_in_memory(3).expect("open store");
        assert!(store.insert_chunk("doc", "bad dim", &[1.0, 0.0]).is_err());
        assert!(store.search(&[1.0, 0.0], 5).is_err());
        assert!(store.update_chunk(1, "bad dim", &[1.0]).is_err());
        assert_eq!(store.count().expect("count"), 0);
    }

    #[test]
    fn sqlite_store_persists_chunks_to_a_file() {
        let path = std::env::temp_dir().join(format!(
            "bookrag-store-test-{}.db",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        {
            let mut store = SqliteVectorStore::open_file(&path, 2).expect("open file store");
            store
                .insert_chunk("doc", "persisted text", &[1.0, 0.0])
                .expect("insert");
        }
        let reopened = SqliteVectorStore::open_file(&path, 2).expect("reopen store");
        assert_eq!(reopened.count().expect("count"), 1);
        let hits = reopened.search(&[1.0, 0.0], 1).expect("search");
        assert_eq!(hits[0].chunk.text, "persisted text");
        drop(reopened);
        let _ = std::fs::remove_file(&path);
    }
}
