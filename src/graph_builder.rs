//! Document tree graph: `Document â†’ Chapter â†’ Section â†’ Chunk` for
//! organized PDFs, flat `Document â†’ Chunk` otherwise. The SQLite
//! `graph_nodes` table is the source of truth used for deterministic
//! traversal; with the `graph-store` feature the same tree is mirrored
//! into Grafeo (GQL) for graph queries.

use crate::ingestion::TextChunk;
use crate::persistence::GraphNodeRecord;

#[derive(Clone, Debug, PartialEq)]
pub struct TreeNode {
    pub kind: String,
    pub title: String,
    /// Index into the flat records list for the parent, when nested.
    pub parent_index: Option<usize>,
    pub chunk_rowid: Option<i64>,
}

/// Builds flat tree records from chunks (with their heading paths) and the
/// rowids they were stored under, in insertion order.
pub fn build_tree_records(
    document_title: &str,
    chunks: &[TextChunk],
    chunk_rowids: &[i64],
) -> Vec<GraphNodeRecord> {
    let mut records = vec![GraphNodeRecord {
        id: 0,
        parent_id: None,
        kind: "Document".to_string(),
        title: document_title.to_string(),
        chunk_rowid: None,
        depth: 0,
    }];
    // heading path -> record index, per depth
    let mut heading_index: Vec<(usize, String, usize)> = Vec::new();

    for (chunk, rowid) in chunks.iter().zip(chunk_rowids.iter()) {
        let mut parent_index = 0_usize;
        for (depth, heading) in chunk.heading_path.iter().enumerate() {
            if heading.is_empty() {
                continue;
            }
            let found = heading_index
                .iter()
                .find(|(d, title, _)| *d == depth && title == heading)
                .map(|(_, _, index)| *index);
            parent_index = match found {
                Some(index) => index,
                None => {
                    let kind = match depth {
                        0 => "Chapter",
                        1 => "Section",
                        _ => "Subsection",
                    };
                    records.push(GraphNodeRecord {
                        id: 0,
                        parent_id: Some(parent_index as i64),
                        kind: kind.to_string(),
                        title: heading.clone(),
                        chunk_rowid: None,
                        depth: (depth + 1) as i64,
                    });
                    let index = records.len() - 1;
                    heading_index.push((depth, heading.clone(), index));
                    index
                }
            };
        }
        records.push(GraphNodeRecord {
            id: 0,
            parent_id: Some(parent_index as i64),
            kind: "Chunk".to_string(),
            title: chunk
                .text
                .split_whitespace()
                .take(6)
                .collect::<Vec<_>>()
                .join(" "),
            chunk_rowid: Some(*rowid),
            depth: (chunk.heading_path.iter().filter(|h| !h.is_empty()).count() + 1) as i64,
        });
    }
    records
}

/// Deterministic graph retrieval: find heading nodes whose title shares
/// tokens with the question, then collect the chunk rowids in their
/// subtrees (best title match first). Returns empty for flat documents.
pub fn traverse_for_question(
    nodes: &[GraphNodeRecord],
    question: &str,
    max_chunks: usize,
) -> Vec<i64> {
    let question_tokens: Vec<String> = tokenize(question);
    if question_tokens.is_empty() || nodes.is_empty() {
        return Vec::new();
    }
    let mut scored: Vec<(usize, String)> = Vec::new();
    for (index, node) in nodes.iter().enumerate() {
        if node.kind == "Chunk" || node.kind == "Document" {
            continue;
        }
        let title_tokens = tokenize(&node.title);
        let overlap = title_tokens
            .iter()
            .filter(|token| question_tokens.contains(token))
            .count();
        if overlap > 0 {
            scored.push((overlap, node.title.clone()));
            let _ = index;
        }
    }
    scored.sort_by_key(|entry| std::cmp::Reverse(entry.0));

    let mut children: std::collections::HashMap<i64, Vec<usize>> = std::collections::HashMap::new();
    for (index, node) in nodes.iter().enumerate() {
        if let Some(parent) = node.parent_id {
            children.entry(parent).or_default().push(index);
        }
    }
    let mut result: Vec<i64> = Vec::new();
    for (_, title) in scored {
        let Some(root) = nodes
            .iter()
            .position(|node| node.title == title && node.kind != "Chunk")
        else {
            continue;
        };
        // Iterative DFS so deep heading trees cannot overflow the stack.
        let mut stack = vec![root];
        while let Some(index) = stack.pop() {
            if result.len() >= max_chunks {
                break;
            }
            if nodes[index].kind == "Chunk" {
                if let Some(rowid) = nodes[index].chunk_rowid {
                    result.push(rowid);
                }
                continue;
            }
            if let Some(kids) = children.get(&nodes[index].id) {
                for kid in kids.iter().rev() {
                    stack.push(*kid);
                }
            }
        }
        if result.len() >= max_chunks {
            break;
        }
    }
    result.truncate(max_chunks);
    result
}

fn tokenize(text: &str) -> Vec<String> {
    text.split(|character: char| !character.is_alphanumeric())
        .filter(|token| token.len() > 2)
        .map(|token| token.to_lowercase())
        .collect()
}

/// Mirrors the tree into Grafeo with GQL INSERT/MATCH statements. Only
/// compiled with the `graph-store` feature; errors are returned to the
/// caller, which logs them and keeps the SQLite tree as source of truth.
#[cfg(feature = "graph-store")]
pub fn mirror_into_grafeo(
    database_path: &std::path::Path,
    nodes: &[GraphNodeRecord],
) -> Result<(), String> {
    let database = grafeo::GrafeoDB::open(database_path).map_err(|error| error.to_string())?;
    let session = database.session();
    let escape = |text: &str| text.replace('\\', "\\\\").replace('\'', "\\'");
    for (index, node) in nodes.iter().enumerate() {
        let uid = index + 1;
        if let Some(parent_position) = nodes.iter().position(|candidate| {
            candidate.id == node.parent_id.unwrap_or(-1) && node.parent_id.is_some()
        }) {
            let _ = parent_position;
        }
        let insert = if node.parent_id.is_none() {
            format!(
                "INSERT (:{kind} {{uid: {uid}, title: '{title}'}})",
                kind = node.kind,
                title = escape(&node.title)
            )
        } else {
            // parent_id holds the database id after a SQLite save; freshly
            // built records hold the positional index. The mirror is only
            // fed positional records, so uid = parent index + 1.
            let parent_uid = node.parent_id.unwrap_or(0) as usize + 1;
            format!(
                "MATCH (p:{pkind} {{uid: {parent_uid}}}) INSERT (p)-[:CONTAINS]->(:{kind} {{uid: {uid}, title: '{title}'}})",
                pkind = nodes
                    .get(node.parent_id.unwrap_or(0) as usize)
                    .map(|parent| parent.kind.as_str())
                    .unwrap_or("Document"),
                kind = node.kind,
                title = escape(&node.title)
            )
        };
        session
            .execute(&insert)
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingestion::TextChunk;

    fn chunk(text: &str, path: &[&str]) -> TextChunk {
        TextChunk {
            text: text.to_string(),
            heading_path: path.iter().map(|part| part.to_string()).collect(),
        }
    }

    #[test]
    fn organized_document_builds_a_chapter_section_chunk_tree() {
        let chunks = vec![
            chunk("intro text", &["Chapter 1", "Section 1"]),
            chunk("more intro", &["Chapter 1", "Section 1"]),
            chunk("other topic", &["Chapter 2"]),
        ];
        let records = build_tree_records("paper", &chunks, &[10, 11, 12]);
        let kinds: Vec<&str> = records.iter().map(|node| node.kind.as_str()).collect();
        assert_eq!(
            kinds,
            ["Document", "Chapter", "Section", "Chunk", "Chunk", "Chapter", "Chunk"]
        );
        assert_eq!(records[3].chunk_rowid, Some(10));
        // Freshly built records reference parents by position (0-based).
        assert_eq!(records[6].parent_id, Some(5));
    }

    #[test]
    fn unorganized_document_stays_flat() {
        let chunks = vec![chunk("plain text", &[]), chunk("more", &[])];
        let records = build_tree_records("notes", &chunks, &[1, 2]);
        assert!(records.iter().all(|node| node.kind == "Document" || node.kind == "Chunk"));
        assert_eq!(records.len(), 3);
    }

    #[cfg(feature = "graph-store")]
    #[test]
    fn grafeo_mirror_accepts_the_tree_gql() {
        let chunks = vec![
            chunk("intro text", &["Chapter 1", "Section 1"]),
            chunk("other topic", &["Chapter 2"]),
        ];
        let records = build_tree_records("paper's", &chunks, &[10, 12]);
        let path = std::env::temp_dir().join(format!(
            "bookrag-grafeo-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        mirror_into_grafeo(&path, &records).expect("grafeo mirror");
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn traversal_finds_chunks_under_matching_headings() {
        let chunks = vec![
            chunk("intro text", &["Chapter 1", "Section 1"]),
            chunk("other topic", &["Chapter 2"]),
        ];
        let mut records = build_tree_records("paper", &chunks, &[10, 12]);
        for (index, record) in records.iter_mut().enumerate() {
            record.id = index as i64;
        }
        let hits = traverse_for_question(&records, "what does section 1 explain?", 5);
        assert_eq!(hits, vec![10]);
        assert!(traverse_for_question(&records, "unrelated words here", 5).is_empty());
    }
}
