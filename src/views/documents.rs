use dioxus::prelude::*;

const DOCUMENTS_CSS: Asset = asset!("/assets/styling/main.css");

/// Global documents across all conversations, with live indexing progress
/// polled from SQLite and per-document delete (DB cascade + file unlink).
#[component]
pub fn Documents() -> Element {
    let documents = use_signal(Vec::<crate::persistence::StoredDocument>::new);
    let database_path = use_signal(String::new);
    let status = use_signal(String::new);
    let mut reload_counter = use_signal(|| 0_i64);
    let navigator = use_navigator();

    {
        let mut documents = documents;
        let mut database_path = database_path;
        use_effect(move || {
            let _reload_tick = reload_counter();
            spawn(async move {
                if database_path().is_empty() {
                    let resolved = document::eval(
                        "return window.BookRagAndroid ? window.BookRagAndroid.databasePath() : '';",
                    )
                    .join::<String>()
                    .await
                    .unwrap_or_default();
                    if resolved.trim().is_empty() {
                        return;
                    }
                    database_path.set(resolved);
                }
                let path = database_path();
                #[cfg(feature = "sqlite-store")]
                if let Some(broker) = crate::broker::broker_for_path(&path) {
                    loop {
                        let path_clone = path.clone();
                        let joined = broker
                            .handle()
                            .spawn_blocking(move || {
                                crate::persistence::BookRagDatabase::open(&path_clone)
                                    .and_then(|database| database.list_documents())
                            })
                            .await;
                        let fetched = match joined {
                            Ok(Ok(rows)) => rows,
                            Ok(Err(error)) => {
                                eprintln!("Documents: could not list documents: {error}");
                                Vec::new()
                            }
                            Err(join_error) => {
                                eprintln!("Documents: list task failed: {join_error}");
                                Vec::new()
                            }
                        };
                        let has_pending = fetched.iter().any(|document| {
                            document.status == "indexing" || document.status == "imported"
                        });
                        documents.set(fetched);
                        if !has_pending {
                            break;
                        }
                        let _ = broker
                            .handle()
                            .spawn_blocking(|| {
                                std::thread::sleep(std::time::Duration::from_millis(500))
                            })
                            .await;
                    }
                }
            });
        });
    }

    rsx! {
        document::Link { rel: "stylesheet", href: DOCUMENTS_CSS }
        main { class: "sessions-page",
            div { class: "sessions-content",
                p { class: "page-kicker", "Library" }
                header { class: "welcome-row",
                    div {
                        p { class: "welcome-eyebrow", "All conversations" }
                        h1 { "Documents" }
                    }
                    button {
                        class: "see-all",
                        r#type: "button",
                        onclick: move |_| {
                            let _ = navigator.push(crate::Route::Home {});
                        },
                        "Back"
                    }
                }
                button {
                    class: "primary-action",
                    r#type: "button",
                    onclick: move |_| {
                        let path = database_path();
                        let mut status = status;
                        let mut reload_counter = reload_counter;
                        spawn(async move {
                            status.set("Choose a PDF to import...".to_string());
                            let script = r#"
                                if (!window.BookRagAndroid) {
                                    return { error: "PDF import is unavailable on this platform." };
                                }
                                return await new Promise((resolve) => {
                                    window.__bookragPdfImportFinished = (result) => {
                                        delete window.__bookragPdfImportFinished;
                                        resolve(result);
                                    };
                                    window.BookRagAndroid.choosePdf();
                                });
                            "#;
                            let result = match document::eval(script).join::<serde_json::Value>().await {
                                Ok(result) => result,
                                Err(error) => {
                                    status.set(format!("PDF import failed: {error}"));
                                    return;
                                }
                            };
                            if result.get("cancelled").and_then(serde_json::Value::as_bool).unwrap_or(false) {
                                status.set("PDF import cancelled.".to_string());
                                return;
                            }
                            let (Some(pdf_path), Some(name)) = (
                                result.get("path").and_then(serde_json::Value::as_str),
                                result.get("name").and_then(serde_json::Value::as_str),
                            ) else {
                                let error = result.get("error").and_then(serde_json::Value::as_str).unwrap_or("PDF import failed.").to_string();
                                status.set(error);
                                return;
                            };
                            let name = name.to_string();
                            let extension = result.get("ext").and_then(serde_json::Value::as_str).unwrap_or("pdf").to_string();
                            let pdf_path = pdf_path.to_string();
                            status.set(format!("{name}: indexing in the background..."));
                            #[cfg(feature = "sqlite-store")]
                            if let Some(broker) = crate::broker::broker_for_path(&path) {
                                let db_path = path.clone();
                                let name_for_db = name.clone();
                                broker.handle().spawn_blocking(move || {
                                    if let Ok(database) = crate::persistence::BookRagDatabase::open(&db_path) {
                                        if let Ok(document_id) = database.register_document(&name_for_db, &extension, &pdf_path) {
                                            broker.ingest_document(document_id, std::path::PathBuf::from(&pdf_path));
                                        }
                                    }
                                });
                            }
                            reload_counter.set(reload_counter() + 1);
                        });
                    },
                    "Import PDF"
                }
                if !status().is_empty() {
                    p { class: "model-import-status", role: "status", "{status}" }
                }
                div { class: "session-list",
                    for document in documents().into_iter() {
                        DocumentCard {
                            key: "{document.id}",
                            document: document.clone(),
                            database_path: database_path(),
                            on_deleted: move |_| reload_counter.set(reload_counter() + 1),
                        }
                    }
                    if documents().is_empty() {
                        p { class: "empty-state", "No documents yet. Import a PDF to index it for questions." }
                    }
                }
            }
        }
    }
}

#[component]
fn DocumentCard(
    document: crate::persistence::StoredDocument,
    database_path: String,
    on_deleted: EventHandler<()>,
) -> Element {
    let percent = if document.chunks_total > 0 {
        (document.chunks_done * 100 / document.chunks_total).clamp(0, 100)
    } else if document.stage == "indexed" {
        100
    } else {
        0
    };
    let size_mb = document.size_bytes as f64 / 1_048_576.0;
    let stage_label = document.stage.as_str();
    rsx! {
        article { class: "session-card document-card",
            div { class: "session-card-copy",
                h3 { "{document.name}" }
                p { ".{document.extension} · {size_mb:.1} MB · {stage_label} · {document.chunks_done}/{document.chunks_total} chunks" }
                if document.status.starts_with("failed") {
                    p { class: "inference-error", "{document.status}" }
                }
                div { class: "document-progress", aria_hidden: "true",
                    div {
                        class: "document-progress-fill",
                        style: format!("width: {}%;", percent),
                    }
                }
            }
            button {
                class: "source-cancel",
                r#type: "button",
                onclick: move |_| {
                    let path = database_path.clone();
                    let document_id = document.id;
                    let on_deleted = on_deleted;
                    spawn(async move {
                        #[cfg(feature = "sqlite-store")]
                        if let Some(broker) = crate::broker::broker_for_path(&path) {
                            let db_path = path.clone();
                            let joined = broker
                                .handle()
                                .spawn_blocking(move || {
                                    let database = crate::persistence::BookRagDatabase::open(&db_path)?;
                                    let file_path = database.delete_document_cascade(document_id)?;
                                    if let Some(file_path) = &file_path {
                                        let _ = std::fs::remove_file(file_path);
                                    }
                                    Ok::<(), String>(())
                                })
                                .await;
                            if let Err(error) = joined {
                                eprintln!("Document delete task failed: {error}");
                            }
                        }
                        on_deleted.call(());
                    });
                },
                "Delete"
            }
        }
    }
}
