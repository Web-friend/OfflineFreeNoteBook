use dioxus::prelude::*;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};

use crate::inference::{self, ConversationMessage, InferenceUpdate};

const CHAT_SESSION_CSS: Asset = asset!("/assets/styling/chat-session.css");

#[derive(Deserialize, Serialize)]
struct SavedSession {
    title: String,
    sources: Vec<String>,
    questions: Vec<String>,
    #[serde(default)]
    answers: Vec<String>,
}

#[derive(Clone, Copy, PartialEq)]
enum WorkspaceTab {
    Resources,
    Chat,
    Media,
}

pub const SYSTEM_PROMPT: &str =
    "You are a helpful assistant running offline on the user's device. Answer clearly and accurately.";

/// Builds the message list sent to the model: system prompt, every earlier
/// question that received an answer, then the current question.
pub fn build_conversation_messages(
    questions: &[String],
    answers: &[String],
    current_question: &str,
) -> Vec<ConversationMessage> {
    let mut messages = vec![ConversationMessage::new("system", SYSTEM_PROMPT)];
    for (previous_question, previous_answer) in questions.iter().zip(answers.iter()) {
        if !previous_answer.is_empty() {
            messages.push(ConversationMessage::new("user", previous_question.clone()));
            messages.push(ConversationMessage::new(
                "assistant",
                previous_answer.clone(),
            ));
        }
    }
    messages.push(ConversationMessage::new("user", current_question.to_string()));
    messages
}

fn import_model(
    mut model_path: Signal<Option<String>>,
    mut model_status: Signal<String>,
    mut is_importing_model: Signal<bool>,
) {
    if is_importing_model() {
        return;
    }

    is_importing_model.set(true);
    model_status.set("Choose the Qwen GGUF from Android storage.".to_string());

    spawn(async move {
        let script = r#"
            if (!window.BookRagAndroid) {
                return { error: "Android model import is unavailable." };
            }
            return await new Promise((resolve) => {
                window.__bookragModelImportFinished = (result) => {
                    delete window.__bookragModelImportFinished;
                    delete window.__bookragModelImportProgress;
                    resolve(result);
                };
                window.__bookragModelImportProgress = (percent) => {
                    const status = document.getElementById("model-import-progress");
                    if (status) status.textContent = `Copying model: ${percent}%`;
                };
                window.BookRagAndroid.chooseModel();
            });
        "#;

        match document::eval(script).join::<serde_json::Value>().await {
            Ok(result) => {
                if let Some(path) = result.get("path").and_then(serde_json::Value::as_str) {
                    model_path.set(Some(path.to_string()));
                    model_status.set(
                        result
                            .get("warning")
                            .and_then(serde_json::Value::as_str)
                            .map_or_else(
                                || {
                                    "Qwen model imported. It will load on the first question."
                                        .to_string()
                                },
                                str::to_string,
                            ),
                    );
                } else if result
                    .get("cancelled")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false)
                {
                    model_status.set("Model import was cancelled.".to_string());
                } else {
                    let error = result
                        .get("error")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("Model import failed.")
                        .to_string();
                    eprintln!("Could not import the local model: {error}");
                    model_status.set(error);
                }
            }
            Err(error) => {
                eprintln!("Could not finish the model import request: {error}");
                model_status.set("Could not import the model from Android storage.".to_string());
            }
        }

        is_importing_model.set(false);
    });
}

fn download_model(
    mut model_path: Signal<Option<String>>,
    mut model_status: Signal<String>,
    mut is_downloading_model: Signal<bool>,
) {
    if is_downloading_model() {
        return;
    }

    is_downloading_model.set(true);
    model_status.set("Downloading the Qwen model into app storage...".to_string());

    spawn(async move {
        let script = r#"
            if (!window.BookRagAndroid) {
                return { error: "Android model download is unavailable." };
            }
            return await new Promise((resolve) => {
                window.__bookragModelImportFinished = (result) => {
                    delete window.__bookragModelImportFinished;
                    delete window.__bookragModelImportProgress;
                    resolve(result);
                };
                window.__bookragModelImportProgress = (percent) => {
                    const status = document.getElementById("model-import-progress");
                    if (status) status.textContent = `Downloading model: ${percent}%`;
                };
                window.BookRagAndroid.downloadModel();
            });
        "#;

        match document::eval(script).join::<serde_json::Value>().await {
            Ok(result) => {
                if let Some(path) = result.get("path").and_then(serde_json::Value::as_str) {
                    model_path.set(Some(path.to_string()));
                    model_status.set(
                        result
                            .get("warning")
                            .and_then(serde_json::Value::as_str)
                            .map_or_else(
                                || "Qwen model downloaded and verified.".to_string(),
                                str::to_string,
                            ),
                    );
                } else if result
                    .get("cancelled")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false)
                {
                    model_status.set(
                        "Download cancelled. Tap Download again to resume.".to_string(),
                    );
                } else {
                    let error = result
                        .get("error")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("Model download failed.")
                        .to_string();
                    eprintln!("Could not download the local model: {error}");
                    model_status.set(error);
                }
            }
            Err(error) => {
                eprintln!("Could not finish the model download request: {error}");
                model_status.set("Could not download the model. Check the connection and retry.".to_string());
            }
        }

        is_downloading_model.set(false);
    });
}

/// The conversation created lazily by ChatMode (route id 0) for this app
/// run. A cold restart clears process statics, so ChatMode starts anew on
/// every launch while re-taps within a run return to the same session.
static COLD_CONVERSATION: std::sync::OnceLock<std::sync::Mutex<Option<i64>>> =
    std::sync::OnceLock::new();

/// Process-wide broker keyed by database path. Building it can fail
/// (e.g. no threads available); callers then fall back to direct inference.
#[cfg(feature = "sqlite-store")]
fn broker_for(database_path: &str) -> Option<std::sync::Arc<crate::broker::Broker>> {
    crate::broker::broker_for_path(database_path)
}

#[cfg(not(feature = "sqlite-store"))]
fn broker_for(_database_path: &str) -> Option<()> {
    None
}

fn import_pdf(
    mut sources: Signal<Vec<String>>,
    mut pdf_status: Signal<String>,
    database_path_signal: Signal<String>,
) {
    let database_path = database_path_signal();
    spawn(async move {
        pdf_status.set("Choose a PDF to import...".to_string());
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
                pdf_status.set(format!("PDF import failed: {error}"));
                return;
            }
        };
        if result
            .get("cancelled")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
        {
            pdf_status.set("PDF import cancelled.".to_string());
            return;
        }
        let (Some(path), Some(name)) = (
            result.get("path").and_then(serde_json::Value::as_str),
            result.get("name").and_then(serde_json::Value::as_str),
        ) else {
            let error = result
                .get("error")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("PDF import failed.")
                .to_string();
            pdf_status.set(error);
            return;
        };
        let name = name.to_string();
        let extension = result
            .get("ext")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("pdf")
            .to_string();
        let path_string = path.to_string();
        sources.write().push(name.clone());
        pdf_status.set(format!("{name}: indexing in the background..."));
        #[cfg(feature = "sqlite-store")]
        {
            if let Some(broker) = broker_for(&database_path) {
                let name_for_db = name.clone();
                let path_for_db = path_string.clone();
                broker.handle().spawn_blocking(move || {
                    match crate::persistence::BookRagDatabase::open(&database_path) {
                        Ok(database) => match database.register_document(
                            &name_for_db,
                            &extension,
                            &path_for_db,
                        ) {
                            Ok(document_id) => {
                                broker.ingest_document(
                                    document_id,
                                    std::path::PathBuf::from(&path_for_db),
                                );
                            }
                            Err(error) => eprintln!("Could not save the document: {error}"),
                        },
                        Err(error) => {
                            eprintln!("Local database unavailable: {error}")
                        }
                    }
                });
            }
        }
    });
}

fn cancel_model_download() {
    spawn(async move {
        let _ = document::eval("window.BookRagAndroid?.cancelModelDownload(); return true;")
            .join::<bool>()
            .await;
    });
}

#[component]
pub fn ChatSession(id: i32) -> Element {
    let initial_title = match id {
        0 => "Untitled session",
        1 => "Spring Boot",
        2 => "Linear Algebra",
        3 => "Kotlin",
        _ => "Notebook",
    };
    let mut session_title = use_signal(|| initial_title.to_string());
    let mut active_tab = use_signal(|| WorkspaceTab::Chat);
    let mut draft = use_signal(String::new);
    let mut questions = use_signal(Vec::<String>::new);
    let mut answers = use_signal(Vec::<String>::new);
    let mut sources = use_signal(Vec::<String>::new);
    let mut source_draft = use_signal(String::new);
    let mut show_source_form = use_signal(|| false);
    let is_loading = use_signal(|| true);
    let model_path = use_signal(|| None::<String>);
    let model_status = use_signal(|| "Checking for the local model...".to_string());
    let is_importing_model = use_signal(|| false);
    let is_downloading_model = use_signal(|| false);
    let mut is_generating = use_signal(|| false);
    let mut inference_error = use_signal(|| None::<String>);
    let database_path = use_signal(|| "bookrag.db".to_string());
    let db_conversation_id = use_signal(|| None::<i64>);
    let pdf_status = use_signal(String::new);
    let mut context_counts = use_signal(Vec::<usize>::new);
    let mut generation_cancel =
        use_signal(|| std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)));
    let storage_ready = use_signal(|| false);
    let storage_status = use_signal(|| "Loading this session...".to_string());
    let storage_key = format!("bookrag.session.{id}");

    let load_key = storage_key.clone();
    // Resolve the on-device SQLite path from the Android bridge and make
    // sure this route has a conversation row. Any failure leaves the
    // localStorage session behavior below fully intact (fail-safe).
    {
        let route_id = id;
        let route_title = initial_title.to_string();
        let mut database_path = database_path;
        let mut db_conversation_id = db_conversation_id;
        let mut hydrate_questions = questions;
        let mut hydrate_answers = answers;
        let mut hydrate_title = session_title;
        use_effect(move || {
            let route_title = route_title.clone();
            spawn(async move {
                let resolved = document::eval(
                    "return window.BookRagAndroid ? window.BookRagAndroid.databasePath() : '';",
                )
                .join::<String>()
                .await
                .unwrap_or_default();
                let path = if resolved.trim().is_empty() {
                    "bookrag.db".to_string()
                } else {
                    resolved
                };
                database_path.set(path.clone());
                #[cfg(feature = "sqlite-store")]
                {
                    let meta_key = format!("conv_for_route_{route_id}");
                    let title = route_title.clone();
                    if let Some(broker) = broker_for(&path) {
                        let meta_key_clone = meta_key.clone();
                        let joined = broker
                            .handle()
                            .spawn_blocking(move || {
                                let database =
                                    match crate::persistence::BookRagDatabase::open(&path) {
                                        Ok(database) => database,
                                        Err(error) => {
                                            eprintln!("Database unavailable (continuing without it): {error}");
                                            return None;
                                        }
                                    };
                                let route_id_i64 = i64::from(route_id);
                                let resolved_id: Option<i64> = if route_id == 0 {
                                    // ChatMode: one fresh conversation per
                                    // cold app start (process-static), reused
                                    // for later taps within the same run.
                                    let slot = COLD_CONVERSATION
                                        .get_or_init(|| std::sync::Mutex::new(None));
                                    let mut cached = slot.lock().ok()?;
                                    match *cached {
                                        Some(conversation_id) => Some(conversation_id),
                                        None => match database.create_conversation("New session") {
                                            Ok(conversation_id) => {
                                                *cached = Some(conversation_id);
                                                Some(conversation_id)
                                            }
                                            Err(error) => {
                                                eprintln!("Could not create conversation: {error}");
                                                None
                                            }
                                        },
                                    }
                                } else if database
                                    .list_conversations()
                                    .map(|rows| rows.iter().any(|row| row.id == route_id_i64))
                                    .unwrap_or(false)
                                {
                                    Some(route_id_i64)
                                } else {
                                    let existing = database
                                        .get_meta(&meta_key_clone)
                                        .ok()
                                        .flatten()
                                        .and_then(|value| value.parse::<i64>().ok());
                                    match existing {
                                        Some(conversation_id) => Some(conversation_id),
                                        None => match database.create_conversation(&title) {
                                            Ok(conversation_id) => {
                                                let _ = database.set_meta(
                                                    &meta_key_clone,
                                                    &conversation_id.to_string(),
                                                );
                                                Some(conversation_id)
                                            }
                                            Err(error) => {
                                                eprintln!("Could not create conversation row: {error}");
                                                None
                                            }
                                        },
                                    }
                                };
                                let conversation_id = resolved_id?;
                                let db_title = database
                                    .list_conversations()
                                    .ok()
                                    .and_then(|rows| {
                                        rows.into_iter()
                                            .find(|row| row.id == conversation_id)
                                            .map(|row| row.title)
                                    })
                                    .unwrap_or_default();
                                let messages = database
                                    .list_messages(conversation_id)
                                    .unwrap_or_default()
                                    .into_iter()
                                    .map(|message| (message.message_type, message.content))
                                    .collect::<Vec<_>>();
                                Some((conversation_id, db_title, messages))
                            })
                            .await;
                        if let Ok(Some((conversation_id, db_title, messages))) = joined {
                            db_conversation_id.set(Some(conversation_id));
                            if hydrate_questions().is_empty() && !messages.is_empty() {
                                let mut hydrated_questions = Vec::new();
                                let mut hydrated_answers = Vec::new();
                                for (message_type, content) in &messages {
                                    if message_type == "HumanMessage" {
                                        hydrated_questions.push(content.clone());
                                    } else {
                                        hydrated_answers.push(content.clone());
                                    }
                                }
                                hydrate_questions.set(hydrated_questions);
                                hydrate_answers.set(hydrated_answers);
                            }
                            if !db_title.is_empty() {
                                hydrate_title.set(db_title);
                            }
                        }
                    }
                }
            });
        });
    }
    use_effect(move || {
        let key = load_key.clone();
        let mut session_title = session_title;
        let mut questions = questions;
        let mut answers = answers;
        let mut sources = sources;
        let mut is_loading = is_loading;
        let mut storage_ready = storage_ready;
        let mut storage_status = storage_status;

        spawn(async move {
            let key_literal = match serde_json::to_string(&key) {
                Ok(key_literal) => key_literal,
                Err(error) => {
                    eprintln!("Could not encode the local session key: {error}");
                    storage_status.set("Session storage is unavailable".to_string());
                    is_loading.set(false);
                    return;
                }
            };
            let script = format!("return localStorage.getItem({key_literal});");

            let can_save = match document::eval(&script).join::<Option<String>>().await {
                Ok(Some(serialized)) => match serde_json::from_str::<SavedSession>(&serialized) {
                    Ok(saved) => {
                        session_title.set(saved.title);
                        questions.set(saved.questions);
                        let mut saved_answers = saved.answers;
                        saved_answers.truncate(questions().len());
                        saved_answers.resize(questions().len(), String::new());
                        answers.set(saved_answers);
                        sources.set(saved.sources);
                        storage_status.set("Session restored from this device".to_string());
                        true
                    }

                    Err(error) => {
                        eprintln!("Could not read saved session {key}: {error}");
                        storage_status.set("Saved session could not be read".to_string());
                        false
                    }
                },
                Ok(None) => {
                    storage_status.set("Ready to save on this device".to_string());
                    true
                }
                Err(error) => {
                    eprintln!("Could not load saved session {key}: {error}");
                    storage_status.set("Could not load this session from the device".to_string());
                    false
                }
            };

            storage_ready.set(can_save);
            is_loading.set(false);
        });
    });

    let save_key = storage_key;
    use_effect(move || {
        if !storage_ready() {
            return;
        }

        let key = save_key.clone();
        let saved = SavedSession {
            title: session_title(),
            sources: sources(),
            questions: questions(),
            answers: answers(),
        };
        let mut storage_status = storage_status;
        let title_for_db = saved.title.clone();
        let conversation_db_id_for_title = db_conversation_id();
        let database_path_for_title = database_path();

        spawn(async move {
            #[cfg(feature = "sqlite-store")]
            if let Some(conversation_id) = conversation_db_id_for_title {
                if let Some(broker) = broker_for(&database_path_for_title) {
                    let db_path = database_path_for_title.clone();
                    let title = title_for_db.clone();
                    broker.handle().spawn_blocking(move || {
                        if let Ok(database) = crate::persistence::BookRagDatabase::open(&db_path) {
                            if let Err(error) = database.update_conversation_title(conversation_id, &title) {
                                eprintln!("Could not persist the conversation title: {error}");
                            }
                        }
                    });
                }
            }
            let key_literal = match serde_json::to_string(&key) {
                Ok(key_literal) => key_literal,
                Err(error) => {
                    eprintln!("Could not encode the local session key: {error}");
                    storage_status.set("Session could not be saved on this device".to_string());
                    return;
                }
            };
            let serialized = match serde_json::to_string(&saved) {
                Ok(serialized) => serialized,
                Err(error) => {
                    eprintln!("Could not serialize session {key}: {error}");
                    storage_status.set("Session could not be saved on this device".to_string());
                    return;
                }
            };
            let value_literal = match serde_json::to_string(&serialized) {
                Ok(value_literal) => value_literal,
                Err(error) => {
                    eprintln!("Could not encode session {key}: {error}");
                    storage_status.set("Session could not be saved on this device".to_string());
                    return;
                }
            };
            let script =
                format!("localStorage.setItem({key_literal}, {value_literal}); return true;");

            match document::eval(&script).join::<bool>().await {
                Ok(true) => storage_status.set("Saved on this device".to_string()),
                Ok(false) => {
                    eprintln!("Device storage did not confirm saving session {key}");
                    storage_status.set("Session could not be saved on this device".to_string());
                }
                Err(error) => {
                    eprintln!("Could not save session {key}: {error}");
                    storage_status.set("Session could not be saved on this device".to_string());
                }
            }
        });
    });

    use_effect(move || {
        let mut model_path = model_path;
        let mut model_status = model_status;

        spawn(async move {
            let script =
                "return window.BookRagAndroid ? window.BookRagAndroid.currentModelPath() : null;";
            match document::eval(script).join::<Option<String>>().await {
                Ok(Some(path)) if !path.trim().is_empty() => {
                    model_path.set(Some(path));
                    model_status.set("Local Qwen model is ready.".to_string());
                }
                Ok(_) => {
                    model_path.set(None);
                    model_status
                        .set("Import the Qwen GGUF to this device to start chatting.".to_string());
                }
                Err(error) => {
                    eprintln!("Could not check the local model: {error}");
                    model_path.set(None);
                    model_status.set("Could not access Android model storage.".to_string());
                }
            }
        });
    });

    rsx! {
        document::Link { rel: "stylesheet", href: CHAT_SESSION_CSS }

        main { class: "chat-session-page",
            div { class: "notebook-shell",
                header { class: "notebook-header",
                    Link {
                        class: "notebook-back",
                        to: crate::Route::Home {},
                        aria_label: "Back to sessions",
                        svg {
                            view_box: "0 0 24 24",
                            fill: "none",
                            stroke: "currentColor",
                            stroke_width: "1.8",
                            stroke_linecap: "round",
                            stroke_linejoin: "round",
                            path { d: "m15 18-6-6 6-6" }
                        }
                    }
                    div { class: "notebook-heading",
                        span { class: "notebook-eyebrow", "NOTEBOOK" }
                        input {
                            class: "notebook-title-input",
                            r#type: "text",
                            aria_label: "Session title",
                            disabled: is_loading(),
                            value: session_title,
                            oninput: move |event| session_title.set(event.value()),
                        }
                    }
                    span { class: "source-count",
                        svg {
                            view_box: "0 0 24 24",
                            fill: "none",
                            stroke: "currentColor",
                            stroke_width: "1.7",
                            stroke_linecap: "round",
                            stroke_linejoin: "round",
                            path { d: "M6 3.75h8l4 4v12.5H6z" }
                            path { d: "M14 3.75v4h4M9 13h6M9 16.5h6" }
                        }
                        "{sources().len()} sources"
                    }
                }

                nav { class: "workspace-tabs", aria_label: "Notebook sections",
                    button {
                        r#type: "button",
                        class: if active_tab() == WorkspaceTab::Resources { "workspace-tab workspace-tab-active" } else { "workspace-tab" },
                        aria_pressed: active_tab() == WorkspaceTab::Resources,
                        onclick: move |_| active_tab.set(WorkspaceTab::Resources),
                        svg {
                            view_box: "0 0 24 24",
                            fill: "none",
                            stroke: "currentColor",
                            stroke_width: "1.7",
                            stroke_linecap: "round",
                            stroke_linejoin: "round",
                            path { d: "M5.5 4.5h13v15h-13z" }
                            path { d: "M9 8h6M9 11.5h6M9 15h4" }
                        }
                        "Resources"
                    }
                    button {
                        r#type: "button",
                        class: if active_tab() == WorkspaceTab::Chat { "workspace-tab workspace-tab-active" } else { "workspace-tab" },
                        aria_pressed: active_tab() == WorkspaceTab::Chat,
                        onclick: move |_| active_tab.set(WorkspaceTab::Chat),
                        svg {
                            view_box: "0 0 24 24",
                            fill: "none",
                            stroke: "currentColor",
                            stroke_width: "1.7",
                            stroke_linecap: "round",
                            stroke_linejoin: "round",
                            path { d: "M20 11.5a7.5 7.5 0 0 1-7.5 7.5H7l-3 2v-6a7.5 7.5 0 1 1 16-3.5Z" }
                        }
                        "Chat"
                    }
                    button {
                        r#type: "button",
                        class: if active_tab() == WorkspaceTab::Media { "workspace-tab workspace-tab-active" } else { "workspace-tab" },
                        aria_pressed: active_tab() == WorkspaceTab::Media,
                        onclick: move |_| active_tab.set(WorkspaceTab::Media),
                        svg {
                            view_box: "0 0 24 24",
                            fill: "none",
                            stroke: "currentColor",
                            stroke_width: "1.7",
                            stroke_linecap: "round",
                            stroke_linejoin: "round",
                            rect { x: "3.5", y: "5", width: "17", height: "14", rx: "3" }
                            path { d: "m10 9 5 3-5 3z" }
                        }
                        "Media"
                    }
                }

                section { class: "workspace-panel",
                    if active_tab() == WorkspaceTab::Chat {
                        div { class: "chat-panel",
                            div { class: "conversation-scroll",
                                div { class: "conversation-content",
                                    if model_path().is_none() {
                                        div { class: "model-setup-card",
                                            span { class: "empty-kicker", "OFFLINE MODEL" }
                                            h2 { "Add Qwen to this device." }
                                            p { "Copy the Qwen2.5-VL 3B Q4_K_M GGUF (about 1.93 GB) to this device first, then import it from Android storage. It stays in app storage after import." }
                                            button {
                                                r#type: "button",
                                                class: "model-import-button",
                                                disabled: is_importing_model() || is_downloading_model(),
                                                onclick: move |_| download_model(model_path, model_status, is_downloading_model),
                                                if is_downloading_model() { "Downloading model..." } else { "Download Qwen model (1.7 GB)" }
                                            }
                                            if is_downloading_model() {
                                                button {
                                                    r#type: "button",
                                                    class: "source-cancel",
                                                    onclick: move |_| cancel_model_download(),
                                                    "Cancel download"
                                                }
                                            }
                                            button {
                                                r#type: "button",
                                                class: "model-import-button",
                                                disabled: is_importing_model() || is_downloading_model(),
                                                onclick: move |_| import_model(model_path, model_status, is_importing_model),
                                                if is_importing_model() { "Importing model..." } else { "Choose GGUF model" }
                                            }
                                            p { class: "model-import-status",
                                                "Downloading uses about 1.7 GB of data â€” Wi-Fi is recommended. The model is verified (size and SHA-256) before it is saved, and the app then runs fully offline."
                                            }
                                            p {
                                                id: "model-import-progress",
                                                class: "model-import-status",
                                                role: "status",
                                                "{model_status}"
                                            }
                                        }
                                    }
                                    if questions().is_empty() {
                                        div { class: "chat-empty-state",
                                            div { class: "welcome-mark", aria_hidden: "true",
                                                svg {
                                                    view_box: "0 0 48 48",
                                                    fill: "none",
                                                    path {
                                                        d: "M24 4.5 28.7 19.3 43.5 24 28.7 28.7 24 43.5 19.3 28.7 4.5 24 19.3 19.3 24 4.5Z",
                                                        fill: "currentColor"
                                                    }
                                                    circle { cx: "37.5", cy: "10.5", r: "2.5", fill: "currentColor" }
                                                }
                                            }
                                            span { class: "empty-kicker", "LOCAL ASSISTANT" }
                                            h2 { "Ask Qwen anything." }
                                            p { "Chat directly with the model on this device. Your messages stay offline." }

                                            div { class: "prompt-list",
                                                button {
                                                    r#type: "button",
                                                    class: "prompt-card",
                                                    onclick: move |_| draft.set("Explain a difficult topic in simple terms.".to_string()),
                                                    span { class: "prompt-icon", "01" }
                                                    span { "Explain a topic simply" }
                                                    svg {
                                                        view_box: "0 0 24 24",
                                                        fill: "none",
                                                        stroke: "currentColor",
                                                        stroke_width: "1.8",
                                                        stroke_linecap: "round",
                                                        stroke_linejoin: "round",
                                                        path { d: "M5 12h14m-6-6 6 6-6 6" }
                                                    }
                                                }
                                                button {
                                                    r#type: "button",
                                                    class: "prompt-card",
                                                    onclick: move |_| draft.set("Give me a clear, step-by-step explanation.".to_string()),
                                                    span { class: "prompt-icon", "02" }
                                                    span { "Explain it step by step" }
                                                    svg {
                                                        view_box: "0 0 24 24",
                                                        fill: "none",
                                                        stroke: "currentColor",
                                                        stroke_width: "1.8",
                                                        stroke_linecap: "round",
                                                        stroke_linejoin: "round",
                                                        path { d: "M5 12h14m-6-6 6 6-6 6" }
                                                    }
                                                }
                                            }
                                        }
                                    } else {
                                        for (index, question) in questions().into_iter().enumerate() {
                                            div { key: "{index}", class: "user-message",
                                                p { "{question}" }
                                            }
                                            div {  class: "preview-answer",
                                                span { class: "answer-label", "LOCAL QWEN" }
                                                if let Some(answer) = answers().get(index) {
                                                    if !answer.is_empty() {
                                                        p { "{answer}" }
                                                        if let Some(count) = context_counts().get(index) {
                                                            p { class: "context-chip", "{count} passages used" }
                                                        }
                                                        if index + 1 == questions().len() && !is_generating() {
                                                            if let Some(error) = inference_error() {
                                                                p { class: "inference-error", "{error}" }
                                                            }
                                                        }
                                                    } else if is_generating() && index + 1 == questions().len() {
                                                        p { "Generating a response on this device..." }
                                                    } else if let Some(error) = inference_error() {
                                                        if index + 1 == questions().len() {
                                                            p { class: "inference-error", "{error}" }
                                                        }
                                                    } else {
                                                        p { "No response was saved for this question." }
                                                    }
                                                } else {
                                                    p { "No response was saved for this question." }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            form {
                                class: "chat-composer",
                                onsubmit: move |event| {
                                    event.prevent_default();
                                    let question = draft.read().trim().to_string();
                                    if question.is_empty() || is_generating() || is_importing_model() {
                                        return;
                                    }
                                    let Some(path) = model_path() else {
                                        inference_error.set(Some("Import the local Qwen GGUF before sending a question.".to_string()));
                                        return;
                                    };

                                    let messages = build_conversation_messages(
                                        &questions(),
                                        &answers(),
                                        &question,
                                    );

                                    let question_for_db = question.clone();
                                    let cancel_token = crate::inference::new_generation_cancel();
                                    generation_cancel.set(cancel_token.clone());
                                    context_counts.write().push(0);
                                    questions.write().push(question);
                                    answers.write().push(String::new());
                                    draft.set(String::new());
                                    inference_error.set(None);
                                    is_generating.set(true);

                                    let mut answers = answers;
                                    let mut context_counts = context_counts;
                                    let mut inference_error = inference_error;
                                    let mut is_generating = is_generating;
                                    let database_path_value = database_path();
                                    let conversation_db_id = db_conversation_id();
                                    let (update_sender, mut update_receiver) =
                                        futures_channel::mpsc::unbounded();
                                    let (completion_sender, completion_receiver) =
                                        futures_channel::oneshot::channel();
                                    let database_path_for_gen = database_path_value.clone();
                                    spawn(async move {
                                        // Broker path (RAG context + streaming)
                                        // with a direct-inference fallback so a
                                        // broker failure can never block chat.
                                        #[cfg(feature = "sqlite-store")]
                                        let result = match broker_for(&database_path_for_gen) {
                                            Some(broker) => {
                                                let done_receiver = broker.ask_stream(
                                                    path.clone(),
                                                    messages.clone(),
                                                    update_sender.clone(),
                                                    cancel_token.clone(),
                                                );
                                                match done_receiver.await {
                                                    Ok(result) => result,
                                                    Err(_) => Err("The broker stopped before replying.".to_string()),
                                                }
                                            }
                                            None => {
                                                inference::generate_reply_stream(
                                                    path,
                                                    messages,
                                                    update_sender.clone(),
                                                    cancel_token.clone(),
                                                )
                                                .await
                                            }
                                        };
                                        #[cfg(not(feature = "sqlite-store"))]
                                        let result = inference::generate_reply_stream(
                                            path,
                                            messages,
                                            update_sender.clone(),
                                            cancel_token.clone(),
                                        )
                                        .await;
                                        let _ = completion_sender.send(result);
                                    });
                                    spawn(async move {
                                        while let Some(update) = update_receiver.next().await {
                                            match update {
                                                InferenceUpdate::Token(token) => {
                                                    if let Some(last_answer) =
                                                        answers.write().last_mut()
                                                    {
                                                        last_answer.push_str(&token);
                                                    }
                                                }
                                                InferenceUpdate::Reset => {
                                                    if let Some(last_answer) =
                                                        answers.write().last_mut()
                                                    {
                                                        last_answer.clear();
                                                    }
                                                }
                                                InferenceUpdate::ContextUsed(count) => {
                                                    if let Some(last_count) =
                                                        context_counts.write().last_mut()
                                                    {
                                                        *last_count = count;
                                                    }
                                                }
                                            }
                                        }
                                        match completion_receiver.await {
                                            Ok(Ok(answer)) => {
                                                if let Some(last_answer) =
                                                    answers.write().last_mut()
                                                {
                                                    *last_answer = answer.clone();
                                                }
                                                #[cfg(feature = "sqlite-store")]
                                                if let Some(conversation_id) = conversation_db_id {
                                                    if let Some(broker) = broker_for(&database_path_value) {
                                                        let db_path = database_path_value.clone();
                                                        let human = question_for_db.clone();
                                                        broker.handle().spawn_blocking(move || {
                                                            if let Ok(database) = crate::persistence::BookRagDatabase::open(&db_path) {
                                                                if let Err(error) = database.append_turn(conversation_id, &human, &answer) {
                                                                    eprintln!("Could not persist the turn (chat continues): {error}");
                                                                }
                                                            }
                                                        });
                                                    }
                                                }
                                            }
                                            Ok(Err(error))
                                                if error == crate::inference::GENERATION_STOPPED =>
                                            {
                                                // User stopped generation: keep
                                                // and persist the partial answer.
                                                let partial = answers().last().cloned().unwrap_or_default();
                                                #[cfg(feature = "sqlite-store")]
                                                if let Some(conversation_id) = conversation_db_id {
                                                    if let Some(broker) = broker_for(&database_path_value) {
                                                        let db_path = database_path_value.clone();
                                                        let human = question_for_db.clone();
                                                        broker.handle().spawn_blocking(move || {
                                                            if let Ok(database) = crate::persistence::BookRagDatabase::open(&db_path) {
                                                                if let Err(error) = database.append_turn(conversation_id, &human, &partial) {
                                                                    eprintln!("Could not persist the stopped turn (chat continues): {error}");
                                                                }
                                                            }
                                                        });
                                                    }
                                                }
                                                eprintln!("Generation stopped by user; partial answer kept.");
                                            }
                                            Ok(Err(error)) => {
                                                eprintln!("Local model inference failed: {error}");
                                                inference_error.set(Some(error));
                                            }
                                            Err(error) => {
                                                eprintln!("Local model inference task failed: {error}");
                                                inference_error.set(Some("The local model did not return a response.".to_string()));
                                            }
                                        }
                                        is_generating.set(false);
                                    });
                                },
                                div { class: "composer-row",
                                    button {
                                        r#type: "button",
                                        class: "add-source-button",
                                        onclick: move |_| {
                                            active_tab.set(WorkspaceTab::Resources);
                                            show_source_form.set(true);
                                        },
                                        svg {
                                            view_box: "0 0 24 24",
                                            fill: "none",
                                            stroke: "currentColor",
                                            stroke_width: "1.8",
                                            stroke_linecap: "round",
                                            path { d: "M12 5v14M5 12h14" }
                                        }
                                        "Add"
                                    }
                                    input {
                                        class: "composer-input",
                                        r#type: "text",
                                        placeholder: if model_path().is_some() { "Ask the local model..." } else { "Import the model to start chatting..." },
                                        aria_label: "Ask the local model a question",
                                        disabled: is_loading() || is_generating() || model_path().is_none(),
                                        value: draft,
                                        oninput: move |event| draft.set(event.value()),
                                    }
                                    if is_generating() {
                                        button {
                                            class: "send-button stop-button",
                                            r#type: "button",
                                            aria_label: "Stop generating",
                                            onclick: move |_| {
                                                generation_cancel()
                                                    .store(true, std::sync::atomic::Ordering::Relaxed);
                                            },
                                            svg {
                                                view_box: "0 0 24 24",
                                                fill: "currentColor",
                                                path { d: "M6 6h12v12H6z" }
                                            }
                                        }
                                    } else {
                                        button {
                                            class: "send-button",
                                            r#type: "submit",
                                            disabled: is_loading() || model_path().is_none() || draft().trim().is_empty(),
                                            aria_label: "Send question",
                                            svg {
                                                view_box: "0 0 24 24",
                                                fill: "none",
                                                stroke: "currentColor",
                                                stroke_width: "2",
                                                stroke_linecap: "round",
                                                stroke_linejoin: "round",
                                                path { d: "M12 19V5m-6 6 6-6 6 6" }
                                            }
                                        }
                                    }
                                }
                                p { class: "composer-caption", "Text inference runs locally. No provider API key or network connection is used." }
                                p {
                                class: if storage_ready() { "storage-status storage-status-ready" } else { "storage-status" },
                                role: "status",
                                span { class: "storage-status-dot", aria_hidden: "true" }
                                if is_generating() { "Running Qwen locally..." } else if is_downloading_model() { "Downloading the model into app storage..." } else if is_importing_model() { "Importing the model into app storage..." } else { "{storage_status}" }
                                }
                            }
                        }
                    } else if active_tab() == WorkspaceTab::Resources {
                        section { class: "resources-panel",
                            div { class: "panel-heading",
                                div {
                                    span { class: "empty-kicker", "YOUR LIBRARY" }
                                    h2 { "Resources" }
                                    p { "Bring your notes, links, and documents together in one place." }
                                }
                                button {
                                    r#type: "button",
                                    class: "primary-action",
                                    onclick: move |_| show_source_form.set(true),
                                    svg {
                                        view_box: "0 0 24 24",
                                        fill: "none",
                                        stroke: "currentColor",
                                        stroke_width: "1.8",
                                        stroke_linecap: "round",
                                        path { d: "M12 5v14M5 12h14" }
                                    }
                                    "Add source"
                                }
                                button {
                                    r#type: "button",
                                    class: "primary-action",
                                    onclick: move |_| import_pdf(sources, pdf_status, database_path),
                                    "Import PDF"
                                }
                            }
                            if !pdf_status().is_empty() {
                                p { class: "model-import-status", role: "status", "{pdf_status}" }
                            }

                            if show_source_form() {
                                form {
                                    class: "source-form",
                                    onsubmit: move |event| {
                                        event.prevent_default();
                                        let source = source_draft.read().trim().to_string();
                                        if !source.is_empty() {
                                            sources.write().push(source);
                                            source_draft.set(String::new());
                                            show_source_form.set(false);
                                        }
                                    },
                                    input {
                                        r#type: "text",
                                        placeholder: "Paste a link or enter a source name",
                                        aria_label: "Source link or name",
                                        value: source_draft,
                                        oninput: move |event| source_draft.set(event.value()),
                                    }
                                    button { class: "source-save", r#type: "submit", "Add to notebook" }
                                    button {
                                        class: "source-cancel",
                                        r#type: "button",
                                        onclick: move |_| show_source_form.set(false),
                                        "Cancel"
                                    }
                                }
                            }

                            if sources().is_empty() {
                                div { class: "resource-empty",
                                    div { class: "resource-empty-icon", "+" }
                                    h3 { "Start with a source" }
                                    p { "Add a document title or link to build your notebook. Source indexing can be connected next." }
                                    button {
                                        r#type: "button",
                                        class: "text-action",
                                        onclick: move |_| show_source_form.set(true),
                                        "Add your first source"
                                    }
                                }
                            } else {
                                div { class: "source-list",
                                    for (index, source) in sources().into_iter().enumerate() {
                                        article { class: "source-card", key: "{index}",
                                            div { class: "source-file-icon",
                                                svg {
                                                    view_box: "0 0 24 24",
                                                    fill: "none",
                                                    stroke: "currentColor",
                                                    stroke_width: "1.7",
                                                    stroke_linecap: "round",
                                                    stroke_linejoin: "round",
                                                    path { d: "M6 3.75h8l4 4v12.5H6z" }
                                                    path { d: "M14 3.75v4h4M9 13h6M9 16.5h4" }
                                                }
                                            }
                                            div {
                                                h3 { "{source}" }
                                                p { "Added to this notebook preview" }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        section { class: "media-panel",
                            div { class: "media-art", aria_hidden: "true",
                                span { class: "media-orb media-orb-one" }
                                span { class: "media-orb media-orb-two" }
                                svg {
                                    view_box: "0 0 24 24",
                                    fill: "none",
                                    stroke: "currentColor",
                                    stroke_width: "1.5",
                                    stroke_linecap: "round",
                                    stroke_linejoin: "round",
                                    path { d: "M4 10v4m4-7v10m4-14v18m4-14v10m4-7v4" }
                                }
                            }
                            span { class: "empty-kicker", "LISTEN & EXPLORE" }
                            h2 { "Your ideas, in a new form." }
                            p { "Audio overviews and other generated media for this notebook will live here." }
                            span { class: "coming-soon-pill", "MEDIA TOOLS COMING SOON" }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SavedSession;

    #[test]
    fn older_saved_sessions_load_without_answers() {
        let saved = serde_json::from_str::<SavedSession>(
            r#"{"title":"Old session","sources":[],"questions":["First question"]}"#,
        )
        .expect("legacy session should deserialize");

        assert!(saved.answers.is_empty());
    }
}
