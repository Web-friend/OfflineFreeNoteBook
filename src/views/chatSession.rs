use dioxus::prelude::*;
use serde::{Deserialize, Serialize};

const CHAT_SESSION_CSS: Asset = asset!("/assets/styling/chat-session.css");

#[derive(Deserialize, Serialize)]
struct SavedSession {
    title: String,
    sources: Vec<String>,
    questions: Vec<String>,
}

#[derive(Clone, Copy, PartialEq)]
enum WorkspaceTab {
    Resources,
    Chat,
    Media,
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
    let mut sources = use_signal(Vec::<String>::new);
    let mut source_draft = use_signal(String::new);
    let mut show_source_form = use_signal(|| false);
    let is_loading = use_signal(|| true);
    let storage_ready = use_signal(|| false);
    let storage_status = use_signal(|| "Loading this session...".to_string());
    let storage_key = format!("bookrag.session.{id}");

    let load_key = storage_key.clone();
    use_effect(move || {
        let key = load_key.clone();
        let mut session_title = session_title;
        let mut questions = questions;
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
        };
        let mut storage_status = storage_status;

        spawn(async move {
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
                                            span { class: "empty-kicker", "YOUR NOTEBOOK IS READY" }
                                            h2 { "Think with your sources." }
                                            p { "Ask a question, explore an idea, or find the thread that connects everything you've added." }

                                            div { class: "prompt-list",
                                                button {
                                                    r#type: "button",
                                                    class: "prompt-card",
                                                    onclick: move |_| draft.set("Give me a concise overview of these sources.".to_string()),
                                                    span { class: "prompt-icon", "01" }
                                                    span { "Give me a concise overview" }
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
                                                    onclick: move |_| draft.set("What are the key themes across these sources?".to_string()),
                                                    span { class: "prompt-icon", "02" }
                                                    span { "Find the key themes" }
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
                                                span { class: "answer-label", "NOTEBOOK PREVIEW" }
                                                p { "Your question is saved in this preview. Connect an AI model and add sources to generate a cited answer." }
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
                                    if !question.is_empty() {
                                        questions.write().push(question);
                                        draft.set(String::new());
                                    }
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
                                        placeholder: "Ask about your sources...",
                                        aria_label: "Ask a question about your sources",
                                        disabled: is_loading(),
                                        value: draft,
                                        oninput: move |event| draft.set(event.value()),
                                    }
                                    button {
                                        class: "send-button",
                                        r#type: "submit",
                                        disabled: is_loading() || draft().trim().is_empty(),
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
                                p { class: "composer-caption", "Answers stay grounded in the sources you choose." }
                                p {
                                class: if storage_ready() { "storage-status storage-status-ready" } else { "storage-status" },
                                role: "status",
                                span { class: "storage-status-dot", aria_hidden: "true" }
                                "{storage_status}"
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
