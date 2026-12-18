use crate::components::ChatSessionCard;
use dioxus::prelude::*;

const HOME_CSS: Asset = asset!("/assets/styling/home.css");

/// The Home page: real conversations from SQLite (mock sessions removed).
/// On first mount, any legacy localStorage sessions are imported once.
#[component]
pub fn Home() -> Element {
    let mut search = use_signal(String::new);
    let sessions = use_signal(Vec::<(i64, String)>::new);
    let database_path = use_signal(String::new);
    let navigator = use_navigator();

    {
        let mut sessions = sessions;
        let mut database_path = database_path;
        use_effect(move || {
            spawn(async move {
                let resolved = document::eval(
                    "return window.BookRagAndroid ? window.BookRagAndroid.databasePath() : '';",
                )
                .join::<String>()
                .await
                .unwrap_or_default();
                if resolved.trim().is_empty() {
                    return;
                }
                database_path.set(resolved.clone());

                // Gather legacy localStorage sessions for one-time import.
                let keys = document::eval(
                    "return Object.keys(localStorage).filter((key) => key.startsWith('bookrag.session.'));",
                )
                .join::<Vec<String>>()
                .await
                .unwrap_or_default();
                let mut legacy: Vec<(String, Vec<(String, String)>)> = Vec::new();
                for key in keys {
                    let Ok(key_literal) = serde_json::to_string(&key) else {
                        continue;
                    };
                    let script = format!("return localStorage.getItem({key_literal});");
                    let Ok(Some(raw)) =
                        document::eval(&script).join::<Option<String>>().await
                    else {
                        continue;
                    };
                    let Ok(value) = serde_json::from_str::<serde_json::Value>(&raw) else {
                        continue;
                    };
                    let title = value
                        .get("title")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("Imported session")
                        .to_string();
                    let questions: Vec<String> = value
                        .get("questions")
                        .and_then(serde_json::Value::as_array)
                        .map(|items| {
                            items
                                .iter()
                                .filter_map(|item| item.as_str().map(str::to_string))
                                .collect()
                        })
                        .unwrap_or_default();
                    let answers: Vec<String> = value
                        .get("answers")
                        .and_then(serde_json::Value::as_array)
                        .map(|items| {
                            items
                                .iter()
                                .filter_map(|item| item.as_str().map(str::to_string))
                                .collect()
                        })
                        .unwrap_or_default();
                    let pairs = questions
                        .into_iter()
                        .enumerate()
                        .map(|(index, question)| {
                            (
                                question,
                                answers.get(index).cloned().unwrap_or_default(),
                            )
                        })
                        .collect();
                    legacy.push((title, pairs));
                }

                #[cfg(feature = "sqlite-store")]
                if let Some(broker) = crate::broker::broker_for_path(&resolved) {
                    let path_for_db = resolved.clone();
                    let joined = broker
                        .handle()
                        .spawn_blocking(move || {
                            let database =
                                match crate::persistence::BookRagDatabase::open(&path_for_db) {
                                    Ok(database) => database,
                                    Err(error) => {
                                        eprintln!("Home: database unavailable: {error}");
                                        return Vec::new();
                                    }
                                };
                            let already_imported = database
                                .get_meta("legacy_imported_v1")
                                .ok()
                                .flatten()
                                .is_some();
                            if !already_imported {
                                for (title, pairs) in &legacy {
                                    if let Err(error) =
                                        database.import_legacy_session(title, pairs)
                                    {
                                        eprintln!("Legacy session import failed: {error}");
                                    }
                                }
                                let _ = database.set_meta("legacy_imported_v1", "1");
                            }
                            database.list_conversations().unwrap_or_default()
                        })
                        .await;
                    if let Ok(rows) = joined {
                        sessions.set(
                            rows.into_iter()
                                .map(|row| (row.id, row.title))
                                .collect(),
                        );
                    }
                }
            });
        });
    }

    let query = search().to_lowercase();
    let matching_sessions: Vec<(i64, String)> = sessions()
        .into_iter()
        .filter(|(_, title)| title.to_lowercase().contains(&query))
        .collect();
    let has_matching_sessions = !matching_sessions.is_empty();

    rsx! {
        document::Link { rel: "stylesheet", href: HOME_CSS }

        main { class: "sessions-page",
            div { class: "sessions-content",
                p { class: "page-kicker", "Sessions" }

                header { class: "welcome-row",
                    div {
                        p { class: "welcome-eyebrow", "Good morning" }
                        h1 { "motaz" }
                    }
                    div { class: "profile-avatar", "ML" }
                }

                label { class: "search-field",
                    svg {
                        class: "search-icon",
                        view_box: "0 0 24 24",
                        fill: "none",
                        stroke: "currentColor",
                        stroke_width: "1.8",
                        stroke_linecap: "round",
                        stroke_linejoin: "round",
                        path { d: "m20 20-4.2-4.2" }
                        circle { cx: "10.8", cy: "10.8", r: "6.3" }
                    }
                    input {
                        r#type: "search",
                        placeholder: "Search Sessions",
                        aria_label: "Search sessions",
                        value: search,
                        oninput: move |event| search.set(event.value()),
                    }
                }

                section { class: "session-section",
                    div { class: "section-heading",
                        h2 { "Your Chat Sessions" }
                        button {
                            class: "see-all",
                            r#type: "button",
                            onclick: move |_| {
                                let path = database_path();
                                let navigator = navigator;
                                spawn(async move {
                                    #[cfg(feature = "sqlite-store")]
                                    if let Some(broker) = crate::broker::broker_for_path(&path) {
                                        let path_clone = path.clone();
                                        let joined = broker
                                            .handle()
                                            .spawn_blocking(move || {
                                                crate::persistence::BookRagDatabase::open(&path_clone)
                                                    .and_then(|database| {
                                                        database.create_conversation("New session")
                                                    })
                                            })
                                            .await;
                                        if let Ok(Ok(conversation_id)) = joined {
                                            navigator.push(crate::Route::ChatSession {
                                                id: conversation_id as i32,
                                            });
                                        }
                                    }
                                });
                            },
                            "New session"
                        }
                    }

                    div { class: "session-list",
                        for (session_id, title) in matching_sessions.iter() {
                            ChatSessionCard {
                                id: *session_id as i32,
                                title: title.clone(),
                                subtitle: String::new(),
                            }
                        }
                        if !has_matching_sessions {
                            if query.is_empty() {
                                p { class: "empty-state", "No sessions yet. Tap New session to start one." }
                            } else {
                                p { class: "empty-state", "No sessions match your search." }
                            }
                        }
                    }
                }
            }

            nav { class: "bottom-nav", aria_label: "Main navigation",
                div { class: "nav-item nav-item-active", aria_current: "page",
                    svg {
                        view_box: "0 0 24 24",
                        fill: "none",
                        stroke: "currentColor",
                        stroke_width: "1.8",
                        stroke_linecap: "round",
                        stroke_linejoin: "round",
                        path { d: "M5 19V10M10 19V5M15 19v-7M20 19V8" }
                        path { d: "M3 19h18" }
                    }
                    span { "Sessions" }
                }
                Link {
                    class: "nav-item",
                    to: crate::Route::Documents {},
                    svg {
                        view_box: "0 0 24 24",
                        fill: "none",
                        stroke: "currentColor",
                        stroke_width: "1.8",
                        stroke_linecap: "round",
                        stroke_linejoin: "round",
                        path { d: "M5 19V10M10 19V5M15 19v-7M20 19V8" }
                        path { d: "M3 19h18" }
                    }
                    span { "Documents" }
                }
                Link {
                    class: "nav-item chat-mode-link",
                    to: crate::Route::ChatSession { id: 0 },
                    svg {
                        view_box: "0 0 24 24",
                        fill: "none",
                        stroke: "currentColor",
                        stroke_width: "1.8",
                        stroke_linecap: "round",
                        stroke_linejoin: "round",
                        circle { cx: "12", cy: "8", r: "3.2" }
                        path { d: "M5.5 20v-1.6a6.5 6.5 0 0 1 13 0V20" }
                    }
                    span { "ChatMode" }
                }
            }
        }
    }
}
