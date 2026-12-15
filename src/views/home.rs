use crate::components::ChatSessionCard;
use dioxus::prelude::*;

const HOME_CSS: Asset = asset!("/assets/styling/home.css");

struct Session {
    id: i32,
    title: &'static str,
    subtitle: &'static str,
}

const SESSIONS: [Session; 3] = [
    Session {
        id: 1,
        title: "Spring Boot",
        subtitle: "",
    },
    Session {
        id: 2,
        title: "Linear Algebra",
        subtitle: "Hard",
    },
    Session {
        id: 3,
        title: "Kotlin",
        subtitle: "Easy",
    },
];

/// The Home page component that will be rendered when the current route is `[Route::Home]`
#[component]
pub fn Home() -> Element {
    let mut search = use_signal(String::new);
    let query = search().to_lowercase();
    let matching_sessions: Vec<_> = SESSIONS
        .iter()
        .filter(|session| {
            session.title.to_lowercase().contains(&query)
                || session.subtitle.to_lowercase().contains(&query)
        })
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
                        span { class: "see-all", "See all" }
                    }

                    div { class: "session-list",
                        for session in matching_sessions {
                            ChatSessionCard {
                                id: session.id,
                                title: session.title.to_string(),
                                subtitle: session.subtitle.to_string(),
                            }
                        }
                        if !has_matching_sessions {
                            p { class: "empty-state", "No sessions match your search." }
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
                        path { d: "m4 18 5.2-9 3.2 5.2 2.2-3.5L20 18H4Z" }
                    }
                    span { "Sessions" }
                }
                div { class: "nav-item",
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
