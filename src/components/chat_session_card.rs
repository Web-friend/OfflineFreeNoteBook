use dioxus::prelude::*;

#[component]
pub fn ChatSessionCard(id: i32, title: String, subtitle: String) -> Element {
    rsx! {
        Link {
            class: "session-card-link",
            to: crate::Route::ChatSession { id },
            article { class: "session-card",
                div { class: "session-cover", aria_hidden: "true",
                    span { class: "cover-sun" }
                    span { class: "cover-mountain cover-mountain-back" }
                    span { class: "cover-mountain cover-mountain-front" }
                }
                div { class: "session-card-copy",
                    h3 { "{title}" }
                    p { "{subtitle}" }
                }
                svg {
                    class: "session-chevron",
                    view_box: "0 0 24 24",
                    fill: "none",
                    stroke: "currentColor",
                    stroke_width: "2",
                    stroke_linecap: "round",
                    stroke_linejoin: "round",
                    path { d: "m9 18 6-6-6-6" }
                }
            }
        }
    }
}
