use dioxus::prelude::*;

use views::{ChatSession, Documents, Home, Navbar};

pub mod components;
pub mod inference;
pub mod ingestion;
pub mod store;
pub mod views;
#[cfg(feature = "sqlite-store")]
pub mod persistence;
pub mod graph_builder;
#[cfg(feature = "sqlite-store")]
pub mod broker;

#[derive(Debug, Clone, Routable, PartialEq)]
#[rustfmt::skip]
pub enum Route {
    #[layout(Navbar)]
        #[route("/")]
        Home {},
        #[route("/chat/:id")]
        ChatSession { id: i32 },
        #[route("/documents")]
        Documents {},
}

const FAVICON: Asset = asset!("/assets/favicon.ico");
const MAIN_CSS: Asset = asset!("/assets/styling/main.css");
const TAILWIND_CSS: Asset = asset!("/assets/tailwind.css");

#[component]
pub fn App() -> Element {
    rsx! {
        document::Link { rel: "icon", href: FAVICON }
        document::Link { rel: "stylesheet", href: MAIN_CSS }
        document::Link { rel: "stylesheet", href: TAILWIND_CSS }

        Router::<Route> {}
    }
}
