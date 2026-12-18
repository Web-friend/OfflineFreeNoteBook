//! The views module contains the components for all Layouts and Routes for our app. Each layout and route in our [`Route`]
//! enum will render one of these components.
//!
//!
//! The [`Home`] and [`ChatSession`] components are rendered by their matching routes.
//!
//!
//! The [`Navbar`] component will be rendered on all pages of our app since every page is under the layout. The layout defines
//! a common wrapper around all child routes.

mod home;
pub use home::Home;

mod documents;
pub use documents::Documents;

#[path = "chatSession.rs"]
mod chat_session;
pub use chat_session::{build_conversation_messages, ChatSession, SYSTEM_PROMPT};

mod navbar;
pub use navbar::Navbar;
