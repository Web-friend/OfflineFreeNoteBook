use androidapp::Route;
use dioxus::core::{Mutation, VirtualDom};
use std::path::PathBuf;

fn rendered_text(dom: &mut VirtualDom) -> String {
    let mutations = dom.rebuild_to_vec();
    let mut text = String::new();
    for mutation in &mutations.edits {
        if let Mutation::CreateTextNode { value, .. } = mutation {
            text.push_str(value);
            text.push(' ');
        }
    }
    text
}

#[test]
fn home_view_renders_session_list_on_host() {
    // Home's Link components need a Router above them, so render the real
    // App shell (which routes "/" to Home) instead of Home standalone.
    let mut dom = VirtualDom::new(androidapp::App);
    let text = rendered_text(&mut dom);
    // Mock sessions were removed: Home now lists real DB conversations
    // (none on this host without the Android bridge), so mock titles must
    // never appear in the rendered text.
    assert!(!text.contains("Spring Boot"), "rendered: {text}");
    assert!(!text.contains("Linear Algebra"), "rendered: {text}");
    assert!(!text.contains("Kotlin"), "rendered: {text}");
}

#[test]
fn app_component_renders_the_router_shell() {
    let mut dom = VirtualDom::new(androidapp::App);
    let mutations = dom.rebuild_to_vec();
    assert!(
        !mutations.edits.is_empty(),
        "App should produce DOM mutations on first render"
    );
}

#[test]
fn routes_encode_to_expected_paths() {
    assert_eq!(Route::Home {}.to_string(), "/");
    assert_eq!(Route::ChatSession { id: 7 }.to_string(), "/chat/7");
}

#[test]
fn dioxus_library_version_is_pinned_to_the_dx_cli_version() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let cargo_toml = std::fs::read_to_string(manifest_dir.join("Cargo.toml"))
        .expect("read Cargo.toml");
    assert!(
        cargo_toml.contains("=0.7.10"),
        "Cargo.toml must pin dioxus =0.7.10 so `dx --version` (0.7.10) accepts it"
    );
    let cargo_lock =
        std::fs::read_to_string(manifest_dir.join("Cargo.lock")).expect("read Cargo.lock");
    assert!(
        cargo_lock.contains("name = \"dioxus\"\nversion = \"0.7.10\""),
        "Cargo.lock must resolve dioxus to 0.7.10"
    );
    let dioxus_toml = std::fs::read_to_string(manifest_dir.join("Dioxus.toml"))
        .expect("read Dioxus.toml");
    assert!(
        dioxus_toml.contains("android_min_sdk_version = 28"),
        "Dioxus.toml must keep the Android API level at 28 for llama.cpp"
    );
}
