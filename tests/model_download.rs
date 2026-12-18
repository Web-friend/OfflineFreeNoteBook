use std::path::PathBuf;

fn project_file(relative: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(relative);
    std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path:?}: {error}"))
}

#[test]
fn android_bridge_downloads_the_pinned_gguf_with_integrity_checks() {
    let kotlin = project_file("android/MainActivity.kt");

    assert!(
        kotlin.contains(
            "https://huggingface.co/DevQuasar-6/Qwen.Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/Qwen.Qwen2.5-VL-3B-Instruct.Q4_K_S.gguf?download=true"
        ),
        "bridge must download the exact user-supplied HF URL"
    );
    assert!(kotlin.contains("1_834_383_744L"), "expected byte size pinned");
    assert!(
        kotlin.contains("cda115e02a319c75bdd2ffe2599768d7e589b92efbbcb95c7524a4e5e1a52010"),
        "expected SHA-256 pinned"
    );
    assert!(kotlin.contains("qwen.gguf.downloading"), "partial download file");
    assert!(kotlin.contains("\"Range\""), "resume via HTTP Range");
    assert!(kotlin.contains("fun downloadModel()"), "JS bridge entry point");
    assert!(kotlin.contains("fun cancelModelDownload()"), "JS cancel entry point");
    assert!(kotlin.contains("availableBytes"), "free-space preflight");
}

#[test]
fn android_manifest_declares_internet_permission() {
    let dioxus_toml = project_file("Dioxus.toml");
    assert!(
        dioxus_toml.contains("android.permission.INTERNET"),
        "INTERNET permission must be declared for the first-run model download"
    );
}

#[test]
fn chat_ui_exposes_download_and_cancel_without_hiding_the_picker() {
    let chat = project_file("src/views/chatSession.rs");
    assert!(chat.contains("download_model"), "download handler");
    assert!(chat.contains("cancel_model_download"), "cancel handler");
    assert!(chat.contains("Download Qwen model (1.7 GB)"), "download button");
    assert!(chat.contains("Choose GGUF model"), "file picker fallback kept");
    assert!(chat.contains("Wi-Fi is recommended"), "metered-data warning");
}
