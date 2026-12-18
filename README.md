# Development

Your new jumpstart project includes basic organization with an organized `assets` folder and a `components` folder.
If you chose to develop with the router feature, you will also have a `views` folder.

## Offline Android chat

The Chat view runs the Qwen2.5-VL 3B GGUF through `llama.cpp` on-device. It does not use a provider API key. The model is not bundled in the APK (it is 1.71 GiB); on first use, open Chat and tap **Download Qwen model (1.7 GB)** — the identifying warnings about data use are shown first, Wi-Fi is recommended, and nothing downloads silently. The download goes to `filesDir/models/qwen.gguf.downloading`, is verified against the exact byte size (1,834,383,744) and SHA-256 (`cda115e0…52010`) of `Qwen.Qwen2.5-VL-3B-Instruct.Q4_K_S.gguf` from [DevQuasar-6/Qwen.Qwen2.5-VL-3B-Instruct-GGUF](https://huggingface.co/DevQuasar-6/Qwen.Qwen2.5-VL-3B-Instruct-GGUF), and only then atomically replaces any existing model. Cancelling keeps the partial file so the next attempt resumes with an HTTP `Range` request; deleting `qwen.gguf.downloading` restarts from zero. Alternatively tap **Choose GGUF model** and pick a GGUF you copied to the phone yourself — it is copied into private app storage with the same header validation. Allow about 2 GB of free device storage; inference also needs enough free RAM for the model and context. After the first download/import the app runs fully offline.

**Fail-safe inference:** generation runs on a dedicated worker thread that caches the loaded model. If a query errors or llama.cpp panics mid-generation, the worker catches it, unloads the model from memory, and the next question reloads a clean copy from disk. If the worker thread itself dies, the next request respawns it and retries once automatically. `inference::unload_model()` frees the cached model on demand. Note the honest limit: a hard native abort/OOM kill inside llama.cpp cannot be caught in-process — the respawn logic is what recovers from that case.

The first version supports text prompts only. Image input needs the model's matching `mmproj` file, which is not currently supplied.

Document ingestion, hybrid retrieval, and graph-backed RAG are wired into the chat UI through a tokio task broker (`src/broker.rs`): tapping **Import PDF** in the Resources tab copies the file into app storage, registers it in SQLite, and indexes it in the background (recursive character chunking → embeddings → chunk/vector/FTS5/graph stores). Questions are answered by the broker's retriever (BM25 + dense vector search fused, dense cosine > 0.7 gate with a BM25-only fallback when no dense hit passes) racing the Grafeo/SQLite heading-tree service; generation starts on the first result and streams tokens, late results become next-turn context. Every service is fail-safe isolated: a failed ingest, retrieval, graph query, broker start, or DB write logs the error and chat continues (direct inference and the previous localStorage session storage remain as fallbacks). Image-only/scanned PDF pages have no text layer and are skipped with a log line for now — the Kotlin bridge exposes an `ocrStatus()` contract but ML Kit is not bundled in the dx-generated Gradle project yet, so OCR is the one planned piece not active in this build.

**Persistence (`bookrag.db`)** — one SQLite file in app storage (`BookRagAndroid.databasePath()`): `users` (singleton profile, name ≤ 30 chars), `conversations`, `messages` (`HumanMessage`/`AIMessage` with per-conversation sequence), `conversation_turns(turn_uuid, human_message_id FK, ai_message_id FK)`, `documents` (with `stage`, `chunks_done/total`, `size_bytes` progress columns), `graph_nodes` (heading tree), plus the chunk/vector/FTS5 tables in `src/store.rs`. Finished chat turns are appended transactionally; if the database is unavailable the UI keeps working from localStorage.

**Sessions & documents UI** — Home lists real DB conversations (the old mock sessions are gone; legacy localStorage sessions are imported once on first DB open). **New session** inserts a row immediately and opens it. **ChatMode** (route id 0) creates one fresh conversation per cold app start and reuses it for later taps in the same run; reopening the app starts anew. Renaming a conversation in its title field writes through to `conversations.title`. The bottom-nav **Documents** tab lists every document across conversations with a live progress bar per card (stage + chunks done/total, polled from the DB while indexing is pending), Import PDF, and per-document **Delete** (DB cascade + file unlink). Generation can be stopped cooperatively from the composer (per-token cancel check; partial answer is kept and persisted, model stays loaded), the broker enforces single-flight generation, and each answer shows how many retrieved passages were used.

**Embeddings** — behind the `Embedder` trait: a local GGUF embedding model (`models/embed.gguf` next to the DB, 768-dim, via `LlamaEmbedder`) when present, otherwise the deterministic `KeywordEmbedder` (64-dim) so RAG works out of the box through BM25 + keyword vectors. The DB stores its embedding dimension in `meta`; changing embedder width requires a fresh database.

## Toolchain pins (read this before `dx serve`)

- `dx --version` must print **dioxus 0.7.10**. `Cargo.toml` pins `dioxus = "=0.7.10"`; any other dx version refuses to build (that was the first error in `errors.txt`).
- Android API level is **28**, set in `Dioxus.toml` (`android_min_sdk_version = 28`, `[android] min_sdk = 28`). llama.cpp 0.1.161 calls `posix_madvise`, which Android only exposes from API 23, and the NDK clang wrappers, CMake toolchain, and `llama-cpp-sys-2` must all agree on the level — mismatched levels (e.g. an `android21` wrapper leaking into CXXFLAGS) fail the llama.cpp build with "use of undeclared identifier 'posix_madvise'".
- `llama-cpp-sys-2` needs an NDK: set `ANDROID_NDK` (or `ANDROID_NDK_ROOT`) to your NDK directory. It auto-detects the newest NDK under `%LOCALAPPDATA%\Android\Sdk\ndk` if unset.
- **Stale CMake caches poison rebuilds.** If you change API level, compiler wrappers, or generator, clean first: `cargo clean -p llama-cpp-sys-2 --target x86_64-linux-android` and delete `target\android-dev\build\llama-cpp-sys-2`. A cache configured with the wrong generator/API level is reused silently and fails cryptically.
- Raw `cargo build --target x86_64-linux-android` (without dx) additionally needs the API-28 NDK wrappers in `CC_x86_64_linux_android` / `CXX_x86_64_linux_android` / `AR_x86_64_linux_android` and `CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER` pointing at the same wrapper; `dx` sets the linker itself.
- llama.cpp is built with **`android-static-stdcxx`**, not the shared variant. `android-shared-stdcxx` links `libc++_shared.so` without packaging it into the APK, so the app dies at launch with `UnsatisfiedLinkError` even though the build succeeds. Verify fixes by *launching* (`dx serve --platform android`), not only by `dx build`: check the APK contains only `libmain.so` and that `llvm-readelf -d libmain.so` shows no `libc++_shared.so` in `NEEDED`. After toggling any stdcxx feature, clean the llama.cpp CMake caches (see above) or the old `ANDROID_STL` config is silently reused.

## Tests

Host tests (no NDK, no llama.cpp, no model file needed):

```powershell
cargo test --no-default-features --features sqlite-store
```

| File | What it proves |
| --- | --- |
| `tests/spin_up.rs` | The real `App` shell renders Home on host via `VirtualDom::rebuild_to_vec()` (never call the blocking `dioxus::launch` in a test), routes encode correctly, and the dx/dioxus/API-28 pins above are intact. Emulator launch itself stays a manual `dx serve` step. |
| `tests/chat_flow.rs` | The app can talk to a (mock) LLM: `build_conversation_messages` + `MockInferenceEngine` end-to-end, plus engine-failure handling. |
| `tests/vector_store.rs` | SQLite + sqlite-vec CRUD, KNN ordering, dimension-mismatch rejection, document delete, and file persistence; plus the in-memory fake store. |
| `tests/pdf_ingestion.rs` | The mock PDF at `tests/fixtures/sample.pdf` (known text, 2 pages) extracts, chunks, embeds with the fake `KeywordEmbedder`, stores, and answers; corrupt PDFs are rejected. |
| `tests/llama_api.rs` | Real llama.cpp API test — **ignored by default**. Needs a GGUF file: `$env:BOOKRAG_TEST_GGUF = "C:\models\model.gguf"`, then `cargo test --features llama-inference --test llama_api -- --ignored --nocapture`. |
| `tests/model_download.rs` | Pins the download contract: exact HF URL, byte size, and SHA-256 in `MainActivity.kt`, Range-resume + free-space preflight, `INTERNET` permission, and the download/cancel UI without hiding the file picker. |
| unit tests in `src/persistence.rs`, `src/graph_builder.rs`, `src/broker.rs`, `src/ingestion.rs` | User-name cap, turn FK pairing, document/graph round-trips, Grafeo GQL mirror (needs `--features graph-store`), heading-tree traversal, recursive chunking, broker start/ask fail-safety, and ingest→hybrid-retrieve end-to-end on the mock PDF. Run `cargo test --no-default-features --features sqlite-store,graph-store` for the full suite. |

Unit tests also live in `src/inference.rs` (context trimming, GGUF header, mock engine), `src/ingestion.rs` (chunking, fake embedder/store), and `src/views/chatSession.rs` (legacy saved sessions).

```
project/
├─ assets/ # Any assets that are used by the app should be placed here
├─ src/
│  ├─ main.rs # The entrypoint for the app. It also defines the routes for the app.
│  ├─ components/
│  │  ├─ mod.rs # Defines the components module
│  │  ├─ hero.rs # The Hero component for use in the home page
│  ├─ views/ # The views each route will render in the app.
│  │  ├─ mod.rs # Defines the module for the views route and re-exports the components for each route
│  │  ├─ blog.rs # The component that will render at the /blog/:id route
│  │  ├─ home.rs # The component that will render at the / route
├─ Cargo.toml # The Cargo.toml file defines the dependencies and feature flags for your project
```

### Automatic Tailwind (Dioxus 0.7+)

As of Dioxus 0.7, there no longer is a need to manually install tailwind. Simply `dx serve` and you're good to go!

Automatic tailwind is supported by checking for a file called `tailwind.css` in your app's manifest directory (next to Cargo.toml). To customize the file, use the dioxus.toml:

```toml
[application]
tailwind_input = "my.css"
tailwind_output = "assets/out.css"
```

### Tailwind Manual Install

To use tailwind plugins or manually customize tailwind, you can can install the Tailwind CLI and use it directly.

1. Install npm: https://docs.npmjs.com/downloading-and-installing-node-js-and-npm
2. Install the Tailwind CSS CLI: https://tailwindcss.com/docs/installation/tailwind-cli
3. Run the following command in the root of the project to start the Tailwind CSS compiler:

```bash
npx @tailwindcss/cli -i ./input.css -o ./assets/tailwind.css --watch
```

### Serving Your App

Run the following command in the root of your project to start developing with the default platform:

```bash
dx serve
```

To run for a different platform, use the `--platform platform` flag. E.g.
```bash
dx serve --platform desktop
```


