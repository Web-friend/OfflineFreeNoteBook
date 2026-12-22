# Excited to share SmartBookRag! 🚀📚

I built **SmartBookRag**, an Android application that lets you chat with PDFs and run AI entirely on your device.

**What it does:** 🤖

- 📄 Imports and indexes PDF documents
- 🔍 Searches documents using hybrid retrieval
- 💬 Streams answers from a local Qwen2.5-VL 3B model
- 🗄️ Stores conversations and documents locally in SQLite
- 📴 Works offline after the model is downloaded
- 🔐 Keeps your documents and questions on the device

**How to use it:** 🧭

**🕒 Temporary Chat**

- Enter the **ChatMode** tab
- Do not drop documents in the Documents tab
- Chat as much as you want
- Leave the session title as **"Untitled"**

**💾 Saved Session**

- Rename the session from **"Untitled"** to save it
- Chat with the model after changing the name
- Do not upload documents later, as this can interfere with LLM generation

**📓 Notebook Mode**

- Drop all PDF documents in initially
- Wait until every document is indexed
- Check their progress in the Documents tab
- Start asking questions after indexing completes

**Notebook mode pros:** ✅

- Answer questions using your own PDFs
- Retrieve context across multiple documents
- Keep document conversations fully local
- Work without an internet connection

**Notebook mode cons:** ⚠️

- Currently supports PDFs only
- Documents must be indexed before use
- Some PDF encodings may not be processed
- Sessions with many documents can be slow

**Current caveats:** 🛠️

- Some document encodings cannot be processed correctly
- Document-heavy chat sessions may run slowly
- The app cannot search the internet
- It can only answer from available document context and model knowledge
- It may not reliably recognize when it does not know the answer
- A session is only saved when you rename it from **"Untitled"**

The project is built with **Rust, Dioxus 0.7, llama.cpp, SQLite, FTS5, and Grafeo**.

This is an early build, but it is already fully functional for local, document-based conversations. I’m excited to continue improving performance, document support, and answer reliability.

🔗 [GitHub repository or app link]

#SmartBookRag #Rust #Dioxus #AndroidDevelopment #RAG #ArtificialIntelligence #llamaCpp #SQLite #OfflineAI #OpenSource
