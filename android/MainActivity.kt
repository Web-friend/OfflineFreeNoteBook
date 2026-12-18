package dev.dioxus.main

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.provider.OpenableColumns
import android.webkit.JavascriptInterface
import android.webkit.WebView
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

typealias BuildConfig = com.example.Androidapp.BuildConfig

class MainActivity : WryActivity() {
    private var appWebView: WebView? = null

    @Volatile
    private var downloadCancelled = false

    @Volatile
    private var downloadRunning = false

    override fun onWebViewCreate(webView: WebView) {
        appWebView = webView
        webView.addJavascriptInterface(ModelImportBridge(this), "BookRagAndroid")
    }

    internal fun currentModelPath(): String {
        val model = File(File(filesDir, "models"), "qwen.gguf")
        return if (model.isFile && model.length() >= 4) model.absolutePath else ""
    }

    internal fun databasePath(): String = File(filesDir, "bookrag.db").absolutePath

    internal fun choosePdfFile() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "application/pdf"
        }
        startActivityForResult(intent, REQUEST_PDF)
    }

    private fun notifyPdfImportResult(json: String) {
        runOnUiThread {
            appWebView?.evaluateJavascript(
                "window.__bookragPdfImportFinished?.($json)",
                null
            )
        }
    }

    private fun handlePdfResult(data: Intent?) {
        val uri = data?.data
        if (uri == null) {
            notifyPdfImportResult("""{"cancelled":true}""")
            return
        }
        Thread({
            try {
                val documentsDir = File(filesDir, "documents")
                if (!documentsDir.exists() && !documentsDir.mkdirs()) {
                    throw IllegalStateException("Could not create the documents directory.")
                }
                val fileName = "${java.util.UUID.randomUUID()}.pdf"
                val destination = File(documentsDir, fileName)
                copyModel(uri, destination)
                if (!destination.inputStream().use { it.read() == '%'.code }) {
                    destination.delete()
                    throw IllegalArgumentException("The selected file is not a PDF.")
                }
                val result = org.json.JSONObject()
                    .put("path", destination.absolutePath)
                    .put("name", displayName(uri).ifBlank { fileName })
                    .put("ext", "pdf")
                    .put("size", destination.length())
                notifyPdfImportResult(result.toString())
            } catch (error: Exception) {
                notifyPdfImportResult(
                    """{"error":${org.json.JSONObject.quote(error.message ?: "PDF import failed.")}}"""
                )
            }
        }, "pdf-import").start()
    }

    internal fun cancelModelDownload() {
        downloadCancelled = true
    }

    internal fun downloadModelFile() {
        if (downloadRunning) {
            notifyImportResult("""{"error":"A model download is already running."}""")
            return
        }
        downloadCancelled = false
        downloadRunning = true
        Thread({
            try {
                downloadModel()
            } catch (error: Exception) {
                if (downloadCancelled) {
                    notifyImportResult("""{"cancelled":true}""")
                } else {
                    val message = error.message ?: "Model download failed."
                    notifyImportResult(
                        """{"error":${org.json.JSONObject.quote(message)}}"""
                    )
                }
            } finally {
                downloadRunning = false
            }
        }, "model-download").start()
    }

    private fun downloadModel() {
        val modelsDir = File(filesDir, "models")
        if (!modelsDir.exists() && !modelsDir.mkdirs()) {
            throw IllegalStateException("Could not create the app's model directory.")
        }
        val available = android.os.StatFs(modelsDir.path).availableBytes
        if (available < MODEL_SIZE_BYTES + 256L * 1024 * 1024) {
            throw IllegalStateException("Not enough free space for the 1.71 GiB model. Free up space and try again.")
        }

        val partial = File(modelsDir, "qwen.gguf.downloading")
        val alreadyHave = if (partial.isFile) partial.length() else 0L
        val connection = (URL(MODEL_URL).openConnection() as HttpURLConnection).apply {
            connectTimeout = 30_000
            readTimeout = 120_000
            instanceFollowRedirects = true
            setRequestProperty("User-Agent", "BookRagAndroid/1.0")
            if (alreadyHave > 0) {
                setRequestProperty("Range", "bytes=$alreadyHave-")
            }
        }
        try {
            val resumed = connection.responseCode == HttpURLConnection.HTTP_PARTIAL
            if (!resumed && connection.responseCode != HttpURLConnection.HTTP_OK) {
                throw IllegalStateException("Download failed: HTTP ${connection.responseCode}")
            }
            var copied = if (resumed) alreadyHave else 0L
            connection.inputStream.use { source ->
                FileOutputStream(partial, resumed).use { output ->
                    val buffer = ByteArray(COPY_BUFFER_SIZE)
                    var lastProgress = -1
                    while (true) {
                        if (downloadCancelled) throw IllegalStateException("cancelled")
                        val count = source.read(buffer)
                        if (count < 0) break
                        output.write(buffer, 0, count)
                        copied += count
                        val progress = (copied * 100 / MODEL_SIZE_BYTES).toInt()
                        if (progress != lastProgress && progress < 100) {
                            lastProgress = progress
                            notifyImportProgress(progress)
                        }
                    }
                    output.fd.sync()
                }
            }
        } finally {
            connection.disconnect()
        }

        if (partial.length() != MODEL_SIZE_BYTES) {
            throw IllegalStateException("Downloaded model has the wrong size; delete the partial file and retry.")
        }
        val digest = MessageDigest.getInstance("SHA-256")
        partial.inputStream().use { input ->
            val buffer = ByteArray(COPY_BUFFER_SIZE)
            while (true) {
                if (downloadCancelled) throw IllegalStateException("cancelled")
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        val hash = digest.digest().joinToString("") { "%02x".format(it) }
        if (!hash.equals(MODEL_SHA256, ignoreCase = true)) {
            partial.delete()
            throw IllegalStateException("Downloaded model failed its integrity check (SHA-256 mismatch).")
        }
        validateGguf(partial)
        val destination = File(modelsDir, "qwen.gguf")
        val warning = replaceModel(partial, destination)
        val result = org.json.JSONObject().put("path", destination.absolutePath)
        if (warning != null) result.put("warning", warning)
        notifyImportResult(result.toString())
    }

    internal fun chooseModelFile() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
        }
        startActivityForResult(intent, REQUEST_MODEL)
    }

    @Deprecated("Deprecated in Android, retained for the Dioxus activity result bridge")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQUEST_PDF) {
            if (resultCode == Activity.RESULT_OK) handlePdfResult(data)
            else notifyPdfImportResult("""{"cancelled":true}""")
            return
        }
        if (requestCode != REQUEST_MODEL) return

        val uri = if (resultCode == Activity.RESULT_OK) data?.data else null
        if (uri == null) {
            notifyImportResult("""{"cancelled":true}""")
            return
        }

        Thread({
            try {
                val selectedName = displayName(uri)
                if (!selectedName.endsWith(".gguf", ignoreCase = true)) {
                    throw IllegalArgumentException("Select a GGUF model file.")
                }

                val modelsDir = File(filesDir, "models")
                if (!modelsDir.exists() && !modelsDir.mkdirs()) {
                    throw IllegalStateException("Could not create the app's model directory.")
                }

                val destination = File(modelsDir, "qwen.gguf")
                val temporary = File(modelsDir, "qwen.gguf.importing")
                copyModel(uri, temporary)
                validateGguf(temporary)
                val warning = replaceModel(temporary, destination)
                val result = org.json.JSONObject().put("path", destination.absolutePath)
                if (warning != null) result.put("warning", warning)
                notifyImportResult(result.toString())
            } catch (error: Exception) {
                val temporary = File(File(filesDir, "models"), "qwen.gguf.importing")
                val cleanupMessage = if (temporary.exists() && !temporary.delete()) {
                    " The incomplete temporary model could not be removed."
                } else {
                    ""
                }
                notifyImportResult(
                    """{"error":${org.json.JSONObject.quote((error.message ?: "Model import failed.") + cleanupMessage)}}"""
                )
            }
        }, "model-import").start()
    }

    private fun displayName(uri: Uri): String {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use {
            if (it.moveToFirst()) {
                val nameIndex = it.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (nameIndex >= 0) return it.getString(nameIndex)
            }
        }
        return uri.lastPathSegment ?: ""
    }

    private fun copyModel(uri: Uri, destination: File) {
        val totalBytes = contentResolver.query(
            uri,
            arrayOf(OpenableColumns.SIZE),
            null,
            null,
            null
        )?.use { cursor ->
            if (cursor.moveToFirst()) cursor.getLong(0) else -1L
        } ?: -1L
        val input = contentResolver.openInputStream(uri)
            ?: throw IllegalStateException("Android could not open the selected model file.")
        input.use { source ->
            FileOutputStream(destination).use { output ->
                val buffer = ByteArray(COPY_BUFFER_SIZE)
                var copied = 0L
                var lastProgress = -1
                while (true) {
                    val count = source.read(buffer)
                    if (count < 0) break
                    output.write(buffer, 0, count)
                    copied += count
                    val progress = if (totalBytes > 0) (copied * 100 / totalBytes).toInt() else 0
                    if (progress != lastProgress && progress < 100) {
                        lastProgress = progress
                        notifyImportProgress(progress)
                    }
                }
                output.fd.sync()
                if (copied < GGUF_MAGIC.size.toLong()) {
                    throw IllegalArgumentException("The selected model file is too small.")
                }
            }
        }
    }

    private fun validateGguf(file: File) {
        val header = ByteArray(GGUF_MAGIC.size)
        file.inputStream().use { input ->
            var offset = 0
            while (offset < header.size) {
                val count = input.read(header, offset, header.size - offset)
                if (count < 0) break
                offset += count
            }
            if (offset != header.size || !header.contentEquals(GGUF_MAGIC)) {
                throw IllegalArgumentException("The selected file is not a valid GGUF model.")
            }
        }
    }

    private fun replaceModel(temporary: File, destination: File): String? {
        val previous = File(destination.parentFile, "qwen.gguf.previous")
        if (previous.exists() && !previous.delete()) {
            throw IllegalStateException("Could not clean up the previous model backup.")
        }
        if (destination.exists() && !destination.renameTo(previous)) {
            throw IllegalStateException("Could not preserve the current model during import.")
        }
        if (!temporary.renameTo(destination)) {
            if (previous.exists() && !previous.renameTo(destination)) {
                throw IllegalStateException(
                    "Could not finish saving the new model or restore the previous model."
                )
            }
            throw IllegalStateException("Could not finish saving the imported model.")
        }
        val cleanupWarning = if (previous.exists() && !previous.delete()) {
            "The model was imported, but Android could not remove the previous model backup."
        } else {
            null
        }
        notifyImportProgress(100)
        return cleanupWarning
    }

    private fun notifyImportProgress(progress: Int) {
        runOnUiThread {
            appWebView?.evaluateJavascript(
                "window.__bookragModelImportProgress?.($progress)",
                null
            )
        }
    }

    private fun notifyImportResult(result: String) {
        runOnUiThread {
            appWebView?.evaluateJavascript(
                "window.__bookragModelImportFinished?.($result)",
                null
            )
        }
    }

    private class ModelImportBridge(private val activity: MainActivity) {
        @JavascriptInterface
        fun currentModelPath(): String = activity.currentModelPath()

        @JavascriptInterface
        fun chooseModel() {
            activity.runOnUiThread { activity.chooseModelFile() }
        }

        @JavascriptInterface
        fun downloadModel() {
            activity.downloadModelFile()
        }

        @JavascriptInterface
        fun cancelModelDownload() {
            activity.cancelModelDownload()
        }

        @JavascriptInterface
        fun databasePath(): String = activity.databasePath()

        @JavascriptInterface
        fun choosePdf() {
            activity.runOnUiThread { activity.choosePdfFile() }
        }

        // OCR contract for scanned pages. ML Kit text recognition is not
        // bundled in this build (the generated Gradle project has no ML Kit
        // dependency), so this reports unavailable and the Rust pipeline
        // skips image-only pages instead of failing the document.
        @JavascriptInterface
        fun ocrStatus(): String = "unavailable"
    }

    companion object {
        private const val REQUEST_MODEL = 9021
        private const val REQUEST_PDF = 9022
        private const val COPY_BUFFER_SIZE = 1024 * 1024
        private val GGUF_MAGIC = "GGUF".toByteArray(Charsets.US_ASCII)
        private const val MODEL_URL =
            "https://huggingface.co/DevQuasar-6/Qwen.Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/Qwen.Qwen2.5-VL-3B-Instruct.Q4_K_S.gguf?download=true"
        private const val MODEL_SIZE_BYTES = 1_834_383_744L
        private const val MODEL_SHA256 =
            "cda115e02a319c75bdd2ffe2599768d7e589b92efbbcb95c7524a4e5e1a52010"
    }
}
