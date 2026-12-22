package com.example.fakenewsdetection.audit

import com.example.fakenewsdetection.ml.resolveBufferSpecFromTensorShape
import java.io.File
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MlAdapterContractAuditTest {

    private val appDir: File = File(".").canonicalFile
    private val pkgRoot: File = File(appDir, "src/main/java/com/example/fakenewsdetection")

    @Test
    fun test_onnx_sdk_imports_are_confined_exclusively_to_single_ml_adapter() {
        val sdkRe = Regex("""org\.tensorflow\.lite|ai\.onnxruntime""")
        val matchingFiles = pkgRoot.walkTopDown()
            .filter { it.isFile && it.extension == "kt" }
            .filter { sdkRe.containsMatchIn(it.readText()) }
            .map { it.relativeTo(pkgRoot).path.replace(File.separatorChar, '/') }
            .toList()

        assertEquals(
            "Exactly 1 file in ml/ may import ai.onnxruntime/org.tensorflow.lite",
            listOf("ml/OnnxNewsAnalyzerEngine.kt"),
            matchingFiles
        )
        assertFalse(
            "Legacy OnnxSvmScorer.kt must be removed from root package",
            File(pkgRoot, "OnnxSvmScorer.kt").exists()
        )
    }

    @Test
    fun test_ml_adapter_uses_mutex_close_and_derives_buffer_size_from_tensor_metadata() {
        val adapterSrc = File(pkgRoot, "ml/OnnxNewsAnalyzerEngine.kt").readText()
        assertTrue("Adapter must implement NewsAnalyzerEngine", adapterSrc.contains(": NewsAnalyzerEngine"))
        assertTrue("Adapter must implement Closeable", adapterSrc.contains("Closeable"))
        assertTrue("Adapter must serialize inference with Mutex", adapterSrc.contains("Mutex()"))
        assertTrue("Adapter must guard inference with withLock", adapterSrc.contains("withLock"))
        assertTrue("Adapter must read inputInfo metadata", adapterSrc.contains("session.inputInfo"))
        assertTrue("Adapter must read TensorInfo shape", adapterSrc.contains("TensorInfo") && adapterSrc.contains("tensorInfo.shape"))
        assertTrue("Adapter must allocate buffer from metadata", adapterSrc.contains("FloatBuffer.allocate(spec.bufferElementCount)"))
        assertFalse("Adapter must not hardcode 100000 buffer size", adapterSrc.contains("100000"))
        assertFalse("Adapter must not hardcode 50000 buffer size", adapterSrc.contains("50000"))

        val dynamicBatchSpec = resolveBufferSpecFromTensorShape(longArrayOf(-1L, 128L))
        assertArrayEquals(longArrayOf(1L, 128L), dynamicBatchSpec.resolvedShape)
        assertEquals(128, dynamicBatchSpec.bufferElementCount)

        val fixedBatchSpec = resolveBufferSpecFromTensorShape(longArrayOf(1L, 25_000L))
        assertArrayEquals(longArrayOf(1L, 25_000L), fixedBatchSpec.resolvedShape)
        assertEquals(25_000, fixedBatchSpec.bufferElementCount)

        var invalidRejected = false
        try {
            resolveBufferSpecFromTensorShape(longArrayOf(1L, -1L))
        } catch (_: IllegalArgumentException) {
            invalidRejected = true
        }
        assertTrue("Invalid non-batch tensor dimension must be rejected", invalidRejected)
    }

    @Test
    fun test_runtime_version_pinned_and_domain_sealed_result_has_at_least_three_branches() {
        val catalogFile = File(appDir.parentFile, "gradle/libs.versions.toml")
        assertTrue("libs.versions.toml must exist", catalogFile.isFile)
        val catalogText = catalogFile.readText()
        val onnxVersionLine = catalogText.lines().firstOrNull { it.trim().startsWith("onnxruntime") }
        assertTrue("onnxruntime version must be declared in libs.versions.toml", onnxVersionLine != null)
        assertFalse("onnxruntime version must be pinned without '+'", requireNotNull(onnxVersionLine).contains("+"))

        val domainSrc = File(pkgRoot, "domain/DomainContracts.kt").readText()
        assertTrue("domain/ must declare sealed interface AnalysisOutcome", domainSrc.contains("sealed interface AnalysisOutcome"))
        val branchCount = Regex("""data class \w+\([^)]*\)\s*:\s*AnalysisOutcome""").findAll(domainSrc).count()
        assertTrue("AnalysisOutcome must declare >= 3 branches, found $branchCount", branchCount >= 3)
    }
}
