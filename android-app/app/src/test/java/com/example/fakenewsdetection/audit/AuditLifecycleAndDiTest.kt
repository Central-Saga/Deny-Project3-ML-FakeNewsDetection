package com.example.fakenewsdetection.audit

import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import androidx.lifecycle.Lifecycle
import androidx.test.core.app.ActivityScenario
import com.example.fakenewsdetection.FakeNewsClassifier
import com.example.fakenewsdetection.MainActivity
import com.example.fakenewsdetection.R
import com.example.fakenewsdetection.robustness.BoundedInputReader
import com.example.fakenewsdetection.robustness.DetectionController
import com.example.fakenewsdetection.robustness.DetectionUiState
import com.example.fakenewsdetection.robustness.FailureReason
import com.example.fakenewsdetection.robustness.NewsClassifierEngine
import com.example.fakenewsdetection.robustness.ReadResult
import com.example.fakenewsdetection.robustness.RedactingDiagnosticLogger
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.ByteArrayInputStream
import java.io.IOException
import java.io.InputStream
import java.util.concurrent.TimeUnit

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class AuditLifecycleAndDiTest {

    @Test
    fun audit_AND_01_10() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            assertEquals(Lifecycle.State.RESUMED, scenario.state)
            scenario.onActivity { activity ->
                assertNotNull(activity.findViewById<EditText>(R.id.edtTitle))
                assertNotNull(activity.findViewById<EditText>(R.id.edtContent))
                assertNotNull(activity.findViewById<Button>(R.id.btnDetect))
                assertEquals(View.GONE, activity.findViewById<LinearLayout>(R.id.resultContainer).visibility)
            }
        }
    }

    @Test
    fun audit_AND_02_10() {
        val fakeEngine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                return FakeNewsClassifier.PredictionResult(
                    label = FakeNewsClassifier.LABEL_REAL,
                    score = 1.75,
                    language = FakeNewsClassifier.ModelLanguage.ENGLISH
                )
            }
        }
        DetectionController(fakeEngine).use { controller ->
            val future = controller.submit("Budget bill passed", "Lawmakers approved the annual federal budget.")
            assertNotNull(future)
            future!!.get(5, TimeUnit.SECONDS)

            val st = controller.state
            assertTrue("Expected Success state without Activity/ONNX", st is DetectionUiState.Success)
            val success = st as DetectionUiState.Success
            assertEquals("REAL NEWS", success.labelText)
            assertEquals(1.75, success.result.score, 1e-6)
        }
    }

    @Test
    fun audit_AND_03_08() {
        val failingStream = object : InputStream() {
            override fun read(): Int = throw IOException("simulated disk failure")
        }
        val ioResult = BoundedInputReader.readStream(failingStream)
        assertTrue(ioResult is ReadResult.Failure)
        assertEquals(FailureReason.IO_ERROR, (ioResult as ReadResult.Failure).reason)

        val invalidUtf8 = ByteArrayInputStream(byteArrayOf(0xFF.toByte(), 0xFE.toByte(), 0x80.toByte()))
        val decodeResult = BoundedInputReader.readStream(invalidUtf8)
        assertTrue(decodeResult is ReadResult.Failure)
        assertEquals(FailureReason.DECODE_ERROR, (decodeResult as ReadResult.Failure).reason)
    }

    @Test
    fun audit_AND_03_09() {
        val emptyResult = BoundedInputReader.readStream(ByteArrayInputStream(ByteArray(0)))
        val whitespaceResult = BoundedInputReader.readStream(ByteArrayInputStream("   \n\t  ".toByteArray()))
        val failingResult = BoundedInputReader.readStream(object : InputStream() {
            override fun read(): Int = throw IOException("read error")
        })

        assertEquals(ReadResult.Empty, emptyResult)
        assertEquals(ReadResult.Empty, whitespaceResult)
        assertTrue(failingResult is ReadResult.Failure)
        assertFalse(emptyResult == failingResult)
    }

    @Test
    fun audit_AND_03_10() {
        val maxBytes = 64
        var totalBytesPulled = 0
        val oversizedStream = object : InputStream() {
            override fun read(): Int {
                totalBytesPulled++
                return 'A'.code
            }
        }
        val res = BoundedInputReader.readStream(oversizedStream, maxBytes = maxBytes)
        assertTrue(res is ReadResult.Failure)
        assertEquals(FailureReason.SIZE_LIMIT_EXCEEDED, (res as ReadResult.Failure).reason)
        assertTrue("Stream read must stop promptly at limit", totalBytesPulled <= maxBytes + 1)

        val validRes = BoundedInputReader.readStream(ByteArrayInputStream("Valid article text".toByteArray()), maxBytes = maxBytes)
        assertTrue(validRes is ReadResult.Success)
        assertEquals(18, (validRes as ReadResult.Success).bytesRead)
    }

    @Test
    fun audit_AND_04_10() {
        val sentinelScore = -9.8765
        val sentinelFake = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                return FakeNewsClassifier.PredictionResult(
                    label = FakeNewsClassifier.LABEL_FAKE,
                    score = sentinelScore,
                    language = FakeNewsClassifier.ModelLanguage.ENGLISH
                )
            }
        }
        DetectionController(sentinelFake).use { controller ->
            controller.submit("Sentinel title", "Sentinel content body")!!.get(5, TimeUnit.SECONDS)
            val success = controller.state as DetectionUiState.Success
            assertEquals(sentinelScore, success.result.score, 1e-9)
            assertEquals(FakeNewsClassifier.LABEL_FAKE, success.result.label)
            assertEquals("FAKE NEWS", success.labelText)
        }
    }

    @Test
    fun audit_AND_08_02() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                val primaryButtons = listOf<Button>(
                    activity.findViewById(R.id.btnDetect),
                    activity.findViewById(R.id.btnHistory),
                    activity.findViewById(R.id.btnReset)
                )
                for (btn in primaryButtons) {
                    val hasLabel = !btn.text.isNullOrBlank() || !btn.contentDescription.isNullOrBlank()
                    assertTrue("Button ${btn.id} must have accessible label", hasLabel)
                }

                val inputs = listOf<EditText>(
                    activity.findViewById(R.id.edtTitle),
                    activity.findViewById(R.id.edtContent)
                )
                for (edt in inputs) {
                    val hasHintOrDesc = !edt.hint.isNullOrBlank() || !edt.contentDescription.isNullOrBlank()
                    assertTrue("EditText ${edt.id} must have accessible hint or contentDescription", hasHintOrDesc)
                }

                val navContainers = listOf<LinearLayout>(
                    activity.findViewById(R.id.navHome),
                    activity.findViewById(R.id.navDetection),
                    activity.findViewById(R.id.navHistory),
                    activity.findViewById(R.id.navGuide)
                )
                for (nav in navContainers) {
                    val hasTextChild = (0 until nav.childCount).any { idx ->
                        val child = nav.getChildAt(idx)
                        child is TextView && !child.text.isNullOrBlank()
                    }
                    assertTrue("Nav item ${nav.id} must expose accessible text or contentDescription", hasTextChild || !nav.contentDescription.isNullOrBlank())
                }
            }
        }
    }

    @Test
    fun audit_AND_13_08() {
        val captured = mutableListOf<String>()
        val sentinelSecret = "TOP_SECRET_SENTINEL_9941"
        val logger = RedactingDiagnosticLogger(
            sink = { captured.add(it) },
            extraSensitiveMarkers = setOf(sentinelSecret)
        )
        logger.log(
            "Audit",
            "User private.user@example.com phone +62-812-3456-7890 token Bearer abc.def.123 " +
                "path /data/user/0/com.example/files/secret.txt marker $sentinelSecret"
        )

        assertEquals(1, captured.size)
        val line = captured.single()
        assertFalse(line.contains("private.user@example.com"))
        assertFalse(line.contains("+62-812-3456-7890"))
        assertFalse(line.contains("abc.def.123"))
        assertFalse(line.contains("/data/user/0/com.example/files/secret.txt"))
        assertFalse(line.contains(sentinelSecret))
        assertTrue(line.contains("[REDACTED_EMAIL]"))
        assertTrue(line.contains("[REDACTED]"))
    }
}
