package com.example.fakenewsdetection.audit

import com.example.fakenewsdetection.FakeNewsClassifier
import com.example.fakenewsdetection.robustness.BoundedInputReader
import com.example.fakenewsdetection.robustness.DetectionController
import com.example.fakenewsdetection.robustness.DetectionUiState
import com.example.fakenewsdetection.robustness.FailureReason
import com.example.fakenewsdetection.robustness.InputValidationResult
import com.example.fakenewsdetection.robustness.NewsClassifierEngine
import com.example.fakenewsdetection.robustness.NewsInputValidator
import com.example.fakenewsdetection.robustness.UserErrorMapper
import java.io.IOException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AuditInputAndRecoveryTest {

    @Test
    fun audit_AND_07_03() {
        val engineCalls = AtomicInteger(0)
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                engineCalls.incrementAndGet()
                return FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 1.0, FakeNewsClassifier.ModelLanguage.ENGLISH)
            }
        }
        DetectionController(engine).use { controller ->
            val future = controller.submit("   ", "Some body")
            assertNull(future)
            assertEquals("Invalid input must never invoke classifier", 0, engineCalls.get())
            val err = controller.state as DetectionUiState.Error
            assertTrue(err.userMessage.contains("Judul"))
            assertFalse(err.canRetry)
        }
    }

    @Test
    fun audit_AND_07_04() {
        val validation = NewsInputValidator.validate("  Valid Title  ", "  Valid news body content  ")
        assertTrue(validation is InputValidationResult.Valid)
        val valid = validation as InputValidationResult.Valid
        assertEquals("Valid Title", valid.title)
        assertEquals("Valid news body content", valid.content)

        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult =
                FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 1.9, FakeNewsClassifier.ModelLanguage.ENGLISH)
        }
        DetectionController(engine).use { controller ->
            requireNotNull(controller.submit(valid.title, valid.content)).get(5, TimeUnit.SECONDS)
            assertTrue(controller.state is DetectionUiState.Success)
        }
    }

    @Test
    fun audit_AND_07_05() {
        val oversized = "A".repeat(BoundedInputReader.MAX_INPUT_CHARS + 50)
        val validation = NewsInputValidator.validate("Title", oversized)
        assertTrue(validation is InputValidationResult.Rejected)
        val rejected = validation as InputValidationResult.Rejected
        assertEquals(FailureReason.SIZE_LIMIT_EXCEEDED, rejected.reason)
        assertTrue(rejected.userMessage.contains("terlalu panjang"))
    }

    @Test
    fun audit_AND_07_06() {
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult =
                FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 1.0, FakeNewsClassifier.ModelLanguage.ENGLISH)
        }
        DetectionController(engine).use { controller ->
            controller.submit("", "") // triggers validation error
            assertTrue(controller.state is DetectionUiState.Error)

            controller.reset() // neutral reset clears error cleanly
            assertTrue(controller.state is DetectionUiState.Idle)

            requireNotNull(controller.submit("Clean Title", "Clean Content")).get(5, TimeUnit.SECONDS)
            assertTrue(controller.state is DetectionUiState.Success)
        }
    }

    @Test
    fun audit_AND_07_07() {
        val calls = AtomicInteger(0)
        val started = CountDownLatch(1)
        val release = CountDownLatch(1)

        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                calls.incrementAndGet()
                started.countDown()
                release.await(2, TimeUnit.SECONDS)
                return FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 1.5, FakeNewsClassifier.ModelLanguage.ENGLISH)
            }
        }

        DetectionController(engine).use { controller ->
            val first = controller.submit("Same Title", "Same Content")
            assertTrue(started.await(5, TimeUnit.SECONDS))
            val duplicate = controller.submit("Same Title", "Same Content")
            assertEquals("Duplicate submit for active input must return existing future", first, duplicate)
            release.countDown()
            requireNotNull(first).get(5, TimeUnit.SECONDS)

            assertEquals("Duplicate click must trigger only 1 inference", 1, calls.get())
            assertTrue(controller.state is DetectionUiState.Success)
        }
    }

    @Test
    fun audit_AND_07_10() {
        val allocatedTensor = AtomicBoolean(false)
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                allocatedTensor.set(true)
                return FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_FAKE, -1.0, FakeNewsClassifier.ModelLanguage.ENGLISH)
            }
        }
        DetectionController(engine, maxChars = 100).use { controller ->
            val future = controller.submit("Too Long", "X".repeat(200))
            assertNull(future)
            assertFalse("Rejected input must not trigger decode or tensor allocation", allocatedTensor.get())
            assertTrue(controller.state is DetectionUiState.Error)
        }
    }

    @Test
    fun audit_AND_12_04() {
        val attempt = AtomicInteger(0)
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                if (attempt.incrementAndGet() == 1) {
                    throw IOException("transient error on first input")
                }
                return FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 2.0, FakeNewsClassifier.ModelLanguage.ENGLISH)
            }
        }
        DetectionController(engine).use { controller ->
            requireNotNull(controller.submit("First", "Failing body")).get(5, TimeUnit.SECONDS)
            assertTrue(controller.state is DetectionUiState.Error)

            requireNotNull(controller.submit("Second", "Recovered body")).get(5, TimeUnit.SECONDS)
            val st = controller.state as DetectionUiState.Success
            assertEquals("REAL NEWS", st.labelText)
            assertEquals("Second|Recovered body", st.activeInputKey)
        }
    }

    @Test
    fun audit_AND_12_05() {
        val attempts = AtomicInteger(0)
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                if (attempts.incrementAndGet() == 1) {
                    error("temporary failure")
                }
                return FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 1.3, FakeNewsClassifier.ModelLanguage.ENGLISH)
            }
        }
        DetectionController(engine, maxRetries = 2).use { controller ->
            requireNotNull(controller.submit("Retry Title", "Retry Body")).get(5, TimeUnit.SECONDS)
            assertEquals(1, attempts.get())
            assertTrue((controller.state as DetectionUiState.Error).canRetry)

            requireNotNull(controller.retry()).get(5, TimeUnit.SECONDS)
            assertEquals("One retry action must trigger exactly one new attempt", 2, attempts.get())
            assertTrue(controller.state is DetectionUiState.Success)
        }
    }

    @Test
    fun audit_AND_12_06() {
        val attempts = AtomicInteger(0)
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                attempts.incrementAndGet()
                throw IOException("persistent failure")
            }
        }
        DetectionController(engine, maxRetries = 2).use { controller ->
            requireNotNull(controller.submit("Fail", "Always fails")).get(5, TimeUnit.SECONDS)
            requireNotNull(controller.retry()).get(5, TimeUnit.SECONDS)
            requireNotNull(controller.retry()).get(5, TimeUnit.SECONDS)

            val st = controller.state as DetectionUiState.Error
            assertFalse("Retry must stop at maxRetries", st.canRetry)
            assertEquals(2, st.retryCount)
            assertNull("Further retry beyond maxRetries must be ignored", controller.retry())
            assertEquals(3, attempts.get())
        }
    }

    @Test
    fun audit_AND_12_07() {
        val firstStarted = CountDownLatch(1)
        val allowFirstComplete = CountDownLatch(1)
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                if (title == "Expired") {
                    firstStarted.countDown()
                    allowFirstComplete.await(2, TimeUnit.SECONDS)
                    return FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 1.0, FakeNewsClassifier.ModelLanguage.ENGLISH)
                }
                throw IOException("current request failed")
            }
        }
        DetectionController(engine, maxQueuedInferences = 2).use { controller ->
            controller.submit("Expired", "Old text")
            assertTrue(firstStarted.await(5, TimeUnit.SECONDS))

            val f2 = controller.submit("Current", "New text")
            allowFirstComplete.countDown()
            requireNotNull(f2).get(5, TimeUnit.SECONDS)

            val err = controller.state as DetectionUiState.Error
            assertEquals("Current|New text", err.activeInputKey)
            assertTrue(err.recoveryAction.isNotBlank())
        }
    }

    @Test
    fun audit_AND_12_08() {
        val errors = listOf(
            IOException(
                "java.io.FileNotFoundException: /data/user/0/com.example.fakenewsdetection/files/model.onnx " +
                    "at com.example.Main.run(Main.kt:42)"
            ),
            SecurityException("Permission denied on /storage/emulated/0/Download/secret.txt"),
            RuntimeException("NullPointerException at C:\\Users\\Acer\\secret\\file.kt:99")
        )
        for (err in errors) {
            val safe = UserErrorMapper.toSafeMessage(err)
            assertTrue(safe.isNotBlank())
            assertFalse(safe.contains("/data/user/"))
            assertFalse(safe.contains("/storage/"))
            assertFalse(safe.contains("C:\\"))
            assertFalse(safe.contains("at com."))
            assertFalse(safe.contains("Exception"))
        }
    }

    @Test
    fun audit_AND_12_09() {
        val offlineEngine = object : NewsClassifierEngine {
            override val isOfflineOnly: Boolean = true
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult =
                FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_FAKE, -2.1, FakeNewsClassifier.ModelLanguage.ENGLISH)
        }
        DetectionController(offlineEngine).use { controller ->
            assertTrue(controller.isOfflineOnly)
            requireNotNull(controller.submit("Offline headline", "Offline local inference body")).get(5, TimeUnit.SECONDS)
            val success = controller.state as DetectionUiState.Success
            assertEquals("FAKE NEWS", success.labelText)
        }
    }
}
