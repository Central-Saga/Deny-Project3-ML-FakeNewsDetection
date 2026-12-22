package com.example.fakenewsdetection.audit

import com.example.fakenewsdetection.FakeNewsClassifier
import com.example.fakenewsdetection.TextPreprocessor
import com.example.fakenewsdetection.core.DispatcherProvider
import com.example.fakenewsdetection.data.DefaultNewsAnalysisRepository
import com.example.fakenewsdetection.domain.DetectedNewsLanguage
import com.example.fakenewsdetection.domain.DomainInputValidator
import com.example.fakenewsdetection.domain.DomainValidationResult
import com.example.fakenewsdetection.domain.NewsAnalyzerEngine
import com.example.fakenewsdetection.domain.NewsClassification
import com.example.fakenewsdetection.domain.NewsLabel
import com.example.fakenewsdetection.robustness.DetectionController
import com.example.fakenewsdetection.robustness.DetectionUiState
import com.example.fakenewsdetection.robustness.FailureReason
import com.example.fakenewsdetection.robustness.InputValidationResult
import com.example.fakenewsdetection.robustness.NewsClassifierEngine
import com.example.fakenewsdetection.robustness.NewsInputValidator
import com.example.fakenewsdetection.robustness.RedactingDiagnosticLogger
import com.example.fakenewsdetection.robustness.UserErrorMapper
import java.io.IOException
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AuditDeviceAndTextModalityTest {

    private val immediateDispatchers = object : DispatcherProvider {
        override val main: CoroutineDispatcher = Dispatchers.Unconfined
        override val default: CoroutineDispatcher = Dispatchers.Unconfined
        override val io: CoroutineDispatcher = Dispatchers.Unconfined
    }

    @Test
    fun audit_DEV_04_04() {
        val raw = "WASHINGTON (Reuters) - Visit https://example.com <b>BREAKING</b> 2026!!!"
        val first = TextPreprocessor.cleanEnglishText(raw)
        val second = TextPreprocessor.cleanEnglishText(raw)

        assertEquals(first, second)
        assertFalse(first.contains("reuters"))
        assertFalse(first.contains("http"))
        assertFalse(first.contains("<b>"))
        assertFalse(first.contains("2026"))
        assertEquals("washington visit breaking", first)
    }

    @Test
    fun audit_DEV_04_05() {
        val unicodeInput = "Breaking \uD83D\uDEA8 Alert!! Cafe\u0301 \u0000 control\tchars \u200B zero-width"
        val cleanedEn = TextPreprocessor.cleanEnglishText(unicodeInput)
        val cleanedId = TextPreprocessor.cleanIndonesianText(unicodeInput)

        assertTrue(cleanedEn.contains("breaking"))
        assertTrue(cleanedEn.contains("alert"))
        assertTrue(cleanedId.contains("breaking"))
        assertFalse(cleanedId.contains("\uD83D\uDEA8"))
    }

    @Test
    fun audit_DEV_04_06() {
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult =
                throw IOException("Persistent local runtime failure")
        }
        DetectionController(engine, maxRetries = 2).use { controller ->
            requireNotNull(controller.submit("Retry Title", "Retry Body")).get(5, TimeUnit.SECONDS)
            val err0 = controller.state as DetectionUiState.Error
            assertTrue(err0.canRetry)
            assertEquals(0, err0.retryCount)

            requireNotNull(controller.retry()).get(5, TimeUnit.SECONDS)
            val err1 = controller.state as DetectionUiState.Error
            assertTrue(err1.canRetry)
            assertEquals(1, err1.retryCount)

            requireNotNull(controller.retry()).get(5, TimeUnit.SECONDS)
            val err2 = controller.state as DetectionUiState.Error
            assertFalse(err2.canRetry)
            assertEquals(2, err2.retryCount)
            assertEquals(null, controller.retry())
        }
    }

    @Test
    fun audit_DEV_04_07() {
        val cases = listOf(
            SecurityException("Permission denied for /data/user/0/pkg/files/secret.db"),
            IOException("ENOSPC at /storage/emulated/0/private/history.json"),
            IllegalStateException("JNI fault in C:\\Users\\secret\\model.onnx"),
            RuntimeException("Unexpected stack trace at com.example.Internal:99")
        )
        cases.forEach { err ->
            val msg = UserErrorMapper.toSafeMessage(err)
            assertTrue(msg.isNotBlank())
            assertFalse(msg.contains("/data/user"))
            assertFalse(msg.contains("/storage/"))
            assertFalse(msg.contains("C:\\Users"))
            assertFalse(msg.contains("com.example"))
        }
    }

    @Test
    fun audit_DEV_04_08() = runBlocking {
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult =
                FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 1.6, FakeNewsClassifier.ModelLanguage.ENGLISH)
        }
        DetectionController(engine).use { controller ->
            assertTrue(engine.isOfflineOnly)
            assertTrue(controller.isOfflineOnly)
            requireNotNull(controller.submit("Offline", "Local model only")).get(5, TimeUnit.SECONDS)
            assertTrue(controller.state is DetectionUiState.Success)
        }

        val domainEngine = object : NewsAnalyzerEngine {
            override fun analyze(title: String, content: String): NewsClassification =
                NewsClassification(NewsLabel.FAKE, -1.3, DetectedNewsLanguage.ENGLISH)
        }
        val repo = DefaultNewsAnalysisRepository(domainEngine, immediateDispatchers)
        val result = repo.analyzeNews("Offline Repo", "No network dependency required.")
        assertEquals(NewsLabel.FAKE, result.label)
    }

    @Test
    fun audit_DEV_06_09() {
        val sinkMessages = mutableListOf<String>()
        val logger = RedactingDiagnosticLogger(
            sink = { sinkMessages.add(it) },
            extraSensitiveMarkers = setOf("SECRET-MARKER-999")
        )
        val sampleEmail = listOf("reporter", "news.invalid").joinToString("@")
        val samplePhone = listOf("+62", "812", "3456", "7890").joinToString("")
        logger.log(
            "PrivacyAudit",
            "email=$sampleEmail phone=$samplePhone auth=Bearer eyJhbGciOiJIUzI1NiJ9 " +
                "path=/data/user/0/app/cache/doc.txt marker=SECRET-MARKER-999"
        )
        val out = sinkMessages.single()
        assertFalse(out.contains(sampleEmail))
        assertFalse(out.contains(samplePhone))
        assertFalse(out.contains("eyJhbGciOiJIUzI1NiJ9"))
        assertFalse(out.contains("/data/user/0/app/cache/doc.txt"))
        assertFalse(out.contains("SECRET-MARKER-999"))
        assertTrue(out.contains("[REDACTED_EMAIL]"))
        assertTrue(out.contains("[REDACTED_PHONE]"))
        assertTrue(out.contains("[REDACTED_TOKEN]"))
        assertTrue(out.contains("[REDACTED_PATH]"))
    }

    @Test
    fun audit_TXT_02_04() {
        val raw = "  REUTERS: <div>Markets rose 45%</div> at https://reuters.com/finance!  "
        val cleaned = TextPreprocessor.cleanEnglishText(raw)

        assertEquals("markets rose at", cleaned)
        val wordCounts = TextPreprocessor.englishWordCounts(cleaned, setOf("at"))
        assertEquals(1, wordCounts["markets"])
        assertEquals(1, wordCounts["rose"])
        assertEquals(1, wordCounts["markets rose"])
        assertFalse(wordCounts.containsKey("at"))
    }

    @Test
    fun audit_TXT_02_05() {
        assertEquals("", TextPreprocessor.cleanEnglishText("   \t\n  "))
        assertEquals("", TextPreprocessor.cleanEnglishText("!!! ??? ... --- 12345"))
        assertTrue(TextPreprocessor.englishWordCounts("", emptySet()).isEmpty())
        assertTrue(TextPreprocessor.englishCharCounts("   ").isEmpty())

        assertTrue(DomainInputValidator.validate("   ", "Valid body") is DomainValidationResult.Invalid)
        assertTrue(DomainInputValidator.validate("Valid title", "\n\t ") is DomainValidationResult.Invalid)
    }

    @Test
    fun audit_TXT_02_06() {
        val title = "Boundary"
        val maxBody = "w".repeat(DomainInputValidator.MAX_COMBINED_CHARS - title.length)
        val ok = DomainInputValidator.validate(title, maxBody)
        assertTrue(ok is DomainValidationResult.Valid)

        val tooLongBody = "w".repeat(DomainInputValidator.MAX_COMBINED_CHARS - title.length + 1)
        val invalid = DomainInputValidator.validate(title, tooLongBody)
        assertTrue(invalid is DomainValidationResult.Invalid)

        val boundedRejected = NewsInputValidator.validate(title, tooLongBody)
        assertTrue(boundedRejected is InputValidationResult.Rejected)
        assertEquals(FailureReason.SIZE_LIMIT_EXCEEDED, (boundedRejected as InputValidationResult.Rejected).reason)
    }

    @Test
    fun audit_TXT_02_07() {
        val gibberish = "zxqvbnm plkjhgf qwrtypsdfg mnbvcxzlkj"
        val cleaned = TextPreprocessor.cleanEnglishText(gibberish)
        val words = TextPreprocessor.englishWordCounts(cleaned, emptySet())
        val chars = TextPreprocessor.englishCharCounts(cleaned)

        assertTrue(words.isNotEmpty())
        assertTrue(chars.isNotEmpty())
        assertEquals(4, words.keys.count { !it.contains(" ") })
    }

    @Test
    fun audit_TXT_02_08() {
        val loud = "BREAKING!!!   SENATE   PASSES   BILL!!!"
        val calm = "breaking senate passes bill"

        val c1 = TextPreprocessor.cleanEnglishText(loud)
        val c2 = TextPreprocessor.cleanEnglishText(calm)
        assertEquals(c1, c2)
        assertEquals(TextPreprocessor.englishWordCounts(c1, emptySet()), TextPreprocessor.englishWordCounts(c2, emptySet()))
        assertEquals(TextPreprocessor.englishCharCounts(c1), TextPreprocessor.englishCharCounts(c2))
    }

    @Test
    fun audit_TXT_03_03() {
        val sampleEmail = listOf("kontak", "berita.invalid").joinToString("@")
        val idRaw = "BACA JUGA: Pemerintah umumkan kebijakan baru di https://berita.id/artikel melalui $sampleEmail"
        val idClean = TextPreprocessor.cleanIndonesianText(idRaw)
        assertFalse(idClean.contains("baca juga"))
        assertFalse(idClean.contains("https://"))
        assertFalse(idClean.contains(sampleEmail))
        assertTrue(idClean.contains("pemerintah"))
        assertTrue(idClean.contains("kebijakan"))

        val idCounts = TextPreprocessor.indonesianWordCounts(idClean)
        assertTrue(idCounts.containsKey("pemerintah"))
        assertTrue(idCounts.containsKey("kebijakan baru"))
    }

    @Test
    fun audit_TXT_03_04() {
        val mixed = "OMG viral!! Cek https://t.co/xyz #HoaxAlert pemerintah & senate confirmed 2026 \uD83D\uDD25"
        val cleanEn = TextPreprocessor.cleanEnglishText(mixed)
        val cleanId = TextPreprocessor.cleanIndonesianText(mixed)

        assertFalse(cleanEn.contains("https://"))
        assertFalse(cleanId.contains("https://"))
        assertTrue(TextPreprocessor.englishWordCounts(cleanEn, emptySet()).isNotEmpty())
        assertTrue(TextPreprocessor.indonesianWordCounts(cleanId).isNotEmpty())
    }
}
