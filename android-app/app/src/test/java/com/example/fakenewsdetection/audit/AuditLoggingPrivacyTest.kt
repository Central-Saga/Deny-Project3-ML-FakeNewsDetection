package com.example.fakenewsdetection.audit

import com.example.fakenewsdetection.TextPreprocessor
import com.example.fakenewsdetection.core.AppLogger
import com.example.fakenewsdetection.core.DispatcherProvider
import com.example.fakenewsdetection.data.DefaultNewsAnalysisRepository
import com.example.fakenewsdetection.domain.ClassifyNewsUseCase
import com.example.fakenewsdetection.domain.DetectedNewsLanguage
import com.example.fakenewsdetection.domain.HistoryEntry
import com.example.fakenewsdetection.domain.HistoryRepository
import com.example.fakenewsdetection.domain.NewsAnalyzerEngine
import com.example.fakenewsdetection.domain.NewsClassification
import com.example.fakenewsdetection.domain.NewsLabel
import com.example.fakenewsdetection.robustness.RedactingDiagnosticLogger
import com.example.fakenewsdetection.ui.detect.DetectUiState
import com.example.fakenewsdetection.ui.detect.DetectViewModel
import java.io.File
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flowOf
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLog

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class AuditLoggingPrivacyTest {

    private val appDir: File = File(".").canonicalFile
    private val pkgRoot: File = File(appDir, "src/main/java/com/example/fakenewsdetection")

    private val immediateDispatchers = object : DispatcherProvider {
        override val main: CoroutineDispatcher = Dispatchers.Unconfined
        override val default: CoroutineDispatcher = Dispatchers.Unconfined
        override val io: CoroutineDispatcher = Dispatchers.Unconfined
    }

    @After
    fun tearDown() {
        AppLogger.debugEnabledOverride = true
        ShadowLog.clear()
    }

    @Test
    fun audit_AND_10_08() {
        ShadowLog.clear()
        val sentinel = "SENTINEL_USER_TEXT_PRIVACY_987654"
        val userEmail = listOf("private.reader", "example.invalid").joinToString("@")
        val diagnosticLogger = RedactingDiagnosticLogger(
            sink = { line -> AppLogger.i("FakeNewsDetection", line) },
            extraSensitiveMarkers = setOf(sentinel)
        )

        val engine = object : NewsAnalyzerEngine {
            override fun analyze(title: String, content: String): NewsClassification {
                diagnosticLogger.log("DetectFlow", "title=$title contact=$userEmail status=ok")
                return NewsClassification(NewsLabel.REAL, 1.4, DetectedNewsLanguage.ENGLISH)
            }
        }
        val historyRepo = object : HistoryRepository {
            override fun observeHistory(): Flow<List<HistoryEntry>> = flowOf(emptyList())
            override suspend fun getHistory(): List<HistoryEntry> = emptyList()
            override suspend fun saveRecord(title: String, content: String, prediction: String, score: Double) = Unit
            override suspend fun deleteRecord(id: Long) = Unit
            override suspend fun clearHistory() = Unit
        }
        val vm = DetectViewModel(
            classifyNewsUseCase = ClassifyNewsUseCase(DefaultNewsAnalysisRepository(engine, immediateDispatchers), historyRepo),
            dispatchers = immediateDispatchers
        )
        vm.onTitleChanged("Headline $sentinel")
        vm.onContentChanged("Body containing $sentinel and $userEmail")
        vm.onAnalyzeClicked()

        assertTrue(vm.uiState.value is DetectUiState.Success)
        val logs = ShadowLog.getLogs()
        assertTrue(logs.none { it.msg.contains(sentinel) })
        assertTrue(logs.none { it.msg.contains(userEmail) })

        val directLogRe = Regex("""\bLog\.(v|d|i|w|e|wtf)\s*\(|\bprintln\s*\(|import\s+android\.util\.Log\b""")
        val outsideCoreViolations = pkgRoot.walkTopDown()
            .filter { file ->
                file.isFile &&
                    file.extension == "kt" &&
                    !file.path.contains("${File.separator}core${File.separator}")
            }
            .flatMap { file ->
                file.readLines().mapIndexedNotNull { idx, raw ->
                    val code = raw.substringBefore("//")
                    if (directLogRe.containsMatchIn(code)) "${file.name}:${idx + 1}: ${code.trim()}" else null
                }.asSequence()
            }
            .toList()
        assertEquals(
            "0 direct Log.*/println( calls allowed outside core/: $outsideCoreViolations",
            emptyList<String>(),
            outsideCoreViolations
        )
    }

    @Test
    fun audit_TXT_03_10() {
        ShadowLog.clear()
        val marker = "TOK_SENTINEL_MARKER_424242"
        val sinkCapture = mutableListOf<String>()
        val diagnosticLogger = RedactingDiagnosticLogger(
            sink = { line ->
                sinkCapture.add(line)
                AppLogger.i("TokenizerAudit", line)
            },
            extraSensitiveMarkers = setOf(marker, marker.lowercase())
        )

        val rawSamples = listOf(
            "BREAKING $marker 2026 https://news.example.com",
            "Berita terbaru $marker dengan angka 12345 dan tanda baca..."
        )
        for (sample in rawSamples) {
            val cleanedEn = TextPreprocessor.cleanEnglishText(sample)
            val wordCounts = TextPreprocessor.englishWordCounts(cleanedEn, emptySet())
            val charCounts = TextPreprocessor.englishCharCounts(cleanedEn)
            val cleanedId = TextPreprocessor.cleanIndonesianText(sample)
            assertTrue(wordCounts.isNotEmpty())
            assertTrue(charCounts.isNotEmpty())
            assertTrue(cleanedId.isNotEmpty())
            diagnosticLogger.log("Tokenizer", "tokens=${wordCounts.size} sample=$sample")
        }

        val logs = ShadowLog.getLogs()
        assertTrue(logs.none { it.msg.contains(marker, ignoreCase = true) })
        assertTrue(sinkCapture.none { it.contains(marker, ignoreCase = true) })

        val preprocessorSrc = File(pkgRoot, "TextPreprocessor.kt").readText()
        assertFalse("TextPreprocessor must not import android.util.Log", preprocessorSrc.contains("android.util.Log"))
        assertFalse("TextPreprocessor must not call Log.*", Regex("""\bLog\.""").containsMatchIn(preprocessorSrc))
        assertFalse("TextPreprocessor must not call println(", preprocessorSrc.contains("println("))
    }

    @Test
    fun test_release_logging_disabled_via_buildconfig_and_proguard_assumenosideeffects() {
        val appLoggerSrc = File(pkgRoot, "core/AppLogger.kt").readText()
        assertTrue("AppLogger must gate on BuildConfig.DEBUG", appLoggerSrc.contains("BuildConfig.DEBUG"))

        val buildGradleSrc = File(appDir, "build.gradle.kts").readText()
        assertTrue("app/build.gradle.kts must enable buildConfig = true", buildGradleSrc.contains("buildConfig = true"))

        val proguardSrc = File(appDir, "proguard-rules.pro").readText()
        assertTrue(
            "proguard-rules.pro must declare -assumenosideeffects class android.util.Log",
            proguardSrc.contains("-assumenosideeffects class android.util.Log")
        )

        ShadowLog.clear()
        AppLogger.debugEnabledOverride = false
        AppLogger.d("ReleaseGate", "debug message should be suppressed")
        AppLogger.i("ReleaseGate", "info message should be suppressed")
        AppLogger.w("ReleaseGate", "warn message should be suppressed")
        AppLogger.e("ReleaseGate", "error message should be suppressed")

        assertTrue("No logs may be emitted when release/non-debug mode is active", ShadowLog.getLogs().isEmpty())
    }
}
