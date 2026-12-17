package com.example.fakenewsdetection.audit

import com.example.fakenewsdetection.core.DispatcherProvider
import com.example.fakenewsdetection.data.DefaultNewsAnalysisRepository
import com.example.fakenewsdetection.domain.ClassifyNewsUseCase
import com.example.fakenewsdetection.domain.DetectedNewsLanguage
import com.example.fakenewsdetection.domain.HistoryEntry
import com.example.fakenewsdetection.domain.HistoryRepository
import com.example.fakenewsdetection.domain.NewsAnalysisRepository
import com.example.fakenewsdetection.domain.NewsAnalyzerEngine
import com.example.fakenewsdetection.domain.NewsClassification
import com.example.fakenewsdetection.domain.NewsLabel
import com.example.fakenewsdetection.ui.detect.DetectUiState
import com.example.fakenewsdetection.ui.detect.DetectViewModel
import java.io.File
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CoroutineStructuredConcurrencyAuditTest {

    private val immediateDispatchers = object : DispatcherProvider {
        override val main: CoroutineDispatcher = Dispatchers.Unconfined
        override val default: CoroutineDispatcher = Dispatchers.Unconfined
        override val io: CoroutineDispatcher = Dispatchers.Unconfined
    }

    private fun mainKotlinFiles(): List<File> {
        val candidates = listOf(
            File("src/main/java/com/example/fakenewsdetection"),
            File("app/src/main/java/com/example/fakenewsdetection"),
            File("android-app/app/src/main/java/com/example/fakenewsdetection")
        )
        val root = candidates.firstOrNull { it.isDirectory }
            ?: error("Could not locate main Kotlin source root from ${File(".").absolutePath}")
        return root.walkTopDown().filter { it.isFile && it.extension == "kt" }.toList()
    }

    @Test
    fun test_zero_unowned_coroutines_blocking_or_raw_threads_in_main_sources() {
        val files = mainKotlinFiles()
        assertTrue("Expected production Kotlin files", files.isNotEmpty())

        val forbiddenPatterns = listOf(
            Regex("""\bGlobalScope\b"""),
            Regex("""\brunBlocking\b"""),
            Regex("""\bThread\.sleep\b"""),
            Regex("""\bThread\s*\("""),
            Regex("""\bExecutors\."""),
            Regex("""\bExecutorService\b"""),
            Regex("""\bCoroutineScope\s*\("""),
            Regex("""\bAsyncTask\b""")
        )

        val violations = mutableListOf<String>()
        files.forEach { file ->
            file.readLines().forEachIndexed { idx, rawLine ->
                val line = rawLine.substringBefore("//")
                forbiddenPatterns.forEach { pattern ->
                    if (pattern.containsMatchIn(line)) {
                        violations.add("${file.name}:${idx + 1} matched ${pattern.pattern}: ${line.trim()}")
                    }
                }
            }
        }

        assertEquals(
            "Production sources must have 0 GlobalScope/runBlocking/Thread.sleep/raw Thread/Executors: $violations",
            0,
            violations.size
        )
    }

    @Test
    fun test_all_screen_viewmodels_own_async_work_with_viewModelScope() {
        val files = mainKotlinFiles()
        val expectedViewModels = listOf(
            "HomeViewModel.kt",
            "DetectViewModel.kt",
            "HistoryViewModel.kt",
            "GuideViewModel.kt"
        )

        expectedViewModels.forEach { fileName ->
            val vmFile = files.firstOrNull { it.name == fileName }
            assertTrue("Expected ViewModel file $fileName to exist", vmFile != null)
            val text = requireNotNull(vmFile).readText()
            assertTrue("$fileName must use viewModelScope", text.contains("viewModelScope"))
            assertFalse("$fileName must not use GlobalScope", text.contains("GlobalScope"))
            assertFalse("$fileName must not create standalone CoroutineScope", text.contains("CoroutineScope("))
        }
    }

    @Test
    fun test_suspend_catch_blocks_always_rethrow_cancellation_exception() = runBlocking {
        val files = mainKotlinFiles()
        val coroutineFiles = files.filter { file ->
            val content = file.readText()
            content.contains("suspend fun") || content.contains("viewModelScope")
        }
        assertTrue("Expected coroutine-bearing files in src/main", coroutineFiles.isNotEmpty())

        val unsafeFiles = mutableListOf<String>()
        coroutineFiles.forEach { file ->
            val text = file.readText()
            val hasGenericCatch = Regex("""catch\s*\([^)]*:\s*(Exception|Throwable)\s*\)""").containsMatchIn(text)
            val hasRunCatching = text.contains("runCatching")
            if (hasRunCatching) {
                unsafeFiles.add("${file.name}: uses runCatching in coroutine file")
            }
            if (hasGenericCatch && !text.contains("CancellationException")) {
                unsafeFiles.add("${file.name}: catches Exception/Throwable without rethrowing CancellationException")
            }
        }
        assertEquals("All coroutine catch blocks must rethrow CancellationException: $unsafeFiles", 0, unsafeFiles.size)

        val cancellingEngine = object : NewsAnalyzerEngine {
            override fun analyze(title: String, content: String): NewsClassification = throw CancellationException("Simulated cancellation")
        }
        val repo = DefaultNewsAnalysisRepository(cancellingEngine, immediateDispatchers)
        var repoCancelled = false
        try {
            repo.analyzeNews("Title", "Body")
        } catch (_: CancellationException) {
            repoCancelled = true
        }
        assertTrue("DefaultNewsAnalysisRepository must propagate CancellationException", repoCancelled)

        val cancellingHistoryRepo = object : HistoryRepository {
            override fun observeHistory(): Flow<List<HistoryEntry>> = flowOf(emptyList())
            override suspend fun getHistory(): List<HistoryEntry> = emptyList()
            override suspend fun saveRecord(title: String, content: String, prediction: String, score: Double): Unit =
                throw CancellationException("Simulated save cancellation")
            override suspend fun deleteRecord(id: Long) = Unit
            override suspend fun clearHistory() = Unit
        }
        val okAnalysisRepo = object : NewsAnalysisRepository {
            override suspend fun analyzeNews(title: String, content: String): NewsClassification = NewsClassification(
                label = NewsLabel.REAL,
                score = 1.5,
                language = DetectedNewsLanguage.ENGLISH
            )
        }
        val useCase = ClassifyNewsUseCase(okAnalysisRepo, cancellingHistoryRepo)
        var useCaseCancelled = false
        try {
            useCase.execute("Title", "Body")
        } catch (_: CancellationException) {
            useCaseCancelled = true
        }
        assertTrue("ClassifyNewsUseCase must rethrow CancellationException", useCaseCancelled)

        val viewModel = DetectViewModel(
            classifyNewsUseCase = ClassifyNewsUseCase(repo, cancellingHistoryRepo),
            dispatchers = immediateDispatchers
        )
        viewModel.onTitleChanged("Valid Title")
        viewModel.onContentChanged("Valid article content body")
        viewModel.onAnalyzeClicked()

        assertFalse(
            "DetectViewModel must not swallow CancellationException into DetectUiState.Error",
            viewModel.uiState.value is DetectUiState.Error
        )
    }
}
