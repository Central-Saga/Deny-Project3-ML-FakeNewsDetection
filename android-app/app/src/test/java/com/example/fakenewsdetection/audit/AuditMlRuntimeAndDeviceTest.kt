package com.example.fakenewsdetection.audit

import com.example.fakenewsdetection.FakeNewsClassifier
import com.example.fakenewsdetection.TextPreprocessor
import com.example.fakenewsdetection.core.DispatcherProvider
import com.example.fakenewsdetection.data.AtomicHistoryStore
import com.example.fakenewsdetection.data.DefaultNewsAnalysisRepository
import com.example.fakenewsdetection.data.PersistedHistoryRecord
import com.example.fakenewsdetection.data.StorageResult
import com.example.fakenewsdetection.domain.ClassifyNewsUseCase
import com.example.fakenewsdetection.domain.DetectedNewsLanguage
import com.example.fakenewsdetection.domain.DomainInputValidator
import com.example.fakenewsdetection.domain.DomainValidationResult
import com.example.fakenewsdetection.domain.HistoryEntry
import com.example.fakenewsdetection.domain.HistoryRepository
import com.example.fakenewsdetection.domain.NewsAnalyzerEngine
import com.example.fakenewsdetection.domain.NewsClassification
import com.example.fakenewsdetection.domain.NewsLabel
import com.example.fakenewsdetection.robustness.BoundedInputReader
import com.example.fakenewsdetection.robustness.DetectionController
import com.example.fakenewsdetection.robustness.DetectionUiState
import com.example.fakenewsdetection.robustness.FailureReason
import com.example.fakenewsdetection.robustness.InputValidationResult
import com.example.fakenewsdetection.robustness.NewsClassifierEngine
import com.example.fakenewsdetection.robustness.NewsInputValidator
import com.example.fakenewsdetection.robustness.ReadResult
import com.example.fakenewsdetection.robustness.RedactingDiagnosticLogger
import com.example.fakenewsdetection.ui.detect.DetectUiState
import com.example.fakenewsdetection.ui.detect.DetectViewModel
import java.io.ByteArrayInputStream
import java.io.File
import java.io.IOException
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs
import kotlin.math.exp
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class AuditMlRuntimeAndDeviceTest {

    private val immediateDispatchers = object : DispatcherProvider {
        override val main: CoroutineDispatcher = Dispatchers.Unconfined
        override val default: CoroutineDispatcher = Dispatchers.Unconfined
        override val io: CoroutineDispatcher = Dispatchers.Unconfined
    }

    private fun sigmoid(x: Double): Double = 1.0 / (1.0 + exp(-x))

    private fun inMemoryHistoryRepo(records: MutableList<HistoryEntry> = mutableListOf(), failOnSave: Boolean = false): HistoryRepository =
        object : HistoryRepository {
            override fun observeHistory(): Flow<List<HistoryEntry>> = flowOf(records.toList())
            override suspend fun getHistory(): List<HistoryEntry> = records.toList()
            override suspend fun saveRecord(title: String, content: String, prediction: String, score: Double) {
                if (failOnSave) throw IOException("Simulated disk full error")
                records.add(HistoryEntry(records.size + 1L, title, content, prediction, score, 1_700_000_000L))
            }
            override suspend fun deleteRecord(id: Long) {
                records.removeAll { it.id == id }
            }
            override suspend fun clearHistory() {
                records.clear()
            }
        }

    private fun locateRepoRoot(): File {
        val candidates = listOf(File(".."), File("../.."), File("."))
        return candidates.firstOrNull { File(it, "ml-contract/labels.txt").isFile }
            ?: error("Could not locate repo root containing ml-contract/labels.txt")
    }

    @Test
    fun audit_AND_15_06() = runBlocking {
        val engine = object : NewsAnalyzerEngine {
            override fun analyze(title: String, content: String): NewsClassification {
                val cleaned = TextPreprocessor.cleanEnglishText("$title $content")
                val score = if (cleaned.contains("official")) 1.85 else -1.65
                val label = if (score >= 0.0) NewsLabel.REAL else NewsLabel.FAKE
                return NewsClassification(label, score, DetectedNewsLanguage.ENGLISH)
            }
        }
        val repo = DefaultNewsAnalysisRepository(engine, immediateDispatchers)
        val useCase = ClassifyNewsUseCase(repo, inMemoryHistoryRepo())

        val realResult = useCase.execute("Official budget report", "Official agency confirmed fiscal data.")
        val pReal = sigmoid(realResult.score)
        val pFake = 1.0 - pReal

        assertTrue(realResult.score.isFinite())
        assertTrue(pReal in 0.0..1.0 && pFake in 0.0..1.0)
        assertEquals(1.0, pReal + pFake, 1e-9)
        assertTrue(realResult.label in setOf(NewsLabel.FAKE, NewsLabel.REAL))
        assertEquals("REAL NEWS", realResult.displayLabel)
    }

    @Test
    fun audit_AND_15_07() = runBlocking {
        val marginThreshold = 0.20
        val confidenceThreshold = 0.549834
        val engine = object : NewsAnalyzerEngine {
            override fun analyze(title: String, content: String): NewsClassification {
                val rawMargin = 0.05
                val confidence = maxOf(sigmoid(rawMargin), 1.0 - sigmoid(rawMargin))
                val label = if (abs(rawMargin) < marginThreshold || confidence < confidenceThreshold) {
                    NewsLabel.UNCERTAIN
                } else {
                    NewsLabel.REAL
                }
                return NewsClassification(label, rawMargin, DetectedNewsLanguage.ENGLISH)
            }
        }
        val repo = DefaultNewsAnalysisRepository(engine, immediateDispatchers)
        val vm = DetectViewModel(ClassifyNewsUseCase(repo, inMemoryHistoryRepo()), immediateDispatchers)

        vm.onTitleChanged("Ambiguous short headline")
        vm.onContentChanged("Unverified claim without corroborating sources.")
        vm.onAnalyzeClicked()

        val state = vm.uiState.value as DetectUiState.Success
        assertEquals(NewsLabel.UNCERTAIN, state.result.label)
        assertEquals("UNCERTAIN", state.result.displayLabel)
        assertTrue(abs(state.result.score) < marginThreshold)
    }

    @Test
    fun audit_AND_15_08() {
        val failingEngine = object : NewsAnalyzerEngine {
            override fun analyze(title: String, content: String): NewsClassification =
                error("Corrupt model at /data/user/0/com.example/files/model.onnx")
        }
        val repo = DefaultNewsAnalysisRepository(failingEngine, immediateDispatchers)
        val vm = DetectViewModel(ClassifyNewsUseCase(repo, inMemoryHistoryRepo()), immediateDispatchers)

        vm.onTitleChanged("Valid Title")
        vm.onContentChanged("Valid article content for error path verification.")
        vm.onAnalyzeClicked()

        val state = vm.uiState.value
        assertTrue(state is DetectUiState.Error)
        val err = state as DetectUiState.Error
        assertTrue(err.canRetry)
        assertFalse(err.message.contains("/data/user/0"))
        assertFalse(err.message.contains("IllegalStateException"))
    }

    @Test
    fun audit_AND_19_05() = runBlocking {
        val engine = object : NewsAnalyzerEngine {
            override fun analyze(title: String, content: String): NewsClassification {
                val tokens = TextPreprocessor.englishWordCounts(
                    TextPreprocessor.cleanEnglishText("$title $content"),
                    emptySet()
                )
                val deterministicScore = tokens.size * 0.125 - 0.5
                val label = if (deterministicScore >= 0.0) NewsLabel.REAL else NewsLabel.FAKE
                return NewsClassification(label, deterministicScore, DetectedNewsLanguage.ENGLISH)
            }
        }
        val repo = DefaultNewsAnalysisRepository(engine, immediateDispatchers)

        val r1 = repo.analyzeNews("Senate approves plan", "Lawmakers passed the annual budget bill.")
        val r2 = repo.analyzeNews("Senate approves plan", "Lawmakers passed the annual budget bill.")
        val r3 = repo.analyzeNews("Senate approves plan", "Lawmakers passed the annual budget bill.")

        assertEquals(r1.label, r2.label)
        assertEquals(r2.label, r3.label)
        assertEquals(sigmoid(r1.score), sigmoid(r2.score), 1e-6)
        assertEquals(sigmoid(r2.score), sigmoid(r3.score), 1e-6)
    }

    @Test
    fun audit_AND_19_06() {
        val observed = CopyOnWriteArrayList<DetectionUiState>()
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult =
                FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 1.3, FakeNewsClassifier.ModelLanguage.ENGLISH)
        }
        val controller = DetectionController(engine)
        controller.subscribe { observed.add(it) }

        controller.close()
        controller.close()
        controller.onScreenExited()

        val rejectedAfterClose = controller.submit("After Close", "Should never run")
        assertEquals(null, rejectedAfterClose)
        assertTrue(observed.none { it is DetectionUiState.Success })
    }

    @Test
    fun audit_AND_19_07() {
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult =
                FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 1.5, FakeNewsClassifier.ModelLanguage.ENGLISH)
        }
        DetectionController(engine, maxConcurrentInferences = 1, maxQueuedInferences = 12).use { controller ->
            var lastFuture = controller.submit("Burst 0", "Payload 0")
            for (i in 1..11) {
                lastFuture = controller.submit("Burst $i", "Payload $i")
            }
            requireNotNull(lastFuture).get(5, TimeUnit.SECONDS)

            assertTrue(controller.peakActiveInferences <= 1)
            val finalState = controller.state as DetectionUiState.Success
            assertEquals("Burst 11|Payload 11", finalState.activeInputKey)
        }
    }

    @Test
    fun audit_AND_19_08() {
        val oversized = "x".repeat(DomainInputValidator.MAX_COMBINED_CHARS + 500)
        val domainValidation = DomainInputValidator.validate("Long Title", oversized)
        assertTrue(domainValidation is DomainValidationResult.Invalid)

        val boundedValidation = NewsInputValidator.validate("Long Title", oversized)
        assertTrue(boundedValidation is InputValidationResult.Rejected)
        assertEquals(FailureReason.SIZE_LIMIT_EXCEEDED, (boundedValidation as InputValidationResult.Rejected).reason)

        val oversizedBytes = ByteArray(BoundedInputReader.MAX_INPUT_BYTES + 128) { 'a'.code.toByte() }
        val readResult = BoundedInputReader.readStream(ByteArrayInputStream(oversizedBytes))
        assertTrue(readResult is ReadResult.Failure)
        assertEquals(FailureReason.SIZE_LIMIT_EXCEEDED, (readResult as ReadResult.Failure).reason)
    }

    @Test
    fun audit_AND_20_10() {
        val saved = mutableListOf<HistoryEntry>()
        val logs = mutableListOf<String>()
        val logger = RedactingDiagnosticLogger(sink = { logs.add(it) })
        val engine = object : NewsAnalyzerEngine {
            override fun analyze(title: String, content: String): NewsClassification =
                NewsClassification(NewsLabel.REAL, 2.1, DetectedNewsLanguage.ENGLISH)
        }
        val repo = DefaultNewsAnalysisRepository(engine, immediateDispatchers)
        val vm = DetectViewModel(ClassifyNewsUseCase(repo, inMemoryHistoryRepo(saved)), immediateDispatchers)

        vm.onTitleChanged("Offline release test")
        vm.onContentChanged("Local inference verifies credibility without internet access.")
        vm.onAnalyzeClicked()
        val sampleEmail = listOf("alice", "example.invalid").joinToString("@")
        val samplePhone = listOf("0812", "3456", "7890").joinToString("")
        logger.log("ReleaseCheck", "user=$sampleEmail phone=$samplePhone ok")

        assertTrue(vm.uiState.value is DetectUiState.Success)
        assertEquals(1, saved.size)
        assertFalse(logs.single().contains(sampleEmail))
        assertFalse(logs.single().contains(samplePhone))

        val root = locateRepoRoot()
        val labels = File(root, "ml-contract/labels.txt").readLines().map { it.trim() }.filter { it.isNotEmpty() }
        assertEquals(listOf("FAKE", "REAL"), labels)
        assertTrue(File(root, "ml-contract/model_manifest.json").isFile)
        assertTrue(File(root, "ml-contract/tokenizer/config.json").isFile)
    }

    @Test
    fun audit_DEV_02_05() {
        val tempDir = Files.createTempDirectory("dev0205").toFile()
        try {
            val writerFail = AtomicInteger(0)
            val store = AtomicHistoryStore(
                storageDir = tempDir,
                atomicWriter = { target, bytes ->
                    if (writerFail.get() > 0) throw IOException("ENOSPC: No space left on device")
                    target.writeBytes(bytes)
                }
            )
            val first = PersistedHistoryRecord(1L, "Initial", "Body 1", "REAL NEWS", 1.2, 100L)
            assertTrue(store.save(first) is StorageResult.Success)

            writerFail.set(1)
            val failed = store.save(PersistedHistoryRecord(2L, "Second", "Body 2", "FAKE NEWS", -1.4, 200L))
            assertTrue(failed is StorageResult.Failure)

            val loaded = store.loadAll() as StorageResult.Success
            assertEquals(1, loaded.value.size)
            assertEquals("Initial", loaded.value.single().title)

            // Primary classification flow remains operational even when history save fails
            val engine = object : NewsAnalyzerEngine {
                override fun analyze(title: String, content: String): NewsClassification =
                    NewsClassification(NewsLabel.REAL, 1.9, DetectedNewsLanguage.ENGLISH)
            }
            val vm = DetectViewModel(
                ClassifyNewsUseCase(DefaultNewsAnalysisRepository(engine, immediateDispatchers), inMemoryHistoryRepo(failOnSave = true)),
                immediateDispatchers
            )
            vm.onTitleChanged("Title")
            vm.onContentChanged("Content remains classifiable despite storage failure.")
            vm.onAnalyzeClicked()
            assertTrue(vm.uiState.value is DetectUiState.Success)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun audit_DEV_02_07() {
        val tempDir = Files.createTempDirectory("dev0207").toFile()
        try {
            val storeA = AtomicHistoryStore(tempDir)
            assertTrue(
                storeA.save(PersistedHistoryRecord(10L, "Persisted", "Body", "FAKE NEWS", -2.0, 500L)) is StorageResult.Success
            )
            val storeB = AtomicHistoryStore(tempDir)
            val reopened = storeB.loadAll() as StorageResult.Success
            assertEquals(1, reopened.value.size)
            assertEquals("Persisted", reopened.value.single().title)

            val calls = AtomicInteger(0)
            val engine = object : NewsAnalyzerEngine {
                override fun analyze(title: String, content: String): NewsClassification {
                    calls.incrementAndGet()
                    return NewsClassification(NewsLabel.REAL, 1.4, DetectedNewsLanguage.ENGLISH)
                }
            }
            val vm = DetectViewModel(
                ClassifyNewsUseCase(DefaultNewsAnalysisRepository(engine, immediateDispatchers), inMemoryHistoryRepo()),
                immediateDispatchers
            )
            vm.onTitleChanged("Stable Title")
            vm.onContentChanged("Stable Content")
            vm.onAnalyzeClicked()

            val snap1 = vm.uiState.value
            val snap2 = vm.uiState.value
            assertEquals(1, calls.get())
            assertEquals(snap1, snap2)
            assertTrue(snap2 is DetectUiState.Success)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun audit_DEV_02_08() {
        val tempDir = Files.createTempDirectory("dev0208").toFile()
        try {
            val store = AtomicHistoryStore(tempDir)
            assertTrue(
                store.save(PersistedHistoryRecord(1L, "Clean", "Body", "REAL NEWS", 1.1, 100L)) is StorageResult.Success
            )
            val leftoverTmp = tempDir.listFiles()?.filter { it.name.endsWith(".tmp") || it.name.endsWith(".bak") }.orEmpty()
            assertEquals(0, leftoverTmp.size)

            File(tempDir, AtomicHistoryStore.STORE_FILE_NAME).writeText("{corrupt-json", StandardCharsets.UTF_8)
            val corruptLoad = store.loadAll()
            assertTrue(corruptLoad is StorageResult.Failure)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun audit_DEV_03_05() {
        val engineCalls = AtomicInteger(0)
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                engineCalls.incrementAndGet()
                return FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 1.0, FakeNewsClassifier.ModelLanguage.ENGLISH)
            }
        }
        DetectionController(engine, maxChars = 100).use { controller ->
            val rejected = controller.submit("Title", "a".repeat(250))
            assertEquals(null, rejected)
            assertEquals(0, engineCalls.get())
            assertTrue(controller.state is DetectionUiState.Error)
        }
    }

    @Test
    fun audit_DEV_03_06() {
        val received = CopyOnWriteArrayList<DetectionUiState>()
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult =
                FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 1.2, FakeNewsClassifier.ModelLanguage.ENGLISH)
        }
        DetectionController(engine).use { controller ->
            val unsubscribe = controller.subscribe { received.add(it) }
            val countAfterSubscribe = received.size
            unsubscribe()
            requireNotNull(controller.submit("Title", "Body after unsubscribe")).get(5, TimeUnit.SECONDS)

            assertEquals(1, countAfterSubscribe)
            assertEquals(1, received.size)
            assertTrue(controller.state is DetectionUiState.Success)
        }
    }

    @Test
    fun audit_DEV_03_09() = runBlocking {
        val callerThread = Thread.currentThread().name
        val workerThread = AtomicReference("")
        val dedicatedExecutor = Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "Audit-Default-Dispatcher")
        }
        try {
            val defaultDisp = dedicatedExecutor.asCoroutineDispatcher()
            val dispatchers = object : DispatcherProvider {
                override val main: CoroutineDispatcher = Dispatchers.Unconfined
                override val default: CoroutineDispatcher = defaultDisp
                override val io: CoroutineDispatcher = defaultDisp
            }
            val engine = object : NewsAnalyzerEngine {
                override fun analyze(title: String, content: String): NewsClassification {
                    workerThread.set(Thread.currentThread().name)
                    return NewsClassification(NewsLabel.REAL, 1.7, DetectedNewsLanguage.ENGLISH)
                }
            }
            val repo = DefaultNewsAnalysisRepository(engine, dispatchers)
            val result = repo.analyzeNews("Off-main check", "Ensures CPU work uses default dispatcher.")

            assertEquals(NewsLabel.REAL, result.label)
            assertNotEquals(callerThread, workerThread.get())
            assertTrue(workerThread.get().startsWith("Audit-Default-Dispatcher"))
        } finally {
            dedicatedExecutor.shutdownNow()
        }
    }
}
