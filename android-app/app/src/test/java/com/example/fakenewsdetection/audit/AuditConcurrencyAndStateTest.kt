package com.example.fakenewsdetection.audit

import com.example.fakenewsdetection.FakeNewsClassifier
import com.example.fakenewsdetection.domain.DetectedNewsLanguage
import com.example.fakenewsdetection.domain.NewsLabel
import com.example.fakenewsdetection.ml.OnnxNewsAnalyzerEngine
import com.example.fakenewsdetection.robustness.DetectionController
import com.example.fakenewsdetection.robustness.DetectionUiState
import com.example.fakenewsdetection.robustness.NewsClassifierEngine
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import kotlin.coroutines.CoroutineContext
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Runnable
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class AuditConcurrencyAndStateTest {

    @Test
    fun audit_AND_05_05() {
        val callerThreadName = Thread.currentThread().name
        val workerThreadName = AtomicReference<String>("")

        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                workerThreadName.set(Thread.currentThread().name)
                return FakeNewsClassifier.PredictionResult(
                    FakeNewsClassifier.LABEL_REAL,
                    1.2,
                    FakeNewsClassifier.ModelLanguage.ENGLISH
                )
            }
        }
        DetectionController(engine).use { controller ->
            requireNotNull(controller.submit("Title", "Off-main-thread article content")).get(5, TimeUnit.SECONDS)
            assertTrue(workerThreadName.get().isNotBlank())
            assertNotEquals("Inference must not execute on caller/main thread", callerThreadName, workerThreadName.get())
            assertTrue(controller.state is DetectionUiState.Success)
        }
    }

    @Test
    fun audit_AND_05_06() {
        val callerThreadName = Thread.currentThread().name
        val inferenceThreadName = AtomicReference("")
        val dispatchCount = AtomicInteger(0)
        val workerExecutor = Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "Audit-ML-Default-Worker")
        }
        try {
            val baseDispatcher = workerExecutor.asCoroutineDispatcher()
            val recordingDispatcher = object : CoroutineDispatcher() {
                override fun dispatch(context: CoroutineContext, block: Runnable) {
                    dispatchCount.incrementAndGet()
                    baseDispatcher.dispatch(context, block)
                }
            }
            val engine = OnnxNewsAnalyzerEngine.createForTesting(dispatcher = recordingDispatcher) { _, _ ->
                inferenceThreadName.set(Thread.currentThread().name)
                FakeNewsClassifier.PredictionResult(
                    FakeNewsClassifier.LABEL_REAL,
                    1.75,
                    FakeNewsClassifier.ModelLanguage.ENGLISH
                )
            }

            val result = runBlocking {
                engine.classify(
                    title = "Off-main ML title",
                    content = "Official statement verifying off-main-thread ONNX execution."
                )
            }

            assertTrue("Injected default dispatcher must be used for ML classify", dispatchCount.get() >= 1)
            assertNotEquals("ML inference must not run on caller/main thread", callerThreadName, inferenceThreadName.get())
            assertTrue(
                "Expected Audit-ML-Default-Worker, got ${inferenceThreadName.get()}",
                inferenceThreadName.get().startsWith("Audit-ML-Default-Worker")
            )
            assertEquals(NewsLabel.REAL, result.label)
            assertEquals(DetectedNewsLanguage.ENGLISH, result.language)
            assertTrue(result.score.isFinite())

            val mlFile = listOf(
                File("src/main/java/com/example/fakenewsdetection/ml/OnnxNewsAnalyzerEngine.kt"),
                File("app/src/main/java/com/example/fakenewsdetection/ml/OnnxNewsAnalyzerEngine.kt")
            ).first { it.isFile }
            val mlSrc = mlFile.readText()
            assertTrue("ml/ must define suspend fun classify", mlSrc.contains("suspend fun classify"))
            assertTrue("ml/ must switch threads via withContext", mlSrc.contains("withContext("))
            assertFalse("ml/ must not import Context", mlSrc.contains("android.content.Context"))
        } finally {
            workerExecutor.shutdownNow()
        }
    }

    @Test
    fun audit_AND_05_07() {
        val aStarted = CountDownLatch(1)
        val allowAFinish = CountDownLatch(1)
        val aFinished = CountDownLatch(1)
        val executor = Executors.newFixedThreadPool(2)

        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult = if (title == "Input A") {
                try {
                    aStarted.countDown()
                    try {
                        allowAFinish.await(5, TimeUnit.SECONDS)
                    } catch (_: InterruptedException) {
                        // Simulasikan komputasi A tetap selesai terlambat setelah B selesai.
                        allowAFinish.await(5, TimeUnit.SECONDS)
                    }
                    FakeNewsClassifier.PredictionResult(
                        FakeNewsClassifier.LABEL_FAKE,
                        -2.0,
                        FakeNewsClassifier.ModelLanguage.ENGLISH
                    )
                } finally {
                    aFinished.countDown()
                }
            } else {
                FakeNewsClassifier.PredictionResult(
                    FakeNewsClassifier.LABEL_REAL,
                    2.5,
                    FakeNewsClassifier.ModelLanguage.ENGLISH
                )
            }
        }

        try {
            DetectionController(
                engine = engine,
                taskSubmitter = { task -> executor.submit(task) },
                maxConcurrentInferences = 2,
                maxQueuedInferences = 2
            ).use { controller ->
                controller.submit("Input A", "Slow article A")
                assertTrue("Request A must enter inference first", aStarted.await(5, TimeUnit.SECONDS))

                val futureB = controller.submit("Input B", "Fast article B")
                requireNotNull(futureB).get(5, TimeUnit.SECONDS)

                val stateAfterB = controller.state
                assertTrue("Request B must publish Success", stateAfterB is DetectionUiState.Success)
                assertEquals("REAL NEWS", (stateAfterB as DetectionUiState.Success).labelText)

                // Lepas A agar selesai terlambat (out-of-order) setelah B selesai.
                allowAFinish.countDown()
                assertTrue("Stale request A must finish cleanly", aFinished.await(5, TimeUnit.SECONDS))

                val finalState = controller.state
                assertTrue("Final state must remain Success from B", finalState is DetectionUiState.Success)
                val success = finalState as DetectionUiState.Success
                assertEquals("REAL NEWS", success.labelText)
                assertEquals("Input B|Fast article B", success.activeInputKey)
            }
        } finally {
            executor.shutdownNow()
        }
    }

    @Test
    fun test_latest_result_wins_repeated_stress_no_stale_overwrite() {
        val executor = Executors.newFixedThreadPool(2)
        val iterations = 25
        try {
            repeat(iterations) { iter ->
                val aStarted = CountDownLatch(1)
                val allowAFinish = CountDownLatch(1)
                val aFinished = CountDownLatch(1)
                val staleThrows = iter % 2 == 1

                val engine = object : NewsClassifierEngine {
                    override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult =
                        if (title.startsWith("Slow A")) {
                            try {
                                aStarted.countDown()
                                try {
                                    allowAFinish.await(5, TimeUnit.SECONDS)
                                } catch (_: InterruptedException) {
                                    allowAFinish.await(5, TimeUnit.SECONDS)
                                }
                                if (staleThrows) {
                                    error("Stale A failure on iteration $iter")
                                }
                                FakeNewsClassifier.PredictionResult(
                                    FakeNewsClassifier.LABEL_FAKE,
                                    -1.8,
                                    FakeNewsClassifier.ModelLanguage.ENGLISH
                                )
                            } finally {
                                aFinished.countDown()
                            }
                        } else {
                            FakeNewsClassifier.PredictionResult(
                                FakeNewsClassifier.LABEL_REAL,
                                2.4,
                                FakeNewsClassifier.ModelLanguage.ENGLISH
                            )
                        }
                }

                DetectionController(
                    engine = engine,
                    taskSubmitter = { task -> executor.submit(task) },
                    maxConcurrentInferences = 2,
                    maxQueuedInferences = 2
                ).use { controller ->
                    controller.submit("Slow A $iter", "Stale article body $iter")
                    assertTrue(aStarted.await(5, TimeUnit.SECONDS))

                    val futureB = controller.submit("Latest B $iter", "Fresh article body $iter")
                    requireNotNull(futureB).get(5, TimeUnit.SECONDS)

                    allowAFinish.countDown()
                    assertTrue(aFinished.await(5, TimeUnit.SECONDS))

                    val st = controller.state
                    assertTrue("Iteration $iter must stay Success", st is DetectionUiState.Success)
                    val success = st as DetectionUiState.Success
                    assertEquals("REAL NEWS", success.labelText)
                    assertEquals("Latest B $iter|Fresh article body $iter", success.activeInputKey)
                }
            }
        } finally {
            executor.shutdownNow()
        }
    }

    @Test
    fun audit_AND_05_08() {
        val started = CountDownLatch(1)
        val release = CountDownLatch(1)
        val finished = CountDownLatch(1)
        val observed = CopyOnWriteArrayList<DetectionUiState>()

        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                try {
                    started.countDown()
                    release.await(2, TimeUnit.SECONDS)
                    return FakeNewsClassifier.PredictionResult(
                        FakeNewsClassifier.LABEL_FAKE,
                        -1.5,
                        FakeNewsClassifier.ModelLanguage.ENGLISH
                    )
                } finally {
                    finished.countDown()
                }
            }
        }

        val controller = DetectionController(engine)
        controller.subscribe { observed.add(it) }
        controller.submit("Exit Title", "Exit content")
        assertTrue(started.await(5, TimeUnit.SECONDS))

        controller.onScreenExited()
        release.countDown()
        assertTrue("Worker must finish cleanly after screen exit release", finished.await(5, TimeUnit.SECONDS))

        assertTrue("No stale Success should be published after exit", observed.none { it is DetectionUiState.Success })
        assertTrue(controller.state !is DetectionUiState.Success)
    }

    @Test
    fun audit_AND_05_09() {
        val started = CountDownLatch(1)
        val gate = CountDownLatch(1)
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                started.countDown()
                gate.await(1, TimeUnit.SECONDS)
                return FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 1.0, FakeNewsClassifier.ModelLanguage.ENGLISH)
            }
        }

        DetectionController(
            engine = engine,
            maxConcurrentInferences = 1,
            maxQueuedInferences = 1
        ).use { controller ->
            val f1 = controller.submit("Req 1", "Body 1")
            assertTrue(started.await(5, TimeUnit.SECONDS))
            val f2 = controller.submit("Req 2", "Body 2")
            gate.countDown()
            f1?.runCatching { get(5, TimeUnit.SECONDS) }
            f2?.runCatching { get(5, TimeUnit.SECONDS) }

            assertTrue("Peak active inferences must respect policy <= 1", controller.peakActiveInferences <= 1)
            assertTrue("Peak queued inferences must respect policy <= 1", controller.peakQueuedInferences <= 1)
        }
    }

    @Test
    fun audit_AND_05_10() {
        val aStarted = CountDownLatch(1)
        val aBlockGate = CountDownLatch(1)
        val aInterrupted = CountDownLatch(1)

        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult = if (title == "A") {
                aStarted.countDown()
                try {
                    aBlockGate.await(5, TimeUnit.SECONDS)
                } catch (e: InterruptedException) {
                    aInterrupted.countDown()
                    throw e
                }
                FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_FAKE, -3.0, FakeNewsClassifier.ModelLanguage.ENGLISH)
            } else {
                FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 3.0, FakeNewsClassifier.ModelLanguage.ENGLISH)
            }
        }

        DetectionController(
            engine = engine,
            maxQueuedInferences = 2
        ).use { controller ->
            controller.submit("A", "Content A")
            assertTrue(aStarted.await(5, TimeUnit.SECONDS))

            val futureB = controller.submit("B", "Content B")
            assertTrue("Job A must be interrupted cleanly", aInterrupted.await(5, TimeUnit.SECONDS))
            requireNotNull(futureB).get(5, TimeUnit.SECONDS)

            val st = controller.state as DetectionUiState.Success
            assertEquals("B|Content B", st.activeInputKey)
            assertEquals("REAL NEWS", st.labelText)
        }
    }

    @Test
    fun audit_AND_06_05() {
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult =
                FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 1.0, FakeNewsClassifier.ModelLanguage.ENGLISH)
        }
        DetectionController(engine).use { controller ->
            val initial = controller.state
            assertTrue(initial is DetectionUiState.Idle)
            val idle = initial as DetectionUiState.Idle
            assertTrue(idle.prompt.contains("Masukkan"))
            assertEquals("Masukkan judul dan isi berita untuk dianalisis.", idle.prompt)
        }
    }

    @Test
    fun audit_AND_06_06() {
        val calls = AtomicInteger(0)
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                calls.incrementAndGet()
                return FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 1.4, FakeNewsClassifier.ModelLanguage.ENGLISH)
            }
        }
        DetectionController(engine).use { controller ->
            requireNotNull(controller.submit("Rotation Title", "Rotation content")).get(5, TimeUnit.SECONDS)
            assertEquals(1, calls.get())

            // Simulate configuration change / rotation re-subscribing a new UI collector
            val replayed = mutableListOf<DetectionUiState>()
            val unsub = controller.subscribe { replayed.add(it) }
            unsub()

            assertEquals("Rotation re-subscribe must not re-run inference", 1, calls.get())
            assertTrue(replayed.last() is DetectionUiState.Success)
        }
    }

    @Test
    fun audit_AND_06_07() {
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult =
                FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_FAKE, -1.8, FakeNewsClassifier.ModelLanguage.ENGLISH)
        }
        DetectionController(engine).use { controller ->
            requireNotNull(controller.submit("Pinned Title", "Pinned Content")).get(5, TimeUnit.SECONDS)
            val before = controller.state as DetectionUiState.Success
            val replayed = AtomicReference<DetectionUiState>()
            controller.subscribe { replayed.set(it) }
            val after = replayed.get() as DetectionUiState.Success

            assertEquals(before.activeInputKey, after.activeInputKey)
            assertEquals("Pinned Title|Pinned Content", after.activeInputKey)
            assertEquals(before.labelText, after.labelText)
        }
    }

    @Test
    fun audit_AND_06_08() {
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult =
                FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 1.1, FakeNewsClassifier.ModelLanguage.ENGLISH)
        }
        DetectionController(engine).use { controller ->
            requireNotNull(controller.submit("Valid", "Article body")).get(5, TimeUnit.SECONDS)
            assertTrue(controller.state is DetectionUiState.Success)

            controller.reset()
            assertTrue("Reset must return cleanly to Idle", controller.state is DetectionUiState.Idle)
            assertTrue("Reset must not leave false success", controller.state !is DetectionUiState.Success)
        }
    }

    @Test
    fun audit_AND_06_09() {
        val states = CopyOnWriteArrayList<DetectionUiState>()
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult =
                FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 2.2, FakeNewsClassifier.ModelLanguage.ENGLISH)
        }
        DetectionController(engine).use { controller ->
            controller.subscribe { states.add(it) }
            requireNotNull(controller.submit("Consistent", "Body text")).get(5, TimeUnit.SECONDS)

            assertTrue(states.first() is DetectionUiState.Idle)
            assertTrue(states.any { it is DetectionUiState.Loading && it.activeInputKey == "Consistent|Body text" })
            val finalState = states.last() as DetectionUiState.Success
            assertEquals("Consistent|Body text", finalState.activeInputKey)
            assertEquals("REAL NEWS", finalState.labelText)
        }
    }
}
