package com.example.fakenewsdetection.audit

import com.example.fakenewsdetection.FakeNewsClassifier
import com.example.fakenewsdetection.robustness.DetectionController
import com.example.fakenewsdetection.robustness.DetectionUiState
import com.example.fakenewsdetection.robustness.NewsClassifierEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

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
            controller.submit("Title", "Off-main-thread article content")!!.get(5, TimeUnit.SECONDS)
            assertTrue(workerThreadName.get().isNotBlank())
            assertNotEquals("Inference must not execute on caller/main thread", callerThreadName, workerThreadName.get())
            assertTrue(controller.state is DetectionUiState.Success)
        }
    }

    @Test
    fun audit_AND_05_07() {
        val aStarted = CountDownLatch(1)
        val allowAFinish = CountDownLatch(1)

        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                return if (title == "Input A") {
                    aStarted.countDown()
                    allowAFinish.await(2, TimeUnit.SECONDS)
                    FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_FAKE, -2.0, FakeNewsClassifier.ModelLanguage.ENGLISH)
                } else {
                    FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 2.5, FakeNewsClassifier.ModelLanguage.ENGLISH)
                }
            }
        }

        DetectionController(
            engine = engine,
            workerExecutor = Executors.newFixedThreadPool(2),
            maxQueuedInferences = 2
        ).use { controller ->
            controller.submit("Input A", "Slow article A")
            assertTrue(aStarted.await(5, TimeUnit.SECONDS))

            val futureB = controller.submit("Input B", "Fast article B")
            allowAFinish.countDown()
            futureB!!.get(5, TimeUnit.SECONDS)

            val st = controller.state
            assertTrue(st is DetectionUiState.Success)
            val success = st as DetectionUiState.Success
            assertEquals("REAL NEWS", success.labelText)
            assertEquals("Input B|Fast article B", success.activeInputKey)
        }
    }

    @Test
    fun audit_AND_05_08() {
        val started = CountDownLatch(1)
        val release = CountDownLatch(1)
        val observed = CopyOnWriteArrayList<DetectionUiState>()

        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                started.countDown()
                release.await(2, TimeUnit.SECONDS)
                return FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_FAKE, -1.5, FakeNewsClassifier.ModelLanguage.ENGLISH)
            }
        }

        val controller = DetectionController(engine)
        controller.subscribe { observed.add(it) }
        controller.submit("Exit Title", "Exit content")
        assertTrue(started.await(5, TimeUnit.SECONDS))

        controller.onScreenExited()
        release.countDown()
        Thread.sleep(50)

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
            workerExecutor = Executors.newFixedThreadPool(3),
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
        val aInterrupted = CountDownLatch(1)

        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                return if (title == "A") {
                    aStarted.countDown()
                    try {
                        Thread.sleep(5_000)
                    } catch (e: InterruptedException) {
                        aInterrupted.countDown()
                        throw e
                    }
                    FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_FAKE, -3.0, FakeNewsClassifier.ModelLanguage.ENGLISH)
                } else {
                    FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 3.0, FakeNewsClassifier.ModelLanguage.ENGLISH)
                }
            }
        }

        DetectionController(
            engine = engine,
            workerExecutor = Executors.newFixedThreadPool(2),
            maxQueuedInferences = 2
        ).use { controller ->
            controller.submit("A", "Content A")
            assertTrue(aStarted.await(5, TimeUnit.SECONDS))

            val futureB = controller.submit("B", "Content B")
            assertTrue("Job A must be interrupted cleanly", aInterrupted.await(5, TimeUnit.SECONDS))
            futureB!!.get(5, TimeUnit.SECONDS)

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
            assertTrue(initial !is DetectionUiState.Success)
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
            controller.submit("Rotation Title", "Rotation content")!!.get(5, TimeUnit.SECONDS)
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
            controller.submit("Pinned Title", "Pinned Content")!!.get(5, TimeUnit.SECONDS)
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
            controller.submit("Valid", "Article body")!!.get(5, TimeUnit.SECONDS)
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
            controller.submit("Consistent", "Body text")!!.get(5, TimeUnit.SECONDS)

            assertTrue(states.first() is DetectionUiState.Idle)
            assertTrue(states.any { it is DetectionUiState.Loading && it.activeInputKey == "Consistent|Body text" })
            val finalState = states.last() as DetectionUiState.Success
            assertEquals("Consistent|Body text", finalState.activeInputKey)
            assertEquals("REAL NEWS", finalState.labelText)
        }
    }
}
