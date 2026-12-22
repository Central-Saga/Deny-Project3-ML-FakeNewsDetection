package com.example.fakenewsdetection.robustness

import com.example.fakenewsdetection.FakeNewsClassifier
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.ForkJoinPool
import java.util.concurrent.Future
import java.util.concurrent.FutureTask
import java.util.concurrent.Semaphore
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CancellationException

sealed interface DetectionUiState {
    data class Idle(val prompt: String = "Masukkan judul dan isi berita untuk dianalisis.") : DetectionUiState

    data class Loading(val requestId: Long, val activeInputKey: String) : DetectionUiState

    data class Success(
        val requestId: Long,
        val activeInputKey: String,
        val result: FakeNewsClassifier.PredictionResult,
        val labelText: String,
        val retryCount: Int = 0
    ) : DetectionUiState

    data class Error(
        val requestId: Long,
        val activeInputKey: String,
        val userMessage: String,
        val recoveryAction: String,
        val canRetry: Boolean,
        val retryCount: Int
    ) : DetectionUiState
}

/**
 * Controller deteksi berita yang menegakkan:
 *  - eksekusi off-main-thread (AND-05.05)
 *  - latest-wins & pembatalan bersih tanpa deadlock/kebocoran state (AND-05.07, AND-05.08, AND-05.10)
 *  - batas konkurensi & antrean sesuai profil (AND-05.09)
 *  - stabilitas rotasi / re-subscribe tanpa inferensi ganda (AND-06.05..AND-06.09)
 *  - validasi pra-alokasi, anti-klik-ganda, reset aman (AND-07.03..AND-07.07, AND-07.10)
 *  - retry terbatas MAX_RETRY, pesan error aman, offline-first (AND-12.04..AND-12.09)
 */
class DetectionController(
    private val engine: NewsClassifierEngine,
    private val taskSubmitter: (Runnable) -> Future<*> = { task ->
        val futureTask = FutureTask(task, Unit)
        ForkJoinPool.commonPool().execute(futureTask)
        futureTask
    },
    val maxConcurrentInferences: Int = 1,
    val maxQueuedInferences: Int = 1,
    val maxRetries: Int = 2,
    private val maxChars: Int = BoundedInputReader.MAX_INPUT_CHARS,
    private val logger: RedactingDiagnosticLogger? = null
) : AutoCloseable {

    private val requestSeq = AtomicLong(0L)
    private val activeRequestId = AtomicLong(0L)
    private val closed = AtomicBoolean(false)
    private val inferencePermits = Semaphore(maxConcurrentInferences, true)

    private val activeInferences = AtomicInteger(0)
    private val maxObservedActive = AtomicInteger(0)
    private val queuedInferences = AtomicInteger(0)
    private val maxObservedQueued = AtomicInteger(0)

    private val lock = Any()
    private var inFlightFuture: Future<*>? = null
    private var lastTitle: String = ""
    private var lastContent: String = ""
    private var currentRetryCount: Int = 0

    @Volatile
    private var currentState: DetectionUiState = DetectionUiState.Idle()
    private val listeners = CopyOnWriteArrayList<(DetectionUiState) -> Unit>()

    val state: DetectionUiState
        get() = currentState

    val peakActiveInferences: Int
        get() = maxObservedActive.get()

    val peakQueuedInferences: Int
        get() = maxObservedQueued.get()

    val isOfflineOnly: Boolean
        get() = engine.isOfflineOnly

    fun subscribe(listener: (DetectionUiState) -> Unit): () -> Unit {
        listeners.add(listener)
        // Re-subscribe / rotasi hanya memutar ulang state aktif tanpa memicu inferensi baru.
        listener(currentState)
        return { listeners.remove(listener) }
    }

    fun submit(title: String, content: String): Future<*>? {
        if (closed.get()) return null

        val validation = NewsInputValidator.validate(title, content, maxChars)
        if (validation is InputValidationResult.Rejected) {
            val reqId = requestSeq.incrementAndGet()
            activeRequestId.set(reqId)
            publish(
                DetectionUiState.Error(
                    requestId = reqId,
                    activeInputKey = "",
                    userMessage = validation.userMessage,
                    recoveryAction = "Perbaiki input lalu tekan Analisis Berita.",
                    canRetry = false,
                    retryCount = 0
                )
            )
            return null
        }

        val valid = validation as InputValidationResult.Valid
        val inputKey = "${valid.title}|${valid.content}"

        synchronized(lock) {
            // Suppress klik ganda untuk input identik yang sedang berjalan.
            val st = currentState
            if (st is DetectionUiState.Loading && st.activeInputKey == inputKey) {
                return inFlightFuture
            }
            lastTitle = valid.title
            lastContent = valid.content
            currentRetryCount = 0
            return launchLocked(valid.title, valid.content, inputKey, retryAttempt = 0)
        }
    }

    fun retry(): Future<*>? {
        if (closed.get()) return null
        synchronized(lock) {
            val st = currentState
            if (st !is DetectionUiState.Error || !st.canRetry) {
                return null
            }
            if (currentRetryCount >= maxRetries) {
                publish(
                    st.copy(
                        canRetry = false,
                        recoveryAction = "Batas percobaan ulang ($maxRetries) tercapai. Ubah input atau periksa data."
                    )
                )
                return null
            }
            currentRetryCount += 1
            val inputKey = "$lastTitle|$lastContent"
            return launchLocked(lastTitle, lastContent, inputKey, retryAttempt = currentRetryCount)
        }
    }

    fun reset() {
        synchronized(lock) {
            activeRequestId.incrementAndGet()
            inFlightFuture?.cancel(true)
            inFlightFuture = null
            lastTitle = ""
            lastContent = ""
            currentRetryCount = 0
            publish(DetectionUiState.Idle())
        }
    }

    fun onScreenExited() {
        close()
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            synchronized(lock) {
                activeRequestId.incrementAndGet()
                inFlightFuture?.cancel(true)
                inFlightFuture = null
            }
        }
    }

    private fun launchLocked(title: String, content: String, inputKey: String, retryAttempt: Int): Future<*>? {
        // Batalkan pekerjaan lama agar latest-wins terjaga tanpa kebocoran state.
        inFlightFuture?.cancel(true)

        val reqId = requestSeq.incrementAndGet()
        activeRequestId.set(reqId)

        val qNow = queuedInferences.incrementAndGet()
        if (qNow > maxQueuedInferences) {
            queuedInferences.decrementAndGet()
            publish(
                DetectionUiState.Error(
                    requestId = reqId,
                    activeInputKey = inputKey,
                    userMessage = "Antrean analisis sedang penuh.",
                    recoveryAction = "Tunggu sebentar lalu coba lagi.",
                    canRetry = retryAttempt < maxRetries,
                    retryCount = retryAttempt
                )
            )
            return null
        }
        updatePeak(maxObservedQueued, qNow)

        publish(DetectionUiState.Loading(requestId = reqId, activeInputKey = inputKey))

        val future = taskSubmitter(
            Runnable {
                var permitAcquired = false
                try {
                    if (!closed.get() && activeRequestId.get() == reqId) {
                        // Bersihkan flag interupsi sisa dari task lama pada thread pool bersama.
                        Thread.interrupted()
                    }
                    inferencePermits.acquire()
                    permitAcquired = true
                    queuedInferences.decrementAndGet()

                    if (closed.get() || activeRequestId.get() != reqId || Thread.currentThread().isInterrupted) {
                        return@Runnable
                    }

                    val activeNow = activeInferences.incrementAndGet()
                    updatePeak(maxObservedActive, activeNow)

                    val result = try {
                        engine.predict(title, content)
                    } finally {
                        activeInferences.decrementAndGet()
                    }

                    if (closed.get() || activeRequestId.get() != reqId || Thread.currentThread().isInterrupted) {
                        return@Runnable
                    }

                    val labelText = when (result.label) {
                        FakeNewsClassifier.LABEL_FAKE -> "FAKE NEWS"
                        FakeNewsClassifier.LABEL_REAL -> "REAL NEWS"
                        else -> "UNCERTAIN"
                    }

                    publishIfLatest(
                        reqId,
                        DetectionUiState.Success(
                            requestId = reqId,
                            activeInputKey = inputKey,
                            result = result,
                            labelText = labelText,
                            retryCount = retryAttempt
                        )
                    )
                } catch (e: CancellationException) {
                    throw e
                } catch (_: InterruptedException) {
                    // Clear interrupt status before returning worker thread to shared pool.
                    Thread.interrupted()
                } catch (t: Throwable) {
                    logger?.log("DetectionController", "Inference error: ${t.message}")
                    val canRetryNext = retryAttempt < maxRetries
                    publishIfLatest(
                        reqId,
                        DetectionUiState.Error(
                            requestId = reqId,
                            activeInputKey = inputKey,
                            userMessage = UserErrorMapper.toSafeMessage(t),
                            recoveryAction = if (canRetryNext) {
                                "Tekan Coba Lagi untuk mengulang analisis."
                            } else {
                                "Batas percobaan ulang ($maxRetries) tercapai. Ubah input lalu coba lagi."
                            },
                            canRetry = canRetryNext,
                            retryCount = retryAttempt
                        )
                    )
                } finally {
                    if (!permitAcquired) {
                        queuedInferences.decrementAndGet()
                    } else {
                        inferencePermits.release()
                    }
                    Thread.interrupted()
                }
            }
        )
        inFlightFuture = future
        return future
    }

    private fun publishIfLatest(reqId: Long, newState: DetectionUiState): Boolean = synchronized(lock) {
        if (closed.get() || activeRequestId.get() != reqId) {
            return false
        }
        publish(newState)
        true
    }

    private fun publish(newState: DetectionUiState) {
        currentState = newState
        for (listener in listeners) {
            listener(newState)
        }
    }

    private fun updatePeak(target: AtomicInteger, candidate: Int) {
        var current = target.get()
        while (candidate > current && !target.compareAndSet(current, candidate)) {
            current = target.get()
        }
    }
}
