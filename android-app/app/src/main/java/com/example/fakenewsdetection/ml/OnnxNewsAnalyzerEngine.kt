package com.example.fakenewsdetection.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.res.AssetManager
import com.example.fakenewsdetection.FakeNewsClassifier
import com.example.fakenewsdetection.SvmScorer
import com.example.fakenewsdetection.core.DefaultDispatcher
import com.example.fakenewsdetection.domain.DetectedNewsLanguage
import com.example.fakenewsdetection.domain.NewsAnalyzerEngine
import com.example.fakenewsdetection.domain.NewsClassification
import com.example.fakenewsdetection.domain.NewsLabel
import java.io.Closeable
import java.nio.FloatBuffer
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

data class TensorBufferSpec(val resolvedShape: LongArray, val bufferElementCount: Int) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is TensorBufferSpec) return false
        return bufferElementCount == other.bufferElementCount && resolvedShape.contentEquals(other.resolvedShape)
    }

    override fun hashCode(): Int = 31 * resolvedShape.contentHashCode() + bufferElementCount
}

/**
 * Menurunkan shape konkret dan jumlah elemen buffer input langsung dari
 * metadata `TensorInfo.shape` ONNX (DEV-03.03) tanpa hardcode dimensi tensor.
 */
internal fun resolveBufferSpecFromTensorShape(rawShape: LongArray): TensorBufferSpec {
    require(rawShape.isNotEmpty()) { "Tensor metadata shape must not be empty" }
    val resolved = LongArray(rawShape.size) { index ->
        val dim = rawShape[index]
        if (index == 0 && dim <= 0L) {
            1L
        } else {
            require(dim > 0L) { "Non-batch tensor dimension at index $index must be positive, got $dim" }
            dim
        }
    }
    var total = 1L
    for (dim in resolved) {
        total = Math.multiplyExact(total, dim)
    }
    require(total in 1L..Int.MAX_VALUE.toLong()) { "Buffer element count out of bounds: $total" }
    return TensorBufferSpec(resolvedShape = resolved, bufferElementCount = total.toInt())
}

/**
 * Adaptor tunggal SDK `ai.onnxruntime.*` di paket `ml/` (AND-20.03, DEV-03.01, DEV-03.03, AND-05.06).
 *
 * - Mengimplementasikan [NewsAnalyzerEngine] dan [Closeable].
 * - Memuat [OrtSession] secara lazy agar konstruksi DI tidak memuat native library saat startup/Robolectric.
 * - Menserialisasi inferensi dengan [Mutex] di dalam `withContext(inferenceDispatcher)`.
 * - Menurunkan seluruh ukuran buffer & shape tensor dari metadata `session.inputInfo` / `session.outputInfo`.
 */
@Singleton
class OnnxNewsAnalyzerEngine private constructor(
    val inferenceDispatcher: CoroutineDispatcher,
    private val classifierRunner: (String, String) -> FakeNewsClassifier.PredictionResult,
    private val closeAction: () -> Unit
) : NewsAnalyzerEngine,
    Closeable {

    private val inferenceMutex = Mutex()

    @Inject
    constructor(
        assetManager: AssetManager,
        @DefaultDispatcher defaultDispatcher: CoroutineDispatcher
    ) : this(
        inferenceDispatcher = defaultDispatcher,
        delegate = lazy { FakeNewsClassifier(assetManager) }
    )

    private constructor(
        inferenceDispatcher: CoroutineDispatcher,
        delegate: Lazy<FakeNewsClassifier>
    ) : this(
        inferenceDispatcher = inferenceDispatcher,
        classifierRunner = { title, content -> delegate.value.predictAuto(title, content) },
        closeAction = {
            if (delegate.isInitialized()) {
                delegate.value.close()
            }
        }
    )

    companion object {
        private const val EN_ONNX_ASSET = "fake_news_model_en_v13.onnx"
        private const val ID_ONNX_ASSET = "fake_news_model_id_political_v3.onnx"

        internal fun createScorerFromAssets(assets: AssetManager): SvmScorer = MetadataDrivenOnnxScorer(
            modelBytesEn = assets.open(EN_ONNX_ASSET).use { it.readBytes() },
            modelBytesId = assets.open(ID_ONNX_ASSET).use { it.readBytes() }
        )

        internal fun createScorerFromBytes(modelBytesEn: ByteArray, modelBytesId: ByteArray): SvmScorer =
            MetadataDrivenOnnxScorer(modelBytesEn = modelBytesEn, modelBytesId = modelBytesId)

        internal fun createForTesting(
            dispatcher: CoroutineDispatcher,
            runner: (String, String) -> FakeNewsClassifier.PredictionResult
        ): OnnxNewsAnalyzerEngine = OnnxNewsAnalyzerEngine(
            inferenceDispatcher = dispatcher,
            classifierRunner = runner,
            closeAction = {}
        )
    }

    override val isOfflineOnly: Boolean = true

    override suspend fun classify(title: String, content: String): NewsClassification = withContext(inferenceDispatcher) {
        inferenceMutex.withLock {
            analyze(title = title, content = content)
        }
    }

    override fun analyze(title: String, content: String): NewsClassification {
        val prediction = classifierRunner(title, content)
        val label = when (prediction.label) {
            FakeNewsClassifier.LABEL_FAKE -> NewsLabel.FAKE
            FakeNewsClassifier.LABEL_REAL -> NewsLabel.REAL
            else -> NewsLabel.UNCERTAIN
        }
        val language = when (prediction.language) {
            FakeNewsClassifier.ModelLanguage.INDONESIAN -> DetectedNewsLanguage.INDONESIAN
            FakeNewsClassifier.ModelLanguage.ENGLISH -> DetectedNewsLanguage.ENGLISH
        }
        return NewsClassification(
            label = label,
            score = prediction.score,
            language = language
        )
    }

    override fun close() {
        closeAction()
    }
}

private class MetadataDrivenOnnxScorer(modelBytesEn: ByteArray, modelBytesId: ByteArray) : SvmScorer {

    private val environment: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val englishSession: OrtSession = environment.createSession(modelBytesEn)
    private val indonesianSession: OrtSession = environment.createSession(modelBytesId)

    private fun createTensorFromMetadata(session: OrtSession, inputName: String, values: FloatArray): OnnxTensor {
        val nodeInfo = requireNotNull(session.inputInfo[inputName]) {
            "Missing ONNX input metadata for tensor '$inputName'"
        }
        val tensorInfo = requireNotNull(nodeInfo.info as? TensorInfo) {
            "Input '$inputName' is not a TensorInfo"
        }
        val spec = resolveBufferSpecFromTensorShape(tensorInfo.shape)
        require(values.size == spec.bufferElementCount) {
            "Input '$inputName' size ${values.size} does not match metadata element count ${spec.bufferElementCount}"
        }
        val buffer = FloatBuffer.allocate(spec.bufferElementCount)
        buffer.put(values)
        buffer.rewind()
        return OnnxTensor.createTensor(environment, buffer, spec.resolvedShape)
    }

    private fun verifyOutputMetadata(session: OrtSession) {
        val outputName = requireNotNull(session.outputNames.firstOrNull()) {
            "ONNX session exposes no outputs"
        }
        requireNotNull(session.outputInfo[outputName]?.info as? TensorInfo) {
            "Output '$outputName' metadata is missing TensorInfo"
        }
    }

    override fun scoreEnglish(wordTfidf: FloatArray, charTfidf: FloatArray): Double {
        verifyOutputMetadata(englishSession)
        val inputNames = englishSession.inputNames.toList()
        require(inputNames.size >= 2) { "English ONNX model must expose at least 2 inputs" }
        val wordName = inputNames.firstOrNull { it == "word_tfidf" } ?: inputNames[0]
        val charName = inputNames.firstOrNull { it == "char_tfidf" } ?: inputNames[1]

        createTensorFromMetadata(englishSession, wordName, wordTfidf).use { wordTensor ->
            createTensorFromMetadata(englishSession, charName, charTfidf).use { charTensor ->
                englishSession.run(mapOf(wordName to wordTensor, charName to charTensor)).use { result ->
                    @Suppress("UNCHECKED_CAST")
                    val output = result[0].value as Array<FloatArray>
                    return output[0][0].toDouble()
                }
            }
        }
    }

    override fun scoreIndonesian(tfidf: FloatArray): Double {
        verifyOutputMetadata(indonesianSession)
        val inputName = requireNotNull(indonesianSession.inputNames.firstOrNull()) {
            "Indonesian ONNX model exposes no inputs"
        }
        createTensorFromMetadata(indonesianSession, inputName, tfidf).use { inputTensor ->
            indonesianSession.run(mapOf(inputName to inputTensor)).use { result ->
                @Suppress("UNCHECKED_CAST")
                val output = result[0].value as Array<FloatArray>
                return output[0][0].toDouble()
            }
        }
    }

    override fun close() {
        indonesianSession.close()
        englishSession.close()
    }
}
