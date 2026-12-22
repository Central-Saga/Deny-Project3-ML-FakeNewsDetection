package com.example.fakenewsdetection.ml

import android.content.res.AssetManager
import com.example.fakenewsdetection.FakeNewsClassifier
import com.example.fakenewsdetection.core.DefaultDispatcher
import com.example.fakenewsdetection.domain.DetectedNewsLanguage
import com.example.fakenewsdetection.domain.NewsAnalyzerEngine
import com.example.fakenewsdetection.domain.NewsClassification
import com.example.fakenewsdetection.domain.NewsLabel
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.withContext

/**
 * Adaptor lapisan ML untuk domain [NewsAnalyzerEngine].
 * Inisialisasi [FakeNewsClassifier] dilakukan secara lazy agar konstruksi DI
 * tidak memuat aset besar atau native ONNX sebelum analisis benar-benar dipanggil.
 * Seluruh inferensi melalui [classify] dipindahkan off-main-thread via `withContext`.
 */
@Singleton
class OnnxNewsAnalyzerEngine private constructor(
    val inferenceDispatcher: CoroutineDispatcher,
    private val classifierRunner: (String, String) -> FakeNewsClassifier.PredictionResult,
    private val closeAction: () -> Unit
) : NewsAnalyzerEngine,
    AutoCloseable {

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
        analyze(title = title, content = content)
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
