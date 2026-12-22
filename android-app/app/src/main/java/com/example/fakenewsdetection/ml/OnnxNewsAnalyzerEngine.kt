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

/**
 * Adaptor lapisan ML untuk domain [NewsAnalyzerEngine].
 * Inisialisasi [FakeNewsClassifier] dilakukan secara lazy agar konstruksi DI
 * tidak memuat aset besar atau native ONNX sebelum analisis benar-benar dipanggil.
 */
@Singleton
class OnnxNewsAnalyzerEngine @Inject constructor(
    private val assetManager: AssetManager,
    @DefaultDispatcher defaultDispatcher: CoroutineDispatcher
) : NewsAnalyzerEngine,
    AutoCloseable {

    val inferenceDispatcher: CoroutineDispatcher = defaultDispatcher

    private val delegate = lazy { FakeNewsClassifier(assetManager) }

    override val isOfflineOnly: Boolean = true

    override fun analyze(title: String, content: String): NewsClassification {
        val prediction = delegate.value.predictAuto(title, content)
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
        if (delegate.isInitialized()) {
            delegate.value.close()
        }
    }
}
