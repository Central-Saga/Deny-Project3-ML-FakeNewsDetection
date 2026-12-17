package com.example.fakenewsdetection.robustness

import com.example.fakenewsdetection.FakeNewsClassifier

/**
 * Kontrak abstraksi mesin klasifikasi berita agar jalur prediksi dapat
 * diuji secara murni di JVM memakai fake tanpa membuka Activity maupun
 * memuat interpreter ONNX asli (AND-02.10, AND-04.10, AND-12.09).
 */
interface NewsClassifierEngine {
    val isOfflineOnly: Boolean
        get() = true

    fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult
}
