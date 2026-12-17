package com.example.fakenewsdetection.ui.detect

import com.example.fakenewsdetection.domain.NewsClassification

sealed interface DetectUiState {
    val title: String
    val content: String
    val modelStatus: String

    data class Idle(
        override val title: String = "",
        override val content: String = "",
        override val modelStatus: String = "2 model aktif • Bahasa dipilih otomatis"
    ) : DetectUiState

    data class Loading(
        override val title: String,
        override val content: String,
        override val modelStatus: String = "Menganalisis berita secara offline..."
    ) : DetectUiState

    data class Success(
        override val title: String,
        override val content: String,
        override val modelStatus: String = "2 model aktif • Bahasa dipilih otomatis",
        val result: NewsClassification
    ) : DetectUiState

    data class Error(
        override val title: String,
        override val content: String,
        override val modelStatus: String = "2 model aktif • Bahasa dipilih otomatis",
        val message: String,
        val canRetry: Boolean = false
    ) : DetectUiState
}
