package com.example.fakenewsdetection.ui.home

sealed interface HomeUiState {
    data class Ready(
        val appTitle: String = "FakeNews AI",
        val subtitle: String = "Deteksi kredibilitas artikel berita secara 100% offline dengan ONNX Runtime di perangkat Android.",
        val savedHistoryCount: Int = 0
    ) : HomeUiState
}
