package com.example.fakenewsdetection.ui.history

import com.example.fakenewsdetection.domain.HistoryEntry

sealed interface HistoryUiState {
    data object Empty : HistoryUiState
    data class Content(val items: List<HistoryEntry>) : HistoryUiState
}
