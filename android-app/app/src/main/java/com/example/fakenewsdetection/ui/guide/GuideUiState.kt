package com.example.fakenewsdetection.ui.guide

import com.example.fakenewsdetection.domain.GuideSection

sealed interface GuideUiState {
    data class Ready(val sections: List<GuideSection>, val selectedSectionId: String? = null) : GuideUiState
}
