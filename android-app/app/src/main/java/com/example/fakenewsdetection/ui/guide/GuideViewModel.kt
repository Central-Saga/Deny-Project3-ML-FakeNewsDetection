package com.example.fakenewsdetection.ui.guide

import androidx.lifecycle.ViewModel
import com.example.fakenewsdetection.domain.GetGuideSectionsUseCase
import dagger.hilt.android.lifecycle.HiltViewModel
import javax.inject.Inject
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

@HiltViewModel
class GuideViewModel @Inject constructor(private val getGuideSectionsUseCase: GetGuideSectionsUseCase) : ViewModel() {

    private val initialSections = getGuideSectionsUseCase.execute()

    private val _uiState = MutableStateFlow<GuideUiState>(
        GuideUiState.Ready(
            sections = initialSections,
            selectedSectionId = initialSections.firstOrNull()?.id
        )
    )
    val uiState: StateFlow<GuideUiState> = _uiState.asStateFlow()

    fun onSelectSection(sectionId: String) {
        val current = _uiState.value
        if (current is GuideUiState.Ready && current.sections.any { it.id == sectionId }) {
            _uiState.value = current.copy(selectedSectionId = sectionId)
        }
    }
}
