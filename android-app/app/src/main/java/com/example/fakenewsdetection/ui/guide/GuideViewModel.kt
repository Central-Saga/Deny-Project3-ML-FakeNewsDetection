package com.example.fakenewsdetection.ui.guide

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.example.fakenewsdetection.core.DispatcherProvider
import com.example.fakenewsdetection.domain.GetGuideSectionsUseCase
import dagger.hilt.android.lifecycle.HiltViewModel
import javax.inject.Inject
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

@HiltViewModel
class GuideViewModel @Inject constructor(
    private val getGuideSectionsUseCase: GetGuideSectionsUseCase,
    private val dispatchers: DispatcherProvider
) : ViewModel() {

    private val _uiState = MutableStateFlow<GuideUiState>(
        GuideUiState.Ready(sections = emptyList(), selectedSectionId = null)
    )
    val uiState: StateFlow<GuideUiState> = _uiState.asStateFlow()

    init {
        viewModelScope.launch(dispatchers.main) {
            val sections = getGuideSectionsUseCase.execute()
            _uiState.value = GuideUiState.Ready(
                sections = sections,
                selectedSectionId = sections.firstOrNull()?.id
            )
        }
    }

    fun onSelectSection(sectionId: String) {
        val current = _uiState.value
        if (current is GuideUiState.Ready && current.sections.any { it.id == sectionId }) {
            _uiState.value = current.copy(selectedSectionId = sectionId)
        }
    }
}
