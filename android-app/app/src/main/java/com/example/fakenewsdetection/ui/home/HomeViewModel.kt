package com.example.fakenewsdetection.ui.home

import androidx.lifecycle.ViewModel
import com.example.fakenewsdetection.domain.ManageHistoryUseCase
import dagger.hilt.android.lifecycle.HiltViewModel
import javax.inject.Inject
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

@HiltViewModel
class HomeViewModel @Inject constructor(private val manageHistoryUseCase: ManageHistoryUseCase) : ViewModel() {

    private val _uiState = MutableStateFlow<HomeUiState>(HomeUiState.Ready())
    val uiState: StateFlow<HomeUiState> = _uiState.asStateFlow()

    init {
        refreshSummary()
    }

    fun refreshSummary() {
        val count = runCatching { manageHistoryUseCase.loadAll().size }.getOrDefault(0)
        _uiState.value = HomeUiState.Ready(savedHistoryCount = count)
    }
}
