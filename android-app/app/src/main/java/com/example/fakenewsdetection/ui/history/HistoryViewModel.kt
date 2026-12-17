package com.example.fakenewsdetection.ui.history

import androidx.lifecycle.ViewModel
import com.example.fakenewsdetection.domain.ManageHistoryUseCase
import dagger.hilt.android.lifecycle.HiltViewModel
import javax.inject.Inject
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

@HiltViewModel
class HistoryViewModel @Inject constructor(private val manageHistoryUseCase: ManageHistoryUseCase) : ViewModel() {

    private val _uiState = MutableStateFlow<HistoryUiState>(HistoryUiState.Empty)
    val uiState: StateFlow<HistoryUiState> = _uiState.asStateFlow()

    init {
        refresh()
    }

    fun refresh() {
        val entries = manageHistoryUseCase.loadAll()
        _uiState.value = if (entries.isEmpty()) {
            HistoryUiState.Empty
        } else {
            HistoryUiState.Content(entries)
        }
    }

    fun onDeleteItem(id: Long) {
        manageHistoryUseCase.delete(id)
        refresh()
    }

    fun onClearAll() {
        manageHistoryUseCase.clearAll()
        refresh()
    }
}
