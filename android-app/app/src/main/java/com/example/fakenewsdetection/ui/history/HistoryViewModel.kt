package com.example.fakenewsdetection.ui.history

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.example.fakenewsdetection.core.DispatcherProvider
import com.example.fakenewsdetection.domain.ManageHistoryUseCase
import dagger.hilt.android.lifecycle.HiltViewModel
import javax.inject.Inject
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

@HiltViewModel
class HistoryViewModel @Inject constructor(
    private val manageHistoryUseCase: ManageHistoryUseCase,
    private val dispatchers: DispatcherProvider
) : ViewModel() {

    private val _uiState = MutableStateFlow<HistoryUiState>(HistoryUiState.Empty)
    val uiState: StateFlow<HistoryUiState> = _uiState.asStateFlow()

    init {
        refresh()
    }

    fun refresh() {
        viewModelScope.launch(dispatchers.main) {
            val entries = manageHistoryUseCase.loadAll()
            _uiState.value = if (entries.isEmpty()) {
                HistoryUiState.Empty
            } else {
                HistoryUiState.Content(entries)
            }
        }
    }

    fun onDeleteItem(id: Long) {
        viewModelScope.launch(dispatchers.main) {
            manageHistoryUseCase.delete(id)
            refresh()
        }
    }

    fun onClearAll() {
        viewModelScope.launch(dispatchers.main) {
            manageHistoryUseCase.clearAll()
            refresh()
        }
    }
}
