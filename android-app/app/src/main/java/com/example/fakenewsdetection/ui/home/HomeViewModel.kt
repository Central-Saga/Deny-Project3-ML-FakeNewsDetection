package com.example.fakenewsdetection.ui.home

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.example.fakenewsdetection.core.DispatcherProvider
import com.example.fakenewsdetection.domain.ManageHistoryUseCase
import dagger.hilt.android.lifecycle.HiltViewModel
import javax.inject.Inject
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

@HiltViewModel
class HomeViewModel @Inject constructor(
    private val manageHistoryUseCase: ManageHistoryUseCase,
    private val dispatchers: DispatcherProvider
) : ViewModel() {

    private val _uiState = MutableStateFlow<HomeUiState>(HomeUiState.Ready())
    val uiState: StateFlow<HomeUiState> = _uiState.asStateFlow()

    init {
        refreshSummary()
    }

    fun refreshSummary() {
        viewModelScope.launch(dispatchers.main) {
            val count = try {
                manageHistoryUseCase.loadAll().size
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                0
            }
            _uiState.value = HomeUiState.Ready(savedHistoryCount = count)
        }
    }
}
