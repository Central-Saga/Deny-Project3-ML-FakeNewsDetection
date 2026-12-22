package com.example.fakenewsdetection.ui.detect

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.example.fakenewsdetection.core.DispatcherProvider
import com.example.fakenewsdetection.core.SafeErrorFormatter
import com.example.fakenewsdetection.domain.ClassifyNewsUseCase
import com.example.fakenewsdetection.domain.DomainInputValidator
import com.example.fakenewsdetection.domain.DomainValidationResult
import dagger.hilt.android.lifecycle.HiltViewModel
import java.util.concurrent.atomic.AtomicLong
import javax.inject.Inject
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

@HiltViewModel
class DetectViewModel @Inject constructor(
    private val classifyNewsUseCase: ClassifyNewsUseCase,
    private val dispatchers: DispatcherProvider
) : ViewModel() {

    private val _uiState = MutableStateFlow<DetectUiState>(DetectUiState.Idle())
    val uiState: StateFlow<DetectUiState> = _uiState.asStateFlow()

    private val latestRequestId = AtomicLong(0L)
    private var activeJob: Job? = null

    fun onTitleChanged(newTitle: String) {
        val current = _uiState.value
        _uiState.value = DetectUiState.Idle(
            title = newTitle,
            content = current.content
        )
    }

    fun onContentChanged(newContent: String) {
        val current = _uiState.value
        _uiState.value = DetectUiState.Idle(
            title = current.title,
            content = newContent
        )
    }

    fun onAnalyzeClicked() {
        val current = _uiState.value
        when (val validation = DomainInputValidator.validate(current.title, current.content)) {
            is DomainValidationResult.Invalid -> {
                _uiState.value = DetectUiState.Error(
                    title = current.title,
                    content = current.content,
                    message = validation.message,
                    canRetry = false
                )
            }
            is DomainValidationResult.Valid -> {
                launchAnalysis(validation.title, validation.content)
            }
        }
    }

    fun onRetryClicked() {
        val current = _uiState.value
        if (current is DetectUiState.Error && current.canRetry) {
            onAnalyzeClicked()
        }
    }

    fun onResetClicked() {
        latestRequestId.incrementAndGet()
        activeJob?.cancel()
        activeJob = null
        _uiState.value = DetectUiState.Idle()
    }

    private fun launchAnalysis(title: String, content: String) {
        val requestId = latestRequestId.incrementAndGet()
        activeJob?.cancel()
        _uiState.value = DetectUiState.Loading(title = title, content = content)
        activeJob = viewModelScope.launch(dispatchers.main) {
            try {
                val classification = classifyNewsUseCase.execute(title = title, content = content)
                if (requestId == latestRequestId.get()) {
                    _uiState.value = DetectUiState.Success(
                        title = title,
                        content = content,
                        result = classification
                    )
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                if (requestId == latestRequestId.get()) {
                    _uiState.value = DetectUiState.Error(
                        title = title,
                        content = content,
                        message = SafeErrorFormatter.format(e),
                        canRetry = true
                    )
                }
            }
        }
    }
}
