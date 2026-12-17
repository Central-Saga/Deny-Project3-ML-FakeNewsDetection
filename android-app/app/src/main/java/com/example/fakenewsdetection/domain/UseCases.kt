package com.example.fakenewsdetection.domain

import javax.inject.Inject
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.Flow

object DomainInputValidator {
    const val MAX_COMBINED_CHARS: Int = 10_000

    fun validate(title: String, content: String): DomainValidationResult {
        val cleanTitle = title.trim()
        val cleanContent = content.trim()
        return when {
            cleanTitle.isBlank() -> DomainValidationResult.Invalid("Judul berita harus diisi.")
            cleanContent.isBlank() -> DomainValidationResult.Invalid("Isi berita harus diisi.")
            cleanTitle.length + cleanContent.length > MAX_COMBINED_CHARS ->
                DomainValidationResult.Invalid("Teks terlalu panjang (maksimum $MAX_COMBINED_CHARS karakter).")
            else -> DomainValidationResult.Valid(title = cleanTitle, content = cleanContent)
        }
    }
}

class ClassifyNewsUseCase @Inject constructor(
    private val newsAnalysisRepository: NewsAnalysisRepository,
    private val historyRepository: HistoryRepository
) {
    suspend fun execute(title: String, content: String): NewsClassification {
        val result = newsAnalysisRepository.analyzeNews(title = title, content = content)
        try {
            historyRepository.saveRecord(
                title = title,
                content = content,
                prediction = result.displayLabel,
                score = result.score
            )
        } catch (e: CancellationException) {
            throw e
        } catch (_: Exception) {
            // History persistence failure must not break classification display.
        }
        return result
    }
}

class ManageHistoryUseCase @Inject constructor(private val historyRepository: HistoryRepository) {
    fun observeAll(): Flow<List<HistoryEntry>> = historyRepository.observeHistory()
    suspend fun loadAll(): List<HistoryEntry> = historyRepository.getHistory()
    suspend fun delete(id: Long) = historyRepository.deleteRecord(id)
    suspend fun clearAll() = historyRepository.clearHistory()
}

class GetGuideSectionsUseCase @Inject constructor(private val guideRepository: GuideRepository) {
    fun observe(): Flow<List<GuideSection>> = guideRepository.observeGuideSections()
    suspend fun execute(): List<GuideSection> = guideRepository.getGuideSections()
}
