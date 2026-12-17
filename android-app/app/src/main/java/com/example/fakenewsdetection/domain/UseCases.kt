package com.example.fakenewsdetection.domain

import javax.inject.Inject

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

class ClassifyNewsUseCase @Inject constructor(private val engine: NewsAnalyzerEngine, private val historyRepository: HistoryRepository) {
    val isOfflineOnly: Boolean
        get() = engine.isOfflineOnly

    fun execute(title: String, content: String): NewsClassification {
        val result = engine.analyze(title, content)
        runCatching {
            historyRepository.save(
                title = title,
                content = content,
                prediction = result.displayLabel,
                score = result.score
            )
        }
        return result
    }
}

class ManageHistoryUseCase @Inject constructor(private val historyRepository: HistoryRepository) {
    fun loadAll(): List<HistoryEntry> = historyRepository.getAll()
    fun delete(id: Long) = historyRepository.delete(id)
    fun clearAll() = historyRepository.clearAll()
}

class GetGuideSectionsUseCase @Inject constructor(private val guideRepository: GuideRepository) {
    fun execute(): List<GuideSection> = guideRepository.getGuideSections()
}
