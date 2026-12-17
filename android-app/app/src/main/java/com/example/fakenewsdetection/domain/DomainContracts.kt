package com.example.fakenewsdetection.domain

enum class NewsLabel {
    FAKE,
    REAL,
    UNCERTAIN
}

enum class DetectedNewsLanguage {
    ENGLISH,
    INDONESIAN
}

data class NewsClassification(val label: NewsLabel, val score: Double, val language: DetectedNewsLanguage) {
    val displayLabel: String
        get() = when (label) {
            NewsLabel.FAKE -> "FAKE NEWS"
            NewsLabel.REAL -> "REAL NEWS"
            NewsLabel.UNCERTAIN -> "UNCERTAIN"
        }
}

data class HistoryEntry(
    val id: Long,
    val title: String,
    val content: String,
    val prediction: String,
    val score: Double,
    val timestamp: Long
)

data class GuideSection(val id: String, val title: String, val body: String)

sealed interface DomainValidationResult {
    data class Valid(val title: String, val content: String) : DomainValidationResult
    data class Invalid(val message: String) : DomainValidationResult
}

interface NewsAnalyzerEngine {
    val isOfflineOnly: Boolean
        get() = true

    fun analyze(title: String, content: String): NewsClassification
}

interface HistoryRepository {
    fun getAll(): List<HistoryEntry>
    fun save(title: String, content: String, prediction: String, score: Double)
    fun delete(id: Long)
    fun clearAll()
}

interface GuideRepository {
    fun getGuideSections(): List<GuideSection>
}
