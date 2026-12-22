package com.example.fakenewsdetection.domain

import kotlinx.coroutines.flow.Flow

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

sealed interface AnalysisOutcome {
    data class Confident(val classification: NewsClassification) : AnalysisOutcome
    data class Uncertain(val score: Double, val reason: String) : AnalysisOutcome
    data class Failure(val message: String, val recoverable: Boolean) : AnalysisOutcome
}

interface NewsAnalyzerEngine {
    val isOfflineOnly: Boolean
        get() = true

    suspend fun classify(title: String, content: String): NewsClassification = analyze(title, content)

    fun analyze(title: String, content: String): NewsClassification
}

interface NewsAnalysisRepository {
    suspend fun analyzeNews(title: String, content: String): NewsClassification
}

interface HistoryRepository {
    fun observeHistory(): Flow<List<HistoryEntry>>
    suspend fun getHistory(): List<HistoryEntry>
    suspend fun saveRecord(title: String, content: String, prediction: String, score: Double)
    suspend fun deleteRecord(id: Long)
    suspend fun clearHistory()
}

interface GuideRepository {
    fun observeGuideSections(): Flow<List<GuideSection>>
    suspend fun getGuideSections(): List<GuideSection>
}
