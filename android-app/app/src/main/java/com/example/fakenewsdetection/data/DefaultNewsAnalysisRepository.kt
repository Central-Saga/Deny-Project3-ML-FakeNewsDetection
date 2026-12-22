package com.example.fakenewsdetection.data

import com.example.fakenewsdetection.core.DispatcherProvider
import com.example.fakenewsdetection.domain.NewsAnalysisRepository
import com.example.fakenewsdetection.domain.NewsAnalyzerEngine
import com.example.fakenewsdetection.domain.NewsClassification
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.withContext

@Singleton
class DefaultNewsAnalysisRepository @Inject constructor(
    private val engine: NewsAnalyzerEngine,
    private val dispatchers: DispatcherProvider
) : NewsAnalysisRepository {

    override suspend fun analyzeNews(title: String, content: String): NewsClassification = withContext(dispatchers.default) {
        engine.classify(title = title, content = content)
    }
}
