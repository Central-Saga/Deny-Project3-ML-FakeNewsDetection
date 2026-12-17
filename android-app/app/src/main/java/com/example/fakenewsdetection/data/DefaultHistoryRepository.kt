package com.example.fakenewsdetection.data

import com.example.fakenewsdetection.LocalHistoryManager
import com.example.fakenewsdetection.core.DispatcherProvider
import com.example.fakenewsdetection.domain.HistoryEntry
import com.example.fakenewsdetection.domain.HistoryRepository
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext

@Singleton
class DefaultHistoryRepository @Inject constructor(
    private val localHistoryManager: LocalHistoryManager,
    private val dispatchers: DispatcherProvider
) : HistoryRepository {

    override fun observeHistory(): Flow<List<HistoryEntry>> = flow {
        emit(readMappedHistory())
    }.flowOn(dispatchers.io)

    override suspend fun getHistory(): List<HistoryEntry> = withContext(dispatchers.io) {
        readMappedHistory()
    }

    override suspend fun saveRecord(title: String, content: String, prediction: String, score: Double) = withContext(dispatchers.io) {
        localHistoryManager.saveHistory(
            title = title,
            content = content,
            prediction = prediction,
            score = score
        )
    }

    override suspend fun deleteRecord(id: Long) = withContext(dispatchers.io) {
        localHistoryManager.deleteHistory(id)
    }

    override suspend fun clearHistory() = withContext(dispatchers.io) {
        localHistoryManager.clearHistory()
    }

    private fun readMappedHistory(): List<HistoryEntry> = localHistoryManager.getHistory().map { item ->
        HistoryEntry(
            id = item.id,
            title = item.title,
            content = item.content,
            prediction = item.prediction,
            score = item.score,
            timestamp = item.timestamp
        )
    }
}
