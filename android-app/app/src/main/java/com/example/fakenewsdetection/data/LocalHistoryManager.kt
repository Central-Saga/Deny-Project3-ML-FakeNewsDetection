package com.example.fakenewsdetection.data

import android.content.Context
import dagger.hilt.android.qualifiers.ApplicationContext
import javax.inject.Inject
import javax.inject.Singleton
import org.json.JSONArray
import org.json.JSONObject

data class DetectionHistory(
    val id: Long,
    val title: String,
    val content: String,
    val prediction: String,
    val score: Double,
    val timestamp: Long
)

@Singleton
class LocalHistoryManager @Inject constructor(@ApplicationContext context: Context) {

    companion object {
        private const val PREF_NAME = "fake_news_history"
        private const val KEY_HISTORY = "detections"
        private const val MAX_HISTORY = 50
    }

    private val preferences = context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)

    fun saveHistory(title: String, content: String, prediction: String, score: Double) {
        val oldHistory = getHistory()
        val now = System.currentTimeMillis()
        val newHistory = DetectionHistory(
            id = now,
            title = title,
            content = content,
            prediction = prediction,
            score = score,
            timestamp = now
        )
        val combined = mutableListOf(newHistory)
        combined.addAll(oldHistory)
        saveList(combined.take(MAX_HISTORY))
    }

    fun getHistory(): List<DetectionHistory> {
        val jsonString = preferences.getString(KEY_HISTORY, null) ?: return emptyList()
        return try {
            val jsonArray = JSONArray(jsonString)
            val historyList = mutableListOf<DetectionHistory>()
            for (index in 0 until jsonArray.length()) {
                val item = jsonArray.getJSONObject(index)
                historyList.add(
                    DetectionHistory(
                        id = item.optLong("id"),
                        title = item.optString("title"),
                        content = item.optString("content"),
                        prediction = item.optString("prediction"),
                        score = item.optDouble("score"),
                        timestamp = item.optLong("timestamp")
                    )
                )
            }
            historyList
        } catch (_: Exception) {
            emptyList()
        }
    }

    fun deleteHistory(id: Long) {
        saveList(getHistory().filter { it.id != id })
    }

    fun clearHistory() {
        preferences.edit().remove(KEY_HISTORY).apply()
    }

    private fun saveList(history: List<DetectionHistory>) {
        val jsonArray = JSONArray()
        history.forEach {
            val jsonObject = JSONObject()
                .put("id", it.id)
                .put("title", it.title)
                .put("content", it.content)
                .put("prediction", it.prediction)
                .put("score", it.score)
                .put("timestamp", it.timestamp)
            jsonArray.put(jsonObject)
        }
        preferences.edit().putString(KEY_HISTORY, jsonArray.toString()).apply()
    }
}
