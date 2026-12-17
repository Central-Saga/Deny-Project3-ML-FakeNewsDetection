package com.example.fakenewsdetection.data

import com.example.fakenewsdetection.LocalHistoryManager
import com.example.fakenewsdetection.domain.GuideRepository
import com.example.fakenewsdetection.domain.GuideSection
import com.example.fakenewsdetection.domain.HistoryEntry
import com.example.fakenewsdetection.domain.HistoryRepository
import javax.inject.Inject
import javax.inject.Singleton

@Singleton
class HistoryRepositoryImpl @Inject constructor(private val localHistoryManager: LocalHistoryManager) : HistoryRepository {

    override fun getAll(): List<HistoryEntry> = localHistoryManager.getHistory().map { item ->
        HistoryEntry(
            id = item.id,
            title = item.title,
            content = item.content,
            prediction = item.prediction,
            score = item.score,
            timestamp = item.timestamp
        )
    }

    override fun save(title: String, content: String, prediction: String, score: Double) {
        localHistoryManager.saveHistory(
            title = title,
            content = content,
            prediction = prediction,
            score = score
        )
    }

    override fun delete(id: Long) {
        localHistoryManager.deleteHistory(id)
    }

    override fun clearAll() {
        localHistoryManager.clearHistory()
    }
}

@Singleton
class GuideRepositoryImpl @Inject constructor() : GuideRepository {

    override fun getGuideSections(): List<GuideSection> = listOf(
        GuideSection(
            id = "how_to_analyze",
            title = "1. Cara Menganalisis Berita",
            body = "Masukkan judul lengkap dan minimal 2–3 paragraf isi berita pada menu Deteksi. " +
                "Aplikasi mendeteksi bahasa otomatis dan menjalankan model TF-IDF + Linear SVM " +
                "secara offline via ONNX Runtime."
        ),
        GuideSection(
            id = "understanding_labels",
            title = "2. Memahami Label Hasil",
            body = "FAKE NEWS menunjukkan pola leksikal mirip berita hoaks; REAL NEWS menunjukkan " +
                "pola jurnalistik faktual; UNCERTAIN menandakan skor keyakinan di bawah ambang " +
                "abstain sehingga perlu verifikasi manual."
        ),
        GuideSection(
            id = "limitations_disclaimer",
            title = "3. Batasan & Penafian",
            body = "Aplikasi ini bukan fact-checker real-time dan tidak terhubung ke internet. " +
                "Selalu lakukan verifikasi silang ke sumber berita resmi atau lembaga pemeriksa fakta " +
                "seperti CekFakta, MAFINDO, atau Reuters Fact Check."
        )
    )
}
