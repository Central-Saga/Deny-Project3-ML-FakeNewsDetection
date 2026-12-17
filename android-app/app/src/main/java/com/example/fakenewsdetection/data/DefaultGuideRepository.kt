package com.example.fakenewsdetection.data

import com.example.fakenewsdetection.core.DispatcherProvider
import com.example.fakenewsdetection.domain.GuideRepository
import com.example.fakenewsdetection.domain.GuideSection
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext

@Singleton
class DefaultGuideRepository @Inject constructor(private val dispatchers: DispatcherProvider) : GuideRepository {

    private val defaultSections: List<GuideSection> = listOf(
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

    override fun observeGuideSections(): Flow<List<GuideSection>> = flow {
        emit(defaultSections)
    }.flowOn(dispatchers.io)

    override suspend fun getGuideSections(): List<GuideSection> = withContext(dispatchers.io) {
        defaultSections
    }
}
