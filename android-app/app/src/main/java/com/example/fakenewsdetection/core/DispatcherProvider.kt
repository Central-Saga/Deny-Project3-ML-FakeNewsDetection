package com.example.fakenewsdetection.core

import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.CoroutineDispatcher

interface DispatcherProvider {
    val main: CoroutineDispatcher
    val default: CoroutineDispatcher
    val io: CoroutineDispatcher
}

@Singleton
class DefaultDispatcherProvider @Inject constructor(
    @param:DefaultDispatcher override val default: CoroutineDispatcher,
    @param:IoDispatcher override val io: CoroutineDispatcher,
    @param:MainDispatcher override val main: CoroutineDispatcher
) : DispatcherProvider

object SafeErrorFormatter {
    fun format(error: Throwable): String = when (error) {
        is IllegalArgumentException -> "Input tidak valid. Periksa kembali judul dan isi berita."
        is SecurityException -> "Akses penyimpanan ditolak. Periksa izin aplikasi lalu coba lagi."
        is java.io.IOException -> "Gagal mengakses data lokal. Pastikan ruang penyimpanan tersedia."
        is IllegalStateException -> "Model belum siap digunakan. Silakan coba beberapa saat lagi."
        else -> "Terjadi kesalahan saat memproses berita. Silakan coba lagi."
    }
}
