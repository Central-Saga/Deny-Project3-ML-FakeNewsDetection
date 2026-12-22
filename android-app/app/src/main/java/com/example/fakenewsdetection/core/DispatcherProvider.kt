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
    @DefaultDispatcher default: CoroutineDispatcher,
    @IoDispatcher io: CoroutineDispatcher,
    @MainDispatcher main: CoroutineDispatcher
) : DispatcherProvider {
    override val default: CoroutineDispatcher = default
    override val io: CoroutineDispatcher = io
    override val main: CoroutineDispatcher = main
}

object SafeErrorFormatter {
    fun format(error: Throwable): String = when (error) {
        is IllegalArgumentException -> "Input tidak valid. Periksa kembali judul dan isi berita."
        is SecurityException -> "Akses penyimpanan ditolak. Periksa izin aplikasi lalu coba lagi."
        is java.io.IOException -> "Gagal mengakses data lokal. Pastikan ruang penyimpanan tersedia."
        is IllegalStateException -> "Model belum siap digunakan. Silakan coba beberapa saat lagi."
        else -> "Terjadi kesalahan saat memproses berita. Silakan coba lagi."
    }
}
