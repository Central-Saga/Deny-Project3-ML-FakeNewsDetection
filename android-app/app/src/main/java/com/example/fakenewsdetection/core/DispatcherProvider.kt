package com.example.fakenewsdetection.core

import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers

interface DispatcherProvider {
    val main: CoroutineDispatcher
    val default: CoroutineDispatcher
    val io: CoroutineDispatcher
}

class DefaultDispatcherProvider : DispatcherProvider {
    override val main: CoroutineDispatcher = Dispatchers.Main
    override val default: CoroutineDispatcher = Dispatchers.Default
    override val io: CoroutineDispatcher = Dispatchers.IO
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
