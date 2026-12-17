package com.example.fakenewsdetection.robustness

/**
 * Pemetaan pesan error aman (AND-12.08) dan logger diagnostik dengan redaksi
 * otomatis penanda sensitif / PII (AND-13.08).
 */
object UserErrorMapper {
    fun toSafeMessage(error: Throwable): String {
        return when (error) {
            is IllegalArgumentException -> "Input tidak valid. Periksa kembali judul dan isi berita."
            is SecurityException -> "Akses penyimpanan ditolak. Periksa izin aplikasi lalu coba lagi."
            is java.io.IOException -> "Gagal mengakses data lokal. Pastikan ruang penyimpanan tersedia lalu coba lagi."
            is IllegalStateException -> "Model belum siap digunakan. Silakan coba beberapa saat lagi."
            else -> "Terjadi kesalahan saat memproses berita. Silakan coba lagi."
        }
    }
}

class RedactingDiagnosticLogger(
    private val sink: (String) -> Unit,
    private val extraSensitiveMarkers: Set<String> = emptySet()
) {
    private val emailRegex = Regex("""\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b""")
    private val phoneRegex = Regex("""(?<!\d)(?:\+\d{1,3}[\s-]?\d{2,4}[\s-]?\d{3,4}[\s-]?\d{3,4}|08\d{8,11})(?!\d)""")
    private val bearerRegex = Regex("""(?i)Bearer\s+[A-Za-z0-9._\-]+""")
    private val unixPathRegex = Regex("""/(?:data|storage|sdcard|Users)/[^\s,;]+""")
    private val winPathRegex = Regex("""[A-Za-z]:\\[^\s,;]+""")

    fun log(tag: String, message: String) {
        sink("[$tag] ${redact(message)}")
    }

    fun redact(raw: String): String {
        var sanitized = raw
        sanitized = emailRegex.replace(sanitized, "[REDACTED_EMAIL]")
        sanitized = phoneRegex.replace(sanitized, "[REDACTED_PHONE]")
        sanitized = bearerRegex.replace(sanitized, "Bearer [REDACTED_TOKEN]")
        sanitized = unixPathRegex.replace(sanitized, "[REDACTED_PATH]")
        sanitized = winPathRegex.replace(sanitized, "[REDACTED_PATH]")
        for (marker in extraSensitiveMarkers) {
            if (marker.isNotBlank()) {
                sanitized = sanitized.replace(marker, "[REDACTED]")
            }
        }
        return sanitized
    }
}
