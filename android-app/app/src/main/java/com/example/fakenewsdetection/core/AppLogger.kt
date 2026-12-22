package com.example.fakenewsdetection.core

import android.util.Log
import com.example.fakenewsdetection.BuildConfig

/**
 * Wrapper logging tunggal di paket `core/` (AND-10.08, AND-13.04).
 *
 * - Hanya `core/AppLogger` yang boleh memanggil `android.util.Log`.
 * - Log debug/info mati otomatis pada build release (`BuildConfig.DEBUG == false`).
 * - Pesan selalu disanitasi dari karakter kontrol, PII umum, path internal,
 *   serta dibatasi panjangnya agar teks mentah pengguna tidak tercetak di logcat.
 */
object AppLogger {
    private const val MAX_MESSAGE_LENGTH = 240
    private val emailRegex = Regex("""\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b""")
    private val phoneRegex = Regex("""(?<!\d)(?:\+\d{1,3}[\s-]?\d{2,4}[\s-]?\d{3,4}[\s-]?\d{3,4}|08\d{8,11})(?!\d)""")
    private val bearerRegex = Regex("""(?i)Bearer\s+[A-Za-z0-9._\-]+""")
    private val unixPathRegex = Regex("""/(?:data|storage|sdcard|Users)/[^\s,;]+""")
    private val winPathRegex = Regex("""[A-Za-z]:\\[^\s,;]+""")
    private val controlCharsRegex = Regex("""[\r\n\t]+""")

    @Volatile
    internal var debugEnabledOverride: Boolean = true

    private fun isDebugLoggingEnabled(): Boolean = BuildConfig.DEBUG && debugEnabledOverride

    fun d(tag: String, message: String) {
        if (!isDebugLoggingEnabled()) return
        Log.d(tag, sanitize(message))
    }

    fun i(tag: String, message: String) {
        if (!isDebugLoggingEnabled()) return
        Log.i(tag, sanitize(message))
    }

    fun w(tag: String, message: String) {
        if (!isDebugLoggingEnabled()) return
        Log.w(tag, sanitize(message))
    }

    fun e(tag: String, message: String, throwable: Throwable? = null) {
        if (!isDebugLoggingEnabled()) return
        val safeMessage = sanitize(message)
        if (throwable != null) {
            Log.e(tag, "$safeMessage (${throwable::class.java.simpleName})")
        } else {
            Log.e(tag, safeMessage)
        }
    }

    internal fun sanitize(raw: String): String {
        var sanitized = controlCharsRegex.replace(raw, " ").trim()
        sanitized = emailRegex.replace(sanitized, "[REDACTED_EMAIL]")
        sanitized = phoneRegex.replace(sanitized, "[REDACTED_PHONE]")
        sanitized = bearerRegex.replace(sanitized, "Bearer [REDACTED_TOKEN]")
        sanitized = unixPathRegex.replace(sanitized, "[REDACTED_PATH]")
        sanitized = winPathRegex.replace(sanitized, "[REDACTED_PATH]")
        return if (sanitized.length > MAX_MESSAGE_LENGTH) {
            sanitized.take(MAX_MESSAGE_LENGTH)
        } else {
            sanitized
        }
    }
}
