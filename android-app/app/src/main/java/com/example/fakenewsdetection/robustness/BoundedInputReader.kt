package com.example.fakenewsdetection.robustness

import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import java.nio.charset.StandardCharsets

enum class FailureReason {
    IO_ERROR,
    DECODE_ERROR,
    SIZE_LIMIT_EXCEEDED,
    INVALID_INPUT
}

sealed interface ReadResult {
    data class Success(val text: String, val bytesRead: Int) : ReadResult
    data object Empty : ReadResult
    data class Failure(val reason: FailureReason, val message: String) : ReadResult
}

sealed interface InputValidationResult {
    data class Valid(val title: String, val content: String) : InputValidationResult
    data class Rejected(val reason: FailureReason, val userMessage: String) : InputValidationResult
}

/**
 * Pembaca stream terbatas & validator input berita (AND-03.08, AND-03.09, AND-03.10,
 * AND-07.03, AND-07.04, AND-07.05, AND-07.10).
 *
 * Menolak input tidak valid atau melebihi batas SEBELUM terjadi decode/alokasi tensor penuh.
 */
object BoundedInputReader {
    const val MAX_INPUT_BYTES: Int = 32 * 1024 // 32 KB
    const val MAX_INPUT_CHARS: Int = 10_000

    fun readStream(
        input: InputStream,
        maxBytes: Int = MAX_INPUT_BYTES
    ): ReadResult {
        require(maxBytes > 0) { "maxBytes must be positive" }
        return try {
            val out = ByteArrayOutputStream()
            val buffer = ByteArray(minOf(4096, maxBytes + 1))
            var total = 0
            while (true) {
                val remaining = (maxBytes + 1) - total
                val toRead = minOf(buffer.size, remaining)
                val read = input.read(buffer, 0, toRead)
                if (read == -1) break
                total += read
                if (total > maxBytes) {
                    return ReadResult.Failure(
                        reason = FailureReason.SIZE_LIMIT_EXCEEDED,
                        message = "Ukuran input melebihi batas maksimum $maxBytes byte."
                    )
                }
                out.write(buffer, 0, read)
            }

            val bytes = out.toByteArray()
            if (bytes.isEmpty()) {
                return ReadResult.Empty
            }

            val decoder = StandardCharsets.UTF_8.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT)
            val decoded = decoder.decode(ByteBuffer.wrap(bytes)).toString()

            if (decoded.isBlank()) {
                ReadResult.Empty
            } else {
                ReadResult.Success(text = decoded, bytesRead = bytes.size)
            }
        } catch (_: CharacterCodingException) {
            ReadResult.Failure(
                reason = FailureReason.DECODE_ERROR,
                message = "Format teks tidak valid (gagal decode UTF-8)."
            )
        } catch (_: IOException) {
            ReadResult.Failure(
                reason = FailureReason.IO_ERROR,
                message = "Gagal membaca sumber input."
            )
        }
    }
}

object NewsInputValidator {
    fun validate(
        title: String,
        content: String,
        maxChars: Int = BoundedInputReader.MAX_INPUT_CHARS
    ): InputValidationResult {
        val trimmedTitle = title.trim()
        val trimmedContent = content.trim()

        if (trimmedTitle.isBlank()) {
            return InputValidationResult.Rejected(
                reason = FailureReason.INVALID_INPUT,
                userMessage = "Judul berita harus diisi."
            )
        }
        if (trimmedContent.isBlank()) {
            return InputValidationResult.Rejected(
                reason = FailureReason.INVALID_INPUT,
                userMessage = "Isi berita harus diisi."
            )
        }
        val combinedLength = trimmedTitle.length + trimmedContent.length
        if (combinedLength > maxChars) {
            return InputValidationResult.Rejected(
                reason = FailureReason.SIZE_LIMIT_EXCEEDED,
                userMessage = "Teks terlalu panjang (maksimum $maxChars karakter)."
            )
        }
        return InputValidationResult.Valid(title = trimmedTitle, content = trimmedContent)
    }
}
