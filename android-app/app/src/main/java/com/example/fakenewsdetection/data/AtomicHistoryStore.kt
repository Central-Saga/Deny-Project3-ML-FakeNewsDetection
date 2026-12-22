package com.example.fakenewsdetection.data

import android.content.Context
import com.example.fakenewsdetection.robustness.UserErrorMapper
import dagger.hilt.android.qualifiers.ApplicationContext
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.nio.charset.StandardCharsets
import javax.inject.Inject
import javax.inject.Singleton
import org.json.JSONArray
import org.json.JSONObject

data class PersistedHistoryRecord(
    val id: Long,
    val title: String,
    val content: String,
    val prediction: String,
    val score: Double,
    val timestamp: Long,
    val language: String = "en",
    val derivedFileName: String? = null
)

sealed interface StorageResult<out T> {
    data class Success<T>(val value: T) : StorageResult<T>
    data class Failure(val userMessage: String, val nextAction: String) : StorageResult<Nothing>
}

/**
 * Penyimpanan riwayat lokal berbasis file atomik di paket data/ dengan:
 *  - penanganan kegagalan izin/akses secara aman (AND-10.06, AND-10.07)
 *  - penghapusan record beserta file turunannya (AND-10.09)
 *  - persistensi konsisten lintas re-open (AND-11.04)
 *  - migrasi skema otomatis v1 -> v2 (AND-11.05)
 *  - penulisan atomik temp-file + move tanpa data setengah jadi (AND-11.06)
 */
@Singleton
class AtomicHistoryStore(
    private val storageDir: File,
    private val permissionChecker: () -> Boolean = { true },
    private val atomicWriter: (File, ByteArray) -> Unit = ::defaultAtomicWrite
) {
    @Inject
    constructor(@ApplicationContext context: Context) : this(
        storageDir = File(context.filesDir, "history_store")
    )

    companion object {
        const val CURRENT_SCHEMA_VERSION: Int = 2
        const val STORE_FILE_NAME: String = "history_store.json"

        private fun defaultAtomicWrite(target: File, bytes: ByteArray) {
            val parent = target.parentFile ?: throw IOException("Direktori penyimpanan tidak valid")
            if (!parent.exists() && !parent.mkdirs()) {
                throw IOException("Gagal membuat direktori penyimpanan")
            }
            val tmp = File(parent, "${target.name}.tmp")
            FileOutputStream(tmp).use { fos ->
                fos.write(bytes)
                fos.fd.sync()
            }
            // API 24-compatible atomic replace (tanpa java.nio.file.Files yang butuh API 26)
            if (tmp.renameTo(target)) return
            val backup = File(parent, "${target.name}.bak")
            if (backup.exists()) backup.delete()
            if (target.exists() && !target.renameTo(backup)) {
                tmp.delete()
                throw IOException("Gagal mengganti berkas penyimpanan secara atomik")
            }
            if (!tmp.renameTo(target)) {
                if (backup.exists()) backup.renameTo(target)
                tmp.delete()
                throw IOException("Gagal memindahkan berkas sementara ke target")
            }
            if (backup.exists()) backup.delete()
        }
    }

    private val storeFile: File = File(storageDir, STORE_FILE_NAME)

    fun loadAll(): StorageResult<List<PersistedHistoryRecord>> {
        if (!permissionChecker()) {
            return StorageResult.Failure(
                userMessage = "Izin penyimpanan lokal tidak tersedia.",
                nextAction = "Aktifkan izin penyimpanan di Pengaturan Aplikasi lalu muat ulang riwayat."
            )
        }
        if (!storeFile.exists()) {
            return StorageResult.Success(emptyList())
        }
        return try {
            val raw = storeFile.readText(StandardCharsets.UTF_8).trim()
            if (raw.isEmpty()) {
                return StorageResult.Success(emptyList())
            }
            if (raw.startsWith("[")) {
                // Skema v1 legacy (JSONArray polos) -> migrasi otomatis ke v2
                val migrated = parseRecordsArray(JSONArray(raw))
                val writeRes = persistAll(migrated)
                if (writeRes is StorageResult.Failure) return writeRes
                StorageResult.Success(migrated)
            } else {
                val root = JSONObject(raw)
                val version = root.optInt("schemaVersion", 1)
                val records = parseRecordsArray(root.getJSONArray("records"))
                if (version < CURRENT_SCHEMA_VERSION) {
                    val writeRes = persistAll(records)
                    if (writeRes is StorageResult.Failure) return writeRes
                }
                StorageResult.Success(records)
            }
        } catch (e: Exception) {
            StorageResult.Failure(
                userMessage = UserErrorMapper.toSafeMessage(e),
                nextAction = "Coba muat ulang atau bersihkan riwayat yang rusak."
            )
        }
    }

    fun save(record: PersistedHistoryRecord, derivedContent: ByteArray? = null): StorageResult<PersistedHistoryRecord> {
        if (!permissionChecker()) {
            return StorageResult.Failure(
                userMessage = "Izin penyimpanan lokal ditolak.",
                nextAction = "Berikan izin penyimpanan lalu simpan ulang riwayat."
            )
        }
        val existing = when (val loaded = loadAll()) {
            is StorageResult.Success -> loaded.value
            is StorageResult.Failure -> return loaded
        }

        val derivedName = if (derivedContent != null) {
            record.derivedFileName ?: "derived_${record.id}.txt"
        } else {
            record.derivedFileName
        }

        val enriched = record.copy(derivedFileName = derivedName)
        if (derivedContent != null && derivedName != null) {
            try {
                atomicWriter(File(storageDir, derivedName), derivedContent)
            } catch (e: Exception) {
                return StorageResult.Failure(
                    userMessage = UserErrorMapper.toSafeMessage(e),
                    nextAction = "Periksa ruang penyimpanan lalu coba simpan lagi."
                )
            }
        }

        val updated = listOf(enriched) + existing.filterNot { it.id == enriched.id }
        return when (val persisted = persistAll(updated)) {
            is StorageResult.Success -> StorageResult.Success(enriched)
            is StorageResult.Failure -> persisted
        }
    }

    fun delete(id: Long): StorageResult<Boolean> {
        if (!permissionChecker()) {
            return StorageResult.Failure(
                userMessage = "Izin penyimpanan lokal ditolak.",
                nextAction = "Berikan izin penyimpanan untuk menghapus riwayat."
            )
        }
        val existing = when (val loaded = loadAll()) {
            is StorageResult.Success -> loaded.value
            is StorageResult.Failure -> return loaded
        }
        val target = existing.firstOrNull { it.id == id } ?: return StorageResult.Success(false)
        val remaining = existing.filterNot { it.id == id }

        val persistRes = persistAll(remaining)
        if (persistRes is StorageResult.Failure) return persistRes

        // Hapus file turunan terkait record tersebut
        target.derivedFileName?.let { fileName ->
            val derived = File(storageDir, fileName)
            if (derived.exists()) {
                derived.delete()
            }
        }
        return StorageResult.Success(true)
    }

    fun readSchemaVersion(): Int {
        if (!storeFile.exists()) return CURRENT_SCHEMA_VERSION
        val raw = storeFile.readText(StandardCharsets.UTF_8).trim()
        if (raw.startsWith("[")) return 1
        return JSONObject(raw).optInt("schemaVersion", 1)
    }

    private fun persistAll(records: List<PersistedHistoryRecord>): StorageResult<Unit> = try {
        val arr = JSONArray()
        for (r in records) {
            val obj = JSONObject()
                .put("id", r.id)
                .put("title", r.title)
                .put("content", r.content)
                .put("prediction", r.prediction)
                .put("score", r.score)
                .put("timestamp", r.timestamp)
                .put("language", r.language)
            if (r.derivedFileName != null) {
                obj.put("derivedFileName", r.derivedFileName)
            }
            arr.put(obj)
        }
        val envelope = JSONObject()
            .put("schemaVersion", CURRENT_SCHEMA_VERSION)
            .put("records", arr)
        atomicWriter(storeFile, envelope.toString(2).toByteArray(StandardCharsets.UTF_8))
        StorageResult.Success(Unit)
    } catch (e: Exception) {
        StorageResult.Failure(
            userMessage = UserErrorMapper.toSafeMessage(e),
            nextAction = "Data lama tetap aman; coba simpan ulang setelah ruang penyimpanan tersedia."
        )
    }

    private fun parseRecordsArray(array: JSONArray): List<PersistedHistoryRecord> {
        val result = mutableListOf<PersistedHistoryRecord>()
        for (i in 0 until array.length()) {
            val obj = array.getJSONObject(i)
            result.add(
                PersistedHistoryRecord(
                    id = obj.getLong("id"),
                    title = obj.optString("title", ""),
                    content = obj.optString("content", ""),
                    prediction = obj.optString("prediction", "UNCERTAIN"),
                    score = obj.optDouble("score", 0.0),
                    timestamp = obj.optLong("timestamp", 0L),
                    language = obj.optString("language", "en"),
                    derivedFileName = if (obj.has("derivedFileName") && !obj.isNull("derivedFileName")) {
                        obj.getString("derivedFileName")
                    } else {
                        null
                    }
                )
            )
        }
        return result
    }
}
