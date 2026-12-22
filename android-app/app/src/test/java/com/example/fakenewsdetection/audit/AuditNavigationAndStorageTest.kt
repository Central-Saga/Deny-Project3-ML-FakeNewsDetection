package com.example.fakenewsdetection.audit

import com.example.fakenewsdetection.FakeNewsClassifier
import com.example.fakenewsdetection.data.AtomicHistoryStore
import com.example.fakenewsdetection.data.DetectionHistory
import com.example.fakenewsdetection.data.PersistedHistoryRecord
import com.example.fakenewsdetection.data.StorageResult
import com.example.fakenewsdetection.robustness.AppRoute
import com.example.fakenewsdetection.robustness.DetectionController
import com.example.fakenewsdetection.robustness.NavigationResult
import com.example.fakenewsdetection.robustness.NewsClassifierEngine
import com.example.fakenewsdetection.robustness.PublicDetectionSummary
import com.example.fakenewsdetection.robustness.SafeNavigationRouter
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AuditNavigationAndStorageTest {

    @Test
    fun audit_AND_09_03() {
        val router = SafeNavigationRouter(AppRoute.HOME)
        val calls = AtomicInteger(0)
        val engine = object : NewsClassifierEngine {
            override fun predict(title: String, content: String): FakeNewsClassifier.PredictionResult {
                calls.incrementAndGet()
                return FakeNewsClassifier.PredictionResult(FakeNewsClassifier.LABEL_REAL, 1.5, FakeNewsClassifier.ModelLanguage.ENGLISH)
            }
        }
        DetectionController(engine).use { controller ->
            router.navigateTo(AppRoute.DETECT)
            requireNotNull(controller.submit("Nav Title", "Nav Content")).get(5, TimeUnit.SECONDS)
            assertEquals(1, calls.get())

            router.navigateTo(AppRoute.HISTORY)
            val back = router.navigateBack()
            assertEquals(AppRoute.DETECT, back.current)
            assertEquals("Returning to DETECT must not trigger duplicate prediction", 1, calls.get())
        }
    }

    @Test
    fun audit_AND_09_04() {
        val router = SafeNavigationRouter(AppRoute.HOME)
        router.navigateTo(AppRoute.DETECT)
        router.navigateTo(AppRoute.HISTORY)
        router.navigateTo(AppRoute.GUIDE)
        assertEquals(4, router.backStackDepth)

        assertEquals(AppRoute.HISTORY, router.navigateBack().current)
        assertEquals(AppRoute.DETECT, router.navigateBack().current)
        assertEquals(AppRoute.HOME, router.navigateBack().current)
        // Pressing back at root remains safely on HOME without crashing or getting stuck
        assertEquals(AppRoute.HOME, router.navigateBack().current)
        assertEquals(1, router.backStackDepth)
    }

    @Test
    fun audit_AND_09_07() {
        val router = SafeNavigationRouter(AppRoute.HOME)
        val badLinks = listOf(
            "",
            "http://evil.example/detect",
            "fakenews://../../etc/passwd",
            "fakenews://unknown_screen"
        )
        for (link in badLinks) {
            val res = router.resolveDeepLink(link)
            assertTrue("Invalid link '$link' must be rejected", res is NavigationResult.Rejected)
        }
        assertEquals(AppRoute.HOME, router.currentRoute)

        val good = router.resolveDeepLink("fakenews://history")
        assertTrue(good is NavigationResult.Navigated)
        assertEquals(AppRoute.HISTORY, router.currentRoute)
    }

    @Test
    fun audit_AND_09_08() {
        val sampleEmail = listOf("private.person", "example.invalid").joinToString("@")
        val privateRecord = DetectionHistory(
            id = 42L,
            title = "Private Draft Title",
            content = "Confidential note with personal info $sampleEmail",
            prediction = "REAL NEWS",
            score = 1.25,
            timestamp = 1700000000L
        )
        val summary = PublicDetectionSummary.from(privateRecord)
        val serialized = summary.toString()

        assertEquals(42L, summary.id)
        assertEquals("REAL NEWS", summary.prediction)
        assertFalse("Public summary must not expose private content", serialized.contains("Confidential note"))
        assertFalse("Public summary must not expose private email", serialized.contains(sampleEmail))
    }

    @Test
    fun audit_AND_10_06() {
        val dir = Files.createTempDirectory("audit_and_10_06").toFile()
        try {
            val store = AtomicHistoryStore(dir, permissionChecker = { false })
            val res = store.loadAll()
            assertTrue(res is StorageResult.Failure)
            val failure = res as StorageResult.Failure
            assertTrue(failure.userMessage.isNotBlank())
            assertTrue(failure.nextAction.contains("izin", ignoreCase = true))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun audit_AND_10_07() {
        val dir = Files.createTempDirectory("audit_and_10_07").toFile()
        try {
            val granted = AtomicBoolean(false)
            val store = AtomicHistoryStore(dir, permissionChecker = { granted.get() })
            val rec = PersistedHistoryRecord(1L, "T", "C", "FAKE NEWS", -1.2, 100L)

            val firstAttempt = store.save(rec)
            assertTrue(firstAttempt is StorageResult.Failure)

            // Recover after permission granted
            granted.set(true)
            val secondAttempt = store.save(rec)
            assertTrue(secondAttempt is StorageResult.Success)
            val loaded = store.loadAll() as StorageResult.Success
            assertEquals(1, loaded.value.size)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun audit_AND_10_09() {
        val dir = Files.createTempDirectory("audit_and_10_09").toFile()
        try {
            val store = AtomicHistoryStore(dir)
            val rec = PersistedHistoryRecord(77L, "Delete Me", "Body", "FAKE NEWS", -1.4, 200L)
            val saved = store.save(rec, derivedContent = "derived artifact".toByteArray()) as StorageResult.Success
            val derivedFile = File(dir, requireNotNull(saved.value.derivedFileName))
            assertTrue("Derived file must exist before delete", derivedFile.exists())

            val deleted = store.delete(77L) as StorageResult.Success
            assertTrue(deleted.value)
            assertFalse("Derived file must be deleted alongside record", derivedFile.exists())
            assertTrue((store.loadAll() as StorageResult.Success).value.isEmpty())
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun audit_AND_11_04() {
        val dir = Files.createTempDirectory("audit_and_11_04").toFile()
        try {
            val firstStore = AtomicHistoryStore(dir)
            val rec = PersistedHistoryRecord(101L, "Persist Title", "Persist Body", "REAL NEWS", 2.1, 300L, "en")
            assertTrue(firstStore.save(rec) is StorageResult.Success)

            // Re-open fresh instance pointing at same storage directory
            val reopenedStore = AtomicHistoryStore(dir)
            val loaded = reopenedStore.loadAll() as StorageResult.Success
            assertEquals(1, loaded.value.size)
            assertEquals(rec.id, loaded.value.single().id)
            assertEquals(rec.prediction, loaded.value.single().prediction)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun audit_AND_11_05() {
        val dir = Files.createTempDirectory("audit_and_11_05").toFile()
        try {
            // Write legacy v1 JSONArray without schemaVersion or language field
            val legacyV1 = """
                [
                  {"id": 5, "title": "Legacy", "content": "Old body", "prediction": "REAL NEWS", "score": 0.9, "timestamp": 500}
                ]
            """.trimIndent()
            File(dir, AtomicHistoryStore.STORE_FILE_NAME).writeText(legacyV1)

            val store = AtomicHistoryStore(dir)
            assertEquals(1, store.readSchemaVersion())

            val loaded = store.loadAll() as StorageResult.Success
            assertEquals(1, loaded.value.size)
            assertEquals("Legacy", loaded.value.single().title)
            assertEquals("en", loaded.value.single().language)
            assertEquals(AtomicHistoryStore.CURRENT_SCHEMA_VERSION, store.readSchemaVersion())
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun audit_AND_11_06() {
        val dir = Files.createTempDirectory("audit_and_11_06").toFile()
        try {
            val goodStore = AtomicHistoryStore(dir)
            val original = PersistedHistoryRecord(10L, "Committed", "Safe body", "REAL NEWS", 1.7, 1000L)
            assertTrue(goodStore.save(original) is StorageResult.Success)

            // Simulate mid-write failure on next save
            val failingStore = AtomicHistoryStore(dir, atomicWriter = { _, _ ->
                throw IOException("simulated disk full during atomic write")
            })
            val failedWrite = failingStore.save(
                PersistedHistoryRecord(11L, "Half Written", "Corrupt", "FAKE NEWS", -2.0, 2000L)
            )
            assertTrue("Write error must not return false success", failedWrite is StorageResult.Failure)

            // Original data must remain completely intact
            val reloaded = goodStore.loadAll() as StorageResult.Success
            assertEquals(1, reloaded.value.size)
            assertEquals(10L, reloaded.value.single().id)
            assertEquals("Committed", reloaded.value.single().title)
        } finally {
            dir.deleteRecursively()
        }
    }
}
