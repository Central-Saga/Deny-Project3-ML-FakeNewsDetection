package com.example.fakenewsdetection.audit

import com.example.fakenewsdetection.core.DispatcherProvider
import com.example.fakenewsdetection.data.DefaultGuideRepository
import com.example.fakenewsdetection.data.DefaultNewsAnalysisRepository
import com.example.fakenewsdetection.domain.DetectedNewsLanguage
import com.example.fakenewsdetection.domain.NewsAnalyzerEngine
import com.example.fakenewsdetection.domain.NewsClassification
import com.example.fakenewsdetection.domain.NewsLabel
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RepositoryArchitectureAuditTest {

    private val appDir: File = File(".").canonicalFile
    private val pkgRoot: File = File(appDir, "src/main/java/com/example/fakenewsdetection")

    @Test
    fun test_all_data_repositories_exist_with_inject_constructor_and_hilt_bindings() {
        val dataDir = File(pkgRoot, "data")
        val expectedRepos = listOf(
            "DefaultHistoryRepository",
            "DefaultGuideRepository",
            "DefaultNewsAnalysisRepository"
        )
        for (repoName in expectedRepos) {
            val repoFile = File(dataDir, "$repoName.kt")
            assertTrue("Repository file $repoName.kt must exist in data/", repoFile.exists())
            val src = repoFile.readText()
            assertTrue("$repoName must use @Inject constructor", src.contains("class $repoName @Inject constructor"))
            assertFalse("$repoName must not use runBlocking", src.contains("runBlocking"))
        }

        val repoModule = File(pkgRoot, "di/RepositoryModule.kt")
        assertTrue("di/RepositoryModule.kt must exist", repoModule.exists())
        val moduleSrc = repoModule.readText()
        assertTrue(moduleSrc.contains("@Binds"))
        for (repoName in expectedRepos) {
            assertTrue("RepositoryModule must bind $repoName", moduleSrc.contains(repoName))
        }

        // Ensure 0 direct repository/storage instantiation in ui/ or Activities
        val uiFiles = File(pkgRoot, "ui").walkTopDown().filter { it.isFile && it.extension == "kt" }.toList() +
            listOf("HomeActivity.kt", "MainActivity.kt", "HistoryActivity.kt", "GuideActivity.kt").map { File(pkgRoot, it) }
        val forbiddenInstantiations = listOf(
            "DefaultHistoryRepository(",
            "DefaultGuideRepository(",
            "DefaultNewsAnalysisRepository(",
            "AtomicHistoryStore(",
            "FakeNewsClassifier("
        )
        for (file in uiFiles) {
            val txt = file.readText()
            for (forbidden in forbiddenInstantiations) {
                assertFalse("${file.name} must not directly instantiate $forbidden", txt.contains(forbidden))
            }
        }
    }

    @Test
    fun test_zero_storage_type_imports_in_ui_and_activities() {
        val uiFiles = File(pkgRoot, "ui").walkTopDown().filter { it.isFile && it.extension == "kt" }.toList() +
            listOf("HomeActivity.kt", "MainActivity.kt", "HistoryActivity.kt", "GuideActivity.kt").map { File(pkgRoot, it) }
        val forbiddenImportTokens = listOf(
            "com.example.fakenewsdetection.data.",
            "com.example.fakenewsdetection.ml.",
            "SharedPreferences",
            "DataStore",
            "androidx.room",
            "SQLite",
            "java.io.File",
            "FileInputStream",
            "FileOutputStream",
            "BufferedReader",
            "ContentResolver",
            "AtomicHistoryStore",
            "BoundedInputReader"
        )
        val violations = mutableListOf<String>()
        for (file in uiFiles) {
            file.readLines().forEachIndexed { idx, line ->
                if (line.trimStart().startsWith("import ")) {
                    for (token in forbiddenImportTokens) {
                        if (line.contains(token)) {
                            violations.add("${file.name}:${idx + 1} -> ${line.trim()}")
                        }
                    }
                }
            }
        }
        assertEquals("Forbidden storage/data/ml imports in UI: $violations", emptyList<String>(), violations)
    }

    @Test
    fun test_all_public_repository_methods_are_suspend_or_flow_and_main_safe() {
        // 1. Static check: every public fun in data/*Repository.kt must be suspend or return Flow<...>
        val repoFiles = File(pkgRoot, "data").listFiles()?.filter { it.name.endsWith("Repository.kt") }.orEmpty()
        assertEquals(3, repoFiles.size)

        val funDeclRe = Regex("""^\s*(?:override\s+)?(suspend\s+)?fun\s+(\w+)\s*\(""")
        val nonMainSafe = mutableListOf<String>()
        for (file in repoFiles) {
            val lines = file.readLines()
            lines.forEachIndexed { idx, line ->
                val trimmed = line.trim()
                if (trimmed.startsWith("private ") || trimmed.startsWith("internal ")) return@forEachIndexed
                val m = funDeclRe.find(line) ?: return@forEachIndexed
                val isSuspend = m.groupValues[1].isNotBlank()
                val fnName = m.groupValues[2]
                val signatureWindow = lines.subList(idx, minOf(idx + 5, lines.size)).joinToString(" ")
                val returnsFlow = signatureWindow.contains(": Flow<")
                if (!isSuspend && !returnsFlow) {
                    nonMainSafe.add("${file.name}:$fnName")
                }
            }
        }
        assertEquals("Public repository functions must be suspend or return Flow: $nonMainSafe", emptyList<String>(), nonMainSafe)

        // Ensure 0 runBlocking across entire app/src/main
        val runBlockingHits = pkgRoot.walkTopDown()
            .filter { it.isFile && it.extension == "kt" && it.readText().contains("runBlocking") }
            .map { it.name }
            .toList()
        assertEquals("0 runBlocking allowed in app/src/main", emptyList<String>(), runBlockingHits)

        // 2. Runtime behavioral verification: repositories switch to io/default non-main dispatchers
        val ioExec = Executors.newSingleThreadExecutor { r -> Thread(r, "Repo-IO-Thread") }
        val defExec = Executors.newSingleThreadExecutor { r -> Thread(r, "Repo-Default-Thread") }
        try {
            val trackingDispatchers = object : DispatcherProvider {
                override val main: CoroutineDispatcher = defExec.asCoroutineDispatcher()
                override val default: CoroutineDispatcher = defExec.asCoroutineDispatcher()
                override val io: CoroutineDispatcher = ioExec.asCoroutineDispatcher()
            }

            val guideRepo = DefaultGuideRepository(trackingDispatchers)
            val observedSections = runBlocking { guideRepo.observeGuideSections().first() }
            val fetchedSections = runBlocking { guideRepo.getGuideSections() }
            assertEquals(3, observedSections.size)
            assertEquals(observedSections, fetchedSections)

            val analysisThread = AtomicReference<String>("")
            val fakeEngine = object : NewsAnalyzerEngine {
                override fun analyze(title: String, content: String): NewsClassification {
                    analysisThread.set(Thread.currentThread().name)
                    return NewsClassification(NewsLabel.FAKE, -2.1, DetectedNewsLanguage.ENGLISH)
                }
            }
            val analysisRepo = DefaultNewsAnalysisRepository(fakeEngine, trackingDispatchers)
            val classification = runBlocking { analysisRepo.analyzeNews("Title", "Body") }
            assertTrue(
                "Expected Repo-Default-Thread, got ${analysisThread.get()}",
                analysisThread.get().startsWith("Repo-Default-Thread")
            )
            assertEquals(NewsLabel.FAKE, classification.label)
        } finally {
            ioExec.shutdownNow()
            defExec.shutdownNow()
        }
    }

    @Test
    fun test_storage_and_file_io_imports_are_confined_to_data_package() {
        val dataAtomicStore = File(pkgRoot, "data/AtomicHistoryStore.kt")
        val legacyAtomicStore = File(pkgRoot, "robustness/AtomicHistoryStore.kt")
        assertTrue("AtomicHistoryStore.kt must live in data/", dataAtomicStore.isFile)
        assertFalse("AtomicHistoryStore.kt must no longer exist in robustness/", legacyAtomicStore.exists())

        val forbiddenStorageTokens = listOf(
            "import java.io.File",
            "FileInputStream",
            "FileOutputStream",
            "SharedPreferences",
            "getSharedPreferences",
            "DataStore",
            "androidx.room",
            "SQLite"
        )
        val nonDataFiles = pkgRoot.walkTopDown()
            .filter { file ->
                file.isFile &&
                    file.extension == "kt" &&
                    !file.path.contains("${File.separator}data${File.separator}")
            }
            .toList()

        val violations = mutableListOf<String>()
        for (file in nonDataFiles) {
            file.readLines().forEachIndexed { idx, line ->
                val trimmed = line.trim()
                if (trimmed.startsWith("//") || trimmed.startsWith("*")) return@forEachIndexed
                for (token in forbiddenStorageTokens) {
                    if (token == "import java.io.File") {
                        if (trimmed == "import java.io.File") {
                            violations.add("${file.name}:${idx + 1}: $trimmed")
                        }
                    } else if (trimmed.contains(token)) {
                        violations.add("${file.name}:${idx + 1}: $trimmed")
                    }
                }
            }
        }
        assertEquals(
            "Storage/file I/O imports must be confined to data/ package: $violations",
            emptyList<String>(),
            violations
        )
    }
}
