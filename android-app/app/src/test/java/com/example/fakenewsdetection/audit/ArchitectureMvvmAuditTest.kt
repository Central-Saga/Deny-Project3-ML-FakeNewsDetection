package com.example.fakenewsdetection.audit

import com.example.fakenewsdetection.core.DispatcherProvider
import com.example.fakenewsdetection.domain.ClassifyNewsUseCase
import com.example.fakenewsdetection.domain.DetectedNewsLanguage
import com.example.fakenewsdetection.domain.GetGuideSectionsUseCase
import com.example.fakenewsdetection.domain.GuideRepository
import com.example.fakenewsdetection.domain.GuideSection
import com.example.fakenewsdetection.domain.HistoryEntry
import com.example.fakenewsdetection.domain.HistoryRepository
import com.example.fakenewsdetection.domain.ManageHistoryUseCase
import com.example.fakenewsdetection.domain.NewsAnalysisRepository
import com.example.fakenewsdetection.domain.NewsClassification
import com.example.fakenewsdetection.domain.NewsLabel
import com.example.fakenewsdetection.ui.detect.DetectUiState
import com.example.fakenewsdetection.ui.detect.DetectViewModel
import com.example.fakenewsdetection.ui.guide.GuideUiState
import com.example.fakenewsdetection.ui.guide.GuideViewModel
import com.example.fakenewsdetection.ui.history.HistoryUiState
import com.example.fakenewsdetection.ui.history.HistoryViewModel
import com.example.fakenewsdetection.ui.home.HomeUiState
import com.example.fakenewsdetection.ui.home.HomeViewModel
import java.io.File
import java.io.IOException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flowOf
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ArchitectureMvvmAuditTest {

    private val appDir: File = File(".").canonicalFile
    private val pkgRoot: File = File(appDir, "src/main/java/com/example/fakenewsdetection")

    private val immediateDispatchers = object : DispatcherProvider {
        override val main: CoroutineDispatcher = Dispatchers.Unconfined
        override val default: CoroutineDispatcher = Dispatchers.Unconfined
        override val io: CoroutineDispatcher = Dispatchers.Unconfined
    }

    @Test
    fun test_six_architecture_packages_exist_and_are_non_empty() {
        val requiredPackages = listOf("ui", "domain", "data", "ml", "di", "core")
        for (pkg in requiredPackages) {
            val dir = File(pkgRoot, pkg)
            assertTrue("Required package '$pkg' directory must exist", dir.exists() && dir.isDirectory)
            val ktFiles = dir.walkTopDown().filter { it.isFile && it.extension == "kt" }.toList()
            assertTrue("Required package '$pkg' must contain at least 1 Kotlin file", ktFiles.isNotEmpty())
        }
    }

    @Test
    fun test_package_import_boundaries_strictly_enforced() {
        val importRe = Regex("""^\s*import\s+([A-Za-z0-9_.]+)""")
        val violations = mutableListOf<String>()

        fun checkDir(dir: File, forbiddenSubstrings: List<String>, label: String) {
            dir.walkTopDown().filter { it.isFile && it.extension == "kt" }.forEach { file ->
                file.readLines().forEachIndexed { idx, line ->
                    val match = importRe.find(line) ?: return@forEachIndexed
                    val imp = match.groupValues[1]
                    for (forbidden in forbiddenSubstrings) {
                        if (imp.startsWith("com.example.fakenewsdetection.$forbidden")) {
                            violations.add("$label ${file.name}:${idx + 1} imports $imp")
                        }
                    }
                }
            }
        }

        // ui/ (and root Activity shells) must NEVER import data.* or ml.*
        checkDir(File(pkgRoot, "ui"), listOf("data.", "ml."), "ui")
        listOf("HomeActivity.kt", "MainActivity.kt", "HistoryActivity.kt", "GuideActivity.kt").forEach { name ->
            val file = File(pkgRoot, name)
            file.readLines().forEachIndexed { idx, line ->
                val match = importRe.find(line) ?: return@forEachIndexed
                val imp = match.groupValues[1]
                if (imp.startsWith("com.example.fakenewsdetection.data.") ||
                    imp.startsWith("com.example.fakenewsdetection.ml.")
                ) {
                    violations.add("Activity $name:${idx + 1} imports $imp")
                }
            }
        }

        // domain/ must NEVER import ui.*, data.*, ml.*, or di.*
        checkDir(File(pkgRoot, "domain"), listOf("ui.", "data.", "ml.", "di."), "domain")

        // data/ and ml/ must NEVER import ui.*
        checkDir(File(pkgRoot, "data"), listOf("ui."), "data")
        checkDir(File(pkgRoot, "ml"), listOf("ui."), "ml")

        // core/ must NEVER import ui.*, domain.*, data.*, ml.*, or di.*
        checkDir(File(pkgRoot, "core"), listOf("ui.", "domain.", "data.", "ml.", "di."), "core")

        assertEquals("Package boundary import violations found: $violations", emptyList<String>(), violations)
    }

    @Test
    fun test_all_screens_have_hilt_viewmodels_sealed_uistate_and_lifecycle_collection() {
        val features = listOf(
            Triple("home", "HomeScreen", "HomeViewModel"),
            Triple("detect", "DetectScreen", "DetectViewModel"),
            Triple("history", "HistoryScreen", "HistoryViewModel"),
            Triple("guide", "GuideScreen", "GuideViewModel")
        )
        val forbiddenVmImports = listOf(
            "android.app.Activity",
            "android.view.View",
            "android.content.Context",
            "androidx.camera"
        )

        for ((folder, screenName, vmName) in features) {
            val featureDir = File(pkgRoot, "ui/$folder")
            val screenText = File(featureDir, "$screenName.kt").readText()
            val vmText = File(featureDir, "$vmName.kt").readText()
            val stateName = screenName.replace("Screen", "UiState")
            val stateText = File(featureDir, "$stateName.kt").readText()

            assertTrue("$screenName must declare @Composable fun $screenName", screenText.contains("@Composable\nfun $screenName("))
            assertTrue("$screenName must collect via collectAsStateWithLifecycle()", screenText.contains("collectAsStateWithLifecycle()"))

            assertTrue("$vmName must be annotated @HiltViewModel", vmText.contains("@HiltViewModel"))
            assertTrue("$vmName must extend ViewModel", vmText.contains(": ViewModel()"))
            assertTrue(
                "$vmName must expose StateFlow via asStateFlow()",
                vmText.contains("StateFlow<") && vmText.contains(".asStateFlow()")
            )
            assertFalse(
                "$vmName must not expose public MutableStateFlow",
                Regex("""^\s*val\s+\w+\s*:\s*MutableStateFlow""").containsMatchIn(vmText)
            )
            for (forbidden in forbiddenVmImports) {
                assertFalse("$vmName must not reference $forbidden", vmText.contains(forbidden))
            }

            assertTrue("$stateName must be a sealed interface", stateText.contains("sealed interface $stateName"))
        }

        // Verify 0 mutableStateOf across entire app/src/main
        val mainKtFiles = pkgRoot.walkTopDown().filter { it.isFile && it.extension == "kt" }.toList()
        val mutableStateHits = mainKtFiles.filter { it.readText().contains("mutableStateOf") }.map { it.name }
        assertEquals("0 mutableStateOf allowed in app/src/main", emptyList<String>(), mutableStateHits)
    }

    @Test
    fun test_detect_viewmodel_transitions_idle_loading_success_and_error_with_fake_engine() {
        val savedRecords = mutableListOf<HistoryEntry>()
        val fakeHistory = object : HistoryRepository {
            override fun observeHistory(): Flow<List<HistoryEntry>> = flowOf(savedRecords.toList())
            override suspend fun getHistory(): List<HistoryEntry> = savedRecords.toList()
            override suspend fun saveRecord(title: String, content: String, prediction: String, score: Double) {
                savedRecords.add(HistoryEntry(savedRecords.size + 1L, title, content, prediction, score, 100L))
            }
            override suspend fun deleteRecord(id: Long) {
                savedRecords.removeAll { it.id == id }
            }
            override suspend fun clearHistory() {
                savedRecords.clear()
            }
        }
        var shouldFail = false
        val fakeAnalysisRepo = object : NewsAnalysisRepository {
            override suspend fun analyzeNews(title: String, content: String): NewsClassification {
                if (shouldFail) throw IOException("simulated local error")
                return NewsClassification(NewsLabel.REAL, 2.4, DetectedNewsLanguage.ENGLISH)
            }
        }
        val vm = DetectViewModel(ClassifyNewsUseCase(fakeAnalysisRepo, fakeHistory), immediateDispatchers)

        assertTrue(vm.uiState.value is DetectUiState.Idle)

        vm.onAnalyzeClicked()
        val validationErr = vm.uiState.value as DetectUiState.Error
        assertFalse(validationErr.canRetry)
        assertTrue(validationErr.message.contains("Judul"))

        vm.onTitleChanged("Senate passes bill")
        vm.onContentChanged("Lawmakers approved the bipartisan infrastructure bill on Tuesday.")
        vm.onAnalyzeClicked()
        val success = vm.uiState.value as DetectUiState.Success
        assertEquals("REAL NEWS", success.result.displayLabel)
        assertEquals(1, savedRecords.size)

        shouldFail = true
        vm.onAnalyzeClicked()
        val runtimeErr = vm.uiState.value as DetectUiState.Error
        assertTrue(runtimeErr.canRetry)
        assertTrue(runtimeErr.message.isNotBlank())

        vm.onResetClicked()
        assertTrue(vm.uiState.value is DetectUiState.Idle)
    }

    @Test
    fun test_history_and_home_and_guide_viewmodels_expose_sealed_stateflow() {
        val entries = mutableListOf(
            HistoryEntry(1L, "Title 1", "Body 1", "REAL NEWS", 1.8, 1000L),
            HistoryEntry(2L, "Title 2", "Body 2", "FAKE NEWS", -1.9, 2000L)
        )
        val fakeHistoryRepo = object : HistoryRepository {
            override fun observeHistory(): Flow<List<HistoryEntry>> = flowOf(entries.toList())
            override suspend fun getHistory(): List<HistoryEntry> = entries.toList()
            override suspend fun saveRecord(title: String, content: String, prediction: String, score: Double) {
                entries.add(HistoryEntry(entries.size + 1L, title, content, prediction, score, 3000L))
            }
            override suspend fun deleteRecord(id: Long) {
                entries.removeAll { it.id == id }
            }
            override suspend fun clearHistory() {
                entries.clear()
            }
        }
        val manageHistory = ManageHistoryUseCase(fakeHistoryRepo)

        val homeVm = HomeViewModel(manageHistory, immediateDispatchers)
        val homeState = homeVm.uiState.value as HomeUiState.Ready
        assertEquals(2, homeState.savedHistoryCount)

        val historyVm = HistoryViewModel(manageHistory, immediateDispatchers)
        val contentState = historyVm.uiState.value as HistoryUiState.Content
        assertEquals(2, contentState.items.size)
        historyVm.onDeleteItem(1L)
        assertEquals(1, (historyVm.uiState.value as HistoryUiState.Content).items.size)
        historyVm.onClearAll()
        assertTrue(historyVm.uiState.value is HistoryUiState.Empty)

        val fakeGuideRepo = object : GuideRepository {
            override fun observeGuideSections(): Flow<List<GuideSection>> = flowOf(
                listOf(
                    GuideSection("s1", "Section 1", "Body 1"),
                    GuideSection("s2", "Section 2", "Body 2")
                )
            )
            override suspend fun getGuideSections(): List<GuideSection> = listOf(
                GuideSection("s1", "Section 1", "Body 1"),
                GuideSection("s2", "Section 2", "Body 2")
            )
        }
        val guideVm = GuideViewModel(GetGuideSectionsUseCase(fakeGuideRepo), immediateDispatchers)
        assertEquals("s1", (guideVm.uiState.value as GuideUiState.Ready).selectedSectionId)
        guideVm.onSelectSection("s2")
        assertEquals("s2", (guideVm.uiState.value as GuideUiState.Ready).selectedSectionId)
    }
}
