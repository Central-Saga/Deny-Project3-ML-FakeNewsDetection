package com.example.fakenewsdetection.audit

import com.example.fakenewsdetection.core.DefaultDispatcher
import com.example.fakenewsdetection.core.DefaultDispatcherProvider
import com.example.fakenewsdetection.core.IoDispatcher
import com.example.fakenewsdetection.core.MainDispatcher
import com.example.fakenewsdetection.di.DispatcherModule
import java.io.File
import kotlinx.coroutines.Dispatchers
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class HiltDependencyInjectionAuditTest {

    private val appDir: File = File(".").canonicalFile
    private val pkgRoot: File = File(appDir, "src/main/java/com/example/fakenewsdetection")

    @Test
    fun test_no_manual_dependency_instantiation_in_activities_and_ui() {
        val uiAndActivities = File(pkgRoot, "ui").walkTopDown().filter { it.isFile && it.extension == "kt" }.toList() +
            listOf("HomeActivity.kt", "MainActivity.kt", "HistoryActivity.kt", "GuideActivity.kt").map { File(pkgRoot, it) }

        val forbiddenCalls = listOf(
            "FakeNewsClassifier(",
            "OnnxNewsAnalyzerEngine(",
            "DefaultHistoryRepository(",
            "DefaultGuideRepository(",
            "DefaultNewsAnalysisRepository(",
            "AtomicHistoryStore(",
            "DefaultDispatcherProvider("
        )
        for (file in uiAndActivities) {
            val txt = file.readText()
            for (call in forbiddenCalls) {
                assertFalse("${file.name} must not manually instantiate $call", txt.contains(call))
            }
        }

        // 100% of production classes in data/ and ml/ must use @Inject constructor
        val dataAndMlFiles = (
            File(pkgRoot, "data").listFiles()?.toList().orEmpty() +
                File(pkgRoot, "ml").listFiles()?.toList().orEmpty()
            ).filter { it.isFile && it.extension == "kt" }
        assertTrue(dataAndMlFiles.isNotEmpty())
        val injectCtorRe = Regex("""@Inject\s+constructor""")
        for (file in dataAndMlFiles) {
            assertTrue("${file.name} must declare @Inject constructor", injectCtorRe.containsMatchIn(file.readText()))
        }
    }

    @Test
    fun test_hilt_application_entrypoints_and_di_modules_configured() {
        val appSrc = File(pkgRoot, "FakeNewsApplication.kt").readText()
        assertTrue("FakeNewsApplication must have @HiltAndroidApp", appSrc.contains("@HiltAndroidApp"))

        listOf("HomeActivity.kt", "MainActivity.kt", "HistoryActivity.kt", "GuideActivity.kt").forEach { name ->
            val src = File(pkgRoot, name).readText()
            assertTrue("$name must have @AndroidEntryPoint", src.contains("@AndroidEntryPoint"))
        }

        val diFiles = File(pkgRoot, "di").listFiles()?.filter { it.isFile && it.extension == "kt" }.orEmpty()
        assertTrue("di/ must contain Hilt @Module files", diFiles.size >= 3)
        for (file in diFiles) {
            val txt = file.readText()
            assertTrue("${file.name} must be annotated @Module", txt.contains("@Module"))
            assertTrue("${file.name} must install in SingletonComponent", txt.contains("@InstallIn(SingletonComponent::class)"))
        }
    }

    @Test
    fun test_all_domain_service_interfaces_are_implemented_and_bound_with_binds() {
        val domainFiles = File(pkgRoot, "domain").listFiles()?.filter { it.isFile && it.extension == "kt" }.orEmpty()
        val interfaceRe = Regex("""^\s*interface\s+(\w+)""")
        val domainInterfaces = mutableListOf<String>()
        for (file in domainFiles) {
            file.readLines().forEach { line ->
                if (!line.trimStart().startsWith("sealed ")) {
                    interfaceRe.find(line)?.let { domainInterfaces.add(it.groupValues[1]) }
                }
            }
        }
        assertTrue("Expected at least 4 domain interfaces", domainInterfaces.size >= 4)

        val diCombined = File(pkgRoot, "di").listFiles().orEmpty()
            .filter { it.isFile && it.extension == "kt" }
            .joinToString("\n") { it.readText() }
        val implCombined = (
            File(pkgRoot, "data").listFiles()?.toList().orEmpty() +
                File(pkgRoot, "ml").listFiles()?.toList().orEmpty()
            ).filter { it.isFile && it.extension == "kt" }
            .joinToString("\n") { it.readText() }

        for (iface in domainInterfaces) {
            assertTrue("Domain interface $iface must be implemented in data/ or ml/", implCombined.contains(": $iface"))
            assertTrue(
                "Domain interface $iface must be bound with @Binds in di/",
                diCombined.contains("@Binds") && diCombined.contains("): $iface")
            )
        }
        assertTrue("DispatcherProvider must be bound with @Binds in di/", diCombined.contains("): DispatcherProvider"))
    }

    @Test
    fun test_dispatcher_qualifiers_exist_and_provide_distinct_cpu_and_io_dispatchers() {
        val qualSrc = File(pkgRoot, "core/DispatcherQualifiers.kt").readText()
        assertTrue(qualSrc.contains("@Qualifier"))
        assertTrue(qualSrc.contains("AnnotationRetention.BINARY"))
        assertTrue(qualSrc.contains("annotation class DefaultDispatcher"))
        assertTrue(qualSrc.contains("annotation class IoDispatcher"))
        assertTrue(qualSrc.contains("annotation class MainDispatcher"))

        // Verify runtime annotations exist and DispatcherModule provides distinct CPU & IO dispatchers
        assertEquals("DefaultDispatcher", DefaultDispatcher::class.java.simpleName)
        assertEquals("IoDispatcher", IoDispatcher::class.java.simpleName)
        assertEquals("MainDispatcher", MainDispatcher::class.java.simpleName)

        val defaultDisp = DispatcherModule.provideDefaultDispatcher()
        val ioDisp = DispatcherModule.provideIoDispatcher()
        assertSame(Dispatchers.Default, defaultDisp)
        assertSame(Dispatchers.IO, ioDisp)
        assertNotSame(defaultDisp, ioDisp)

        val provider = DefaultDispatcherProvider(default = defaultDisp, io = ioDisp, main = Dispatchers.Unconfined)
        assertSame(Dispatchers.Default, provider.default)
        assertSame(Dispatchers.IO, provider.io)

        // Ensure no hardcoded Dispatchers.IO / Dispatchers.Default outside di/
        val nonDiFiles = pkgRoot.walkTopDown()
            .filter { it.isFile && it.extension == "kt" && !it.path.contains("${File.separator}di${File.separator}") }
            .toList()
        val hardcodedDispatchers = nonDiFiles.filter {
            val t = it.readText()
            t.contains("Dispatchers.IO") || t.contains("Dispatchers.Default")
        }.map { it.name }
        assertEquals("0 hardcoded Dispatchers.IO/Default outside di/", emptyList<String>(), hardcodedDispatchers)
    }

    @Test
    fun test_no_singleton_or_ml_or_data_class_stores_context_field_or_uses_param_application_context() {
        val allMainKt = pkgRoot.walkTopDown().filter { it.isFile && it.extension == "kt" }.toList()
        val paramQualifierHits = mutableListOf<String>()
        val contextFieldHits = mutableListOf<String>()
        val missingAppCtxQualifierHits = mutableListOf<String>()

        val contextFieldRe = Regex("""\b(val|var)\s+\w+\s*:\s*Context\b""")
        val diContextParamRe = Regex("""(?:@Inject\s+constructor|@Provides[\s\S]{0,120}?fun\s+\w+)\s*\([^)]*\bContext\b[^)]*\)""")

        for (file in allMainKt) {
            val text = file.readText()
            if (text.contains("@param:")) {
                paramQualifierHits.add(file.name)
            }
            val isGuardedLayer = text.contains("@Singleton") ||
                file.path.contains("${File.separator}ml${File.separator}") ||
                file.path.contains("${File.separator}data${File.separator}") ||
                file.path.contains("${File.separator}di${File.separator}") ||
                file.path.contains("${File.separator}core${File.separator}") ||
                file.name.endsWith("ViewModel.kt")
            if (isGuardedLayer && contextFieldRe.containsMatchIn(text)) {
                contextFieldHits.add(file.name)
            }
            diContextParamRe.findAll(text).forEach { match ->
                if (!match.value.contains("@ApplicationContext")) {
                    missingAppCtxQualifierHits.add("${file.name}: ${match.value.take(80)}")
                }
            }
        }

        val engineSrc = File(pkgRoot, "ml/OnnxNewsAnalyzerEngine.kt").readText()
        assertFalse("OnnxNewsAnalyzerEngine must not import Context", engineSrc.contains("android.content.Context"))
        assertEquals("0 @param: qualifier prefixes allowed in app/src/main", emptyList<String>(), paramQualifierHits)
        assertEquals("0 Context val/var fields allowed in @Singleton/ml/data/di/core/ViewModel", emptyList<String>(), contextFieldHits)
        assertEquals("Every DI Context parameter must use @ApplicationContext", emptyList<String>(), missingAppCtxQualifierHits)
    }
}
