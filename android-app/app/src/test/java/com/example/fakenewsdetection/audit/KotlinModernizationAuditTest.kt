package com.example.fakenewsdetection.audit

import android.view.ViewGroup
import androidx.compose.ui.platform.ComposeView
import androidx.lifecycle.Lifecycle
import androidx.test.core.app.ActivityScenario
import com.example.fakenewsdetection.FakeNewsApplication
import com.example.fakenewsdetection.GuideActivity
import dagger.hilt.internal.GeneratedComponentManagerHolder
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class KotlinModernizationAuditTest {

    private val appDir: File = File(".").canonicalFile
    private val projectRoot: File = requireNotNull(appDir.parentFile)

    @Test
    fun test_version_catalog_exists_and_no_hardcoded_dependency_coordinates_in_gradle_kts() {
        val catalog = File(projectRoot, "gradle/libs.versions.toml")
        assertTrue("Version catalog libs.versions.toml must exist", catalog.exists())
        val catalogText = catalog.readText()
        assertTrue(catalogText.contains("[versions]"))
        assertTrue(catalogText.contains("[libraries]"))
        assertTrue(catalogText.contains("[plugins]"))

        val coordRegex = Regex("""["'][a-zA-Z0-9._-]+:[a-zA-Z0-9._-]+:[a-zA-Z0-9._+-]+["']""")
        val gradleKtsFiles = listOf(
            File(projectRoot, "build.gradle.kts"),
            File(appDir, "build.gradle.kts")
        )
        for (file in gradleKtsFiles) {
            assertTrue("${file.name} must exist", file.exists())
            val matches = coordRegex.findAll(file.readText()).map { it.value }.toList()
            assertEquals("Hardcoded dependency coordinates found in ${file.path}: $matches", emptyList<String>(), matches)
        }
    }

    @Test
    fun test_kotlin_k2_agp_and_jvm_toolchain_17_or_21_configured() {
        val catalogText = File(projectRoot, "gradle/libs.versions.toml").readText()
        val kotlinMatch = requireNotNull(Regex("""kotlin\s*=\s*"(\d+)\.(\d+)\.(\d+)"""").find(catalogText)) {
            "Explicit kotlin version must be declared in libs.versions.toml"
        }
        val kotlinMajor = kotlinMatch.groupValues[1].toInt()
        assertTrue("Kotlin major version must be >= 2 (K2), got $kotlinMajor", kotlinMajor >= 2)

        val agpMatch = requireNotNull(Regex("""agp\s*=\s*"(\d+)\.(\d+)\.(\d+)"""").find(catalogText)) {
            "Explicit agp version must be declared in libs.versions.toml"
        }
        val agpMajor = agpMatch.groupValues[1].toInt()
        val agpMinor = agpMatch.groupValues[2].toInt()
        assertTrue("AGP must be >= 8.5, got $agpMajor.$agpMinor", agpMajor > 8 || (agpMajor == 8 && agpMinor >= 5))

        val appGradle = File(appDir, "build.gradle.kts").readText()
        assertTrue(
            "jvmToolchain(17) or jvmToolchain(21) must be configured",
            appGradle.contains("jvmToolchain(17)") || appGradle.contains("jvmToolchain(21)")
        )
        assertFalse("Legacy JavaVersion.VERSION_11 must not remain", appGradle.contains("VERSION_11"))
    }

    @Test
    fun test_zero_xml_layouts_java_groovy_and_legacy_view_apis() {
        val layoutDir = File(appDir, "src/main/res/layout")
        val xmlLayouts = if (layoutDir.exists()) layoutDir.listFiles()?.toList().orEmpty() else emptyList()
        assertEquals("0 XML layouts allowed in res/layout", emptyList<File>(), xmlLayouts)

        val javaFiles = projectRoot.walkTopDown()
            .filter { it.isFile && it.extension == "java" && !it.path.contains("${File.separator}build${File.separator}") }
            .toList()
        assertEquals("0 .java files allowed", emptyList<File>(), javaFiles)

        val groovyFiles = projectRoot.walkTopDown()
            .filter { it.isFile && it.extension == "gradle" && !it.path.contains("${File.separator}build${File.separator}") }
            .toList()
        assertEquals("0 Groovy .gradle files allowed", emptyList<File>(), groovyFiles)

        val mainKtFiles = File(appDir, "src/main/java").walkTopDown().filter { it.isFile && it.extension == "kt" }.toList()
        assertTrue(mainKtFiles.isNotEmpty())
        for (kt in mainKtFiles) {
            val content = kt.readText()
            assertFalse("Legacy findViewById found in ${kt.name}", content.contains("findViewById"))
            assertFalse("Legacy setContentView(R.layout found in ${kt.name}", content.contains("setContentView(R.layout"))
            assertFalse("Legacy AppCompatActivity found in ${kt.name}", content.contains("AppCompatActivity"))
        }

        val guideActivitySrc = File(appDir, "src/main/java/com/example/fakenewsdetection/GuideActivity.kt").readText()
        val guideScreenSrc = File(appDir, "src/main/java/com/example/fakenewsdetection/ui/guide/GuideScreen.kt").readText()
        assertTrue("GuideScreen must use @Composable", guideScreenSrc.contains("@Composable"))
        assertTrue("GuideActivity must use setContent", guideActivitySrc.contains("setContent {"))
    }

    @Test
    fun test_hilt_and_ksp_plugins_enabled_with_zero_kapt() {
        val catalogText = File(projectRoot, "gradle/libs.versions.toml").readText()
        assertTrue(catalogText.contains("com.google.dagger.hilt.android"))
        assertTrue(catalogText.contains("com.google.devtools.ksp"))

        val appGradle = File(appDir, "build.gradle.kts").readText()
        assertTrue(appGradle.contains("alias(libs.plugins.ksp)"))
        assertTrue(appGradle.contains("alias(libs.plugins.hilt.android)"))
        assertTrue(appGradle.contains("ksp(libs.hilt.android.compiler)"))
        assertFalse("0 kapt allowed in app/build.gradle.kts", Regex("""\bkapt\b""").containsMatchIn(appGradle))

        val rootGradle = File(projectRoot, "build.gradle.kts").readText()
        assertFalse("0 kapt allowed in root build.gradle.kts", Regex("""\bkapt\b""").containsMatchIn(rootGradle))

        val appSrc = File(appDir, "src/main/java/com/example/fakenewsdetection/FakeNewsApplication.kt").readText()
        val mainSrc = File(appDir, "src/main/java/com/example/fakenewsdetection/MainActivity.kt").readText()
        val guideSrc = File(appDir, "src/main/java/com/example/fakenewsdetection/GuideActivity.kt").readText()
        val moduleSrc = File(appDir, "src/main/java/com/example/fakenewsdetection/di/AppModule.kt").readText()

        assertTrue(appSrc.contains("@HiltAndroidApp"))
        assertTrue(mainSrc.contains("@AndroidEntryPoint"))
        assertTrue(guideSrc.contains("@AndroidEntryPoint"))
        assertTrue(moduleSrc.contains("@Module") && moduleSrc.contains("@InstallIn(SingletonComponent::class)"))
        // Prove KSP + Hilt ASM actually transformed FakeNewsApplication bytecode
        assertTrue(
            "Hilt KSP/ASM must transform FakeNewsApplication to implement GeneratedComponentManagerHolder",
            GeneratedComponentManagerHolder::class.java.isAssignableFrom(FakeNewsApplication::class.java)
        )
    }

    @Test
    fun test_guide_activity_compose_launches_to_resumed_without_exception() {
        ActivityScenario.launch(GuideActivity::class.java).use { scenario ->
            assertEquals(Lifecycle.State.RESUMED, scenario.state)
            scenario.onActivity { activity ->
                val contentRoot = activity.findViewById<ViewGroup>(android.R.id.content)
                assertNotNull(contentRoot)
                assertTrue("GuideActivity must render ComposeView", contentRoot.getChildAt(0) is ComposeView)
            }
        }
    }
}
