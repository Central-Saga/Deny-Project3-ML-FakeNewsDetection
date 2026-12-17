package com.example.fakenewsdetection.audit

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class StaticAnalysisAuditTest {

    private val appDir: File = File(".").canonicalFile
    private val projectRoot: File = requireNotNull(appDir.parentFile)

    @Test
    fun test_ktlint_and_detekt_plugins_declared_in_version_catalog_without_baseline() {
        val catalogText = File(projectRoot, "gradle/libs.versions.toml").readText()
        assertTrue(catalogText.contains("org.jlleitschuh.gradle.ktlint"))
        assertTrue(catalogText.contains("io.gitlab.arturbosch.detekt"))

        val rootGradle = File(projectRoot, "build.gradle.kts").readText()
        assertTrue(rootGradle.contains("alias(libs.plugins.ktlint)"))
        assertTrue(rootGradle.contains("alias(libs.plugins.detekt)"))

        val appGradle = File(appDir, "build.gradle.kts").readText()
        assertTrue(appGradle.contains("alias(libs.plugins.ktlint)"))
        assertTrue(appGradle.contains("alias(libs.plugins.detekt)"))

        val detektConfig = File(projectRoot, "config/detekt/detekt.yml")
        assertTrue("config/detekt/detekt.yml must exist", detektConfig.exists())
        assertTrue(detektConfig.readText().contains("UnsafeCallOnNullableType"))

        val baselineFiles = projectRoot.walkTopDown()
            .filter {
                it.isFile &&
                    !it.path.contains("${File.separator}build${File.separator}") &&
                    it.name.contains("baseline", ignoreCase = true) &&
                    it.extension == "xml"
            }
            .toList()
        assertEquals("0 detekt baseline files allowed", emptyList<File>(), baselineFiles)
    }

    @Test
    fun test_all_warnings_as_errors_enabled_in_app_build_gradle() {
        val appGradle = File(appDir, "build.gradle.kts").readText()
        assertTrue(appGradle.contains("jvmToolchain(17)"))
        assertTrue(
            "allWarningsAsErrors must be enabled in app/build.gradle.kts",
            appGradle.contains("allWarningsAsErrors.set(true)") || appGradle.contains("allWarningsAsErrors = true")
        )
    }

    @Test
    fun test_zero_non_null_assertion_operator_in_main_sources() {
        val mainDir = File(appDir, "src/main/java")
        val ktFiles = mainDir.walkTopDown().filter { it.isFile && it.extension == "kt" }.toList()
        assertTrue(ktFiles.isNotEmpty())

        val violations = mutableListOf<String>()
        for (kt in ktFiles) {
            kt.readLines().forEachIndexed { idx, rawLine ->
                val withoutLineComment = rawLine.substringBefore("//")
                val withoutStrings = withoutLineComment.replace(Regex("\"([^\"\\\\]|\\\\.)*\""), "\"\"")
                if (withoutStrings.contains("!!")) {
                    violations.add("${kt.name}:${idx + 1}")
                }
            }
        }
        assertEquals("0 non-null assertion (!!) allowed in src/main", emptyList<String>(), violations)
        assertFalse(violations.isNotEmpty())
    }
}
