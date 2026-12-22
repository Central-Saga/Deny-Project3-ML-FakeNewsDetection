package com.example.fakenewsdetection.audit

import java.io.File
import javax.xml.parsers.DocumentBuilderFactory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.w3c.dom.Element

class OfflinePrivacySecurityAuditTest {

    private val appDir: File = File(".").canonicalFile
    private val pkgRoot: File = File(appDir, "src/main/java/com/example/fakenewsdetection")

    private fun parseUsesPermissions(manifestFile: File): List<Pair<String, String>> {
        val factory = DocumentBuilderFactory.newInstance().apply { isNamespaceAware = true }
        val doc = factory.newDocumentBuilder().parse(manifestFile)
        val nodes = doc.getElementsByTagName("uses-permission")
        val result = mutableListOf<Pair<String, String>>()
        for (i in 0 until nodes.length) {
            val el = nodes.item(i) as Element
            val name = el.getAttributeNS("http://schemas.android.com/apk/res/android", "name")
                .ifBlank { el.getAttribute("android:name") }
            val toolsNode = el.getAttributeNS("http://schemas.android.com/tools", "node")
                .ifBlank { el.getAttribute("tools:node") }
            result.add(name to toolsNode)
        }
        return result
    }

    @Test
    fun test_manifest_declares_no_unused_network_or_internet_permissions() {
        val mainManifest = File(appDir, "src/main/AndroidManifest.xml")
        assertTrue("Main AndroidManifest.xml must exist", mainManifest.isFile)
        val mainText = mainManifest.readText()
        assertFalse("Manifest must not enable cleartext traffic", mainText.contains("usesCleartextTraffic=\"true\""))

        val forbiddenPermissions = setOf(
            "android.permission.INTERNET",
            "android.permission.ACCESS_NETWORK_STATE"
        )
        val requestedInMain = parseUsesPermissions(mainManifest)
            .filter { (name, toolsNode) -> name in forbiddenPermissions && toolsNode != "remove" }
        assertEquals(
            "Main manifest must not request INTERNET or ACCESS_NETWORK_STATE",
            emptyList<Pair<String, String>>(),
            requestedInMain
        )

        val mergedDir = File(appDir, "build/intermediates/merged_manifests/debug")
        if (mergedDir.isDirectory) {
            val mergedManifests = mergedDir.walkTopDown()
                .filter { it.isFile && it.name == "AndroidManifest.xml" }
                .toList()
            for (merged in mergedManifests) {
                val mergedPerms = parseUsesPermissions(merged)
                    .map { it.first }
                    .filter { it in forbiddenPermissions }
                assertEquals(
                    "Merged manifest ${merged.path} must contain 0 INTERNET/ACCESS_NETWORK_STATE permissions",
                    emptyList<String>(),
                    mergedPerms
                )
            }
        }
    }

    @Test
    fun test_main_sources_have_zero_network_clients_and_classify_strictly_offline() {
        val forbiddenTokens = listOf(
            "HttpURLConnection",
            "openConnection",
            "okhttp3",
            "retrofit2",
            "io.ktor",
            "ConnectivityManager",
            "NetworkCapabilities",
            "java.net.Socket",
            "WebView"
        )
        val mainKtFiles = pkgRoot.walkTopDown().filter { it.isFile && it.extension == "kt" }.toList()
        assertTrue("Expected production Kotlin sources", mainKtFiles.isNotEmpty())

        val violations = mutableListOf<String>()
        for (file in mainKtFiles) {
            file.readLines().forEachIndexed { idx, rawLine ->
                val code = rawLine.substringBefore("//")
                for (token in forbiddenTokens) {
                    if (code.contains(token)) {
                        violations.add("${file.name}:${idx + 1} contains $token")
                    }
                }
            }
        }
        assertEquals("0 network/HTTP clients allowed in offline app/src/main: $violations", emptyList<String>(), violations)

        val engineSrc = File(pkgRoot, "ml/OnnxNewsAnalyzerEngine.kt").readText()
        val classifierSrc = File(pkgRoot, "FakeNewsClassifier.kt").readText()
        assertTrue("OnnxNewsAnalyzerEngine must load via AssetManager", engineSrc.contains("AssetManager"))
        assertTrue("OnnxNewsAnalyzerEngine must declare isOfflineOnly = true", engineSrc.contains("isOfflineOnly: Boolean = true"))
        assertTrue("FakeNewsClassifier must load local assets via AssetManager", classifierSrc.contains("AssetManager"))
    }
}
