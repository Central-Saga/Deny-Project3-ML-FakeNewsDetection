package com.example.fakenewsdetection.audit

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class TestQualityAuditTest {

    private fun testSourceRoots(): List<File> {
        val candidates = listOf(File("src/test"), File("src/androidTest"), File("app/src/test"), File("app/src/androidTest"))
        return candidates.filter { it.isDirectory }.distinctBy { it.canonicalPath }
    }

    private fun allTestKotlinFiles(): List<File> = testSourceRoots()
        .flatMap { root -> root.walkTopDown().filter { it.isFile && it.extension == "kt" }.toList() }
        .sortedBy { it.path }

    private fun extractMethodBody(source: String, startIndex: Int): String {
        var pos = startIndex
        while (pos < source.length && source[pos] != '{' && source[pos] != '=') {
            pos++
        }
        if (pos >= source.length) return ""
        if (source[pos] == '=') {
            val bracePos = source.indexOf('{', pos)
            if (bracePos < 0) return ""
            pos = bracePos
        }
        var depth = 0
        val bodyStart = pos
        while (pos < source.length) {
            when (source[pos]) {
                '{' -> depth++
                '}' -> {
                    depth--
                    if (depth == 0) return source.substring(bodyStart, pos + 1)
                }
            }
            pos++
        }
        return source.substring(bodyStart)
    }

    @Test
    fun test_no_thread_sleep_in_any_unit_or_instrumented_test() {
        val files = allTestKotlinFiles()
        assertTrue("Expected test Kotlin files to audit", files.isNotEmpty())

        val forbiddenThreadSleep = "Thread" + ".sleep"
        val forbiddenSystemClockSleep = "SystemClock" + ".sleep"
        val violations = mutableListOf<String>()

        files.forEach { file ->
            file.readLines().forEachIndexed { idx, line ->
                if (line.contains(forbiddenThreadSleep) || line.contains(forbiddenSystemClockSleep)) {
                    violations.add("${file.name}:${idx + 1}: ${line.trim()}")
                }
            }
        }

        assertEquals(
            "Test sources must have 0 sleep calls (use CountDownLatch/CompletableDeferred/runTest): $violations",
            emptyList<String>(),
            violations
        )
    }

    @Test
    fun test_every_annotated_test_contains_meaningful_assertions() {
        val files = allTestKotlinFiles()
        assertTrue("Expected test Kotlin files to audit", files.isNotEmpty())

        val testDeclRegex = Regex("""@Test\b(?:\([^)]*\))?[\s\S]{0,120}?fun\s+([A-Za-z0-9_` ]+)\s*\(""")
        val assertionRegex = Regex("""\b(assert[A-Z]\w*|verify\w*|fail\s*\(|expect\w*|check\s*\(|require\s*\()""")
        val forbiddenDummyAssert = "assertTrue" + "(true)"
        val forbiddenIgnore = "@" + "Ignore"

        var totalAnnotatedTests = 0
        val missingAssertion = mutableListOf<String>()
        val dummyOrIgnored = mutableListOf<String>()

        files.forEach { file ->
            val content = file.readText()
            if (content.contains(forbiddenDummyAssert)) {
                dummyOrIgnored.add("${file.name}: contains dummy assertion")
            }
            if (content.contains(forbiddenIgnore)) {
                dummyOrIgnored.add("${file.name}: contains ignored test")
            }
            testDeclRegex.findAll(content).forEach { match ->
                totalAnnotatedTests++
                val fnName = match.groupValues[1].trim()
                val header = content.substring(match.range.first, match.range.last + 1)
                val body = extractMethodBody(content, match.range.last + 1)
                if (!header.contains("expected") && !assertionRegex.containsMatchIn(body)) {
                    missingAssertion.add("${file.name}:$fnName")
                }
            }
        }

        assertTrue("Expected > 100 annotated @Test methods, found $totalAnnotatedTests", totalAnnotatedTests > 100)
        assertEquals("0 dummy or ignored tests allowed: $dummyOrIgnored", emptyList<String>(), dummyOrIgnored)
        assertEquals(
            "Every @Test must contain meaningful assertions: $missingAssertion",
            emptyList<String>(),
            missingAssertion
        )
    }
}
