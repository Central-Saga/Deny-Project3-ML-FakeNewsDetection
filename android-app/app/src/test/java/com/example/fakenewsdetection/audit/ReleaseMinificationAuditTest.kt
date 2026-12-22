package com.example.fakenewsdetection.audit

import java.io.File
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ReleaseMinificationAuditTest {

    private val appDir: File = File(".").canonicalFile

    @Test
    fun test_release_build_enables_r8_minification_and_links_proguard_rules() {
        val buildGradle = File(appDir, "build.gradle.kts")
        assertTrue("app/build.gradle.kts must exist", buildGradle.isFile)
        val src = buildGradle.readText()

        assertTrue("release build must enable R8 minification", src.contains("isMinifyEnabled = true"))
        assertTrue("release build must enable resource shrinking", src.contains("isShrinkResources = true"))
        assertTrue("release build must link proguard-rules.pro", src.contains("\"proguard-rules.pro\""))
        assertFalse(
            "assembleRelease must not abort with GradleException when keystore.properties is absent in CI",
            src.contains("throw GradleException(")
        )
    }

    @Test
    fun test_proguard_rules_keep_onnx_runtime_model_classes_and_strip_release_logs() {
        val proguardFile = File(appDir, "proguard-rules.pro")
        assertTrue("app/proguard-rules.pro must exist", proguardFile.isFile)
        val rules = proguardFile.readText()

        assertTrue("Must keep ONNX Runtime SDK classes", rules.contains("-keep class ai.onnxruntime.**"))
        assertTrue(
            "Must keep ml/OnnxNewsAnalyzerEngine adapter",
            rules.contains("-keep class com.example.fakenewsdetection.ml.OnnxNewsAnalyzerEngine**")
        )
        assertTrue("Must keep FakeNewsClassifier", rules.contains("-keep class com.example.fakenewsdetection.FakeNewsClassifier**"))
        assertTrue("Must strip debug/info android.util.Log in release", rules.contains("-assumenosideeffects class android.util.Log"))
        assertFalse("Must not use blanket -dontwarn **", rules.contains("-dontwarn **"))
    }
}
