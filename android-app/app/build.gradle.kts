import java.io.File
import java.io.FileInputStream
import java.util.Properties

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.ksp)
    alias(libs.plugins.hilt.android)
    alias(libs.plugins.ktlint)
    alias(libs.plugins.detekt)
}

// ---------------------------------------------------------------------------
// Keystore Configuration for Release Builds
// ---------------------------------------------------------------------------
val keystorePropertiesFile: File? = listOf(
    rootProject.file("keystore.properties"),
    project.file("keystore.properties"),
    rootProject.file("android-app/keystore.properties"),
    rootProject.file("../keystore.properties")
).firstOrNull { it.exists() }

val keystoreProperties = Properties().apply {
    if (keystorePropertiesFile != null && keystorePropertiesFile.exists()) {
        FileInputStream(keystorePropertiesFile).use { load(it) }
    }
}

val hasReleaseSigning: Boolean = keystorePropertiesFile != null &&
    !keystoreProperties.getProperty("storeFile").isNullOrBlank() &&
    !keystoreProperties.getProperty("storePassword").isNullOrBlank() &&
    !keystoreProperties.getProperty("keyAlias").isNullOrBlank() &&
    !keystoreProperties.getProperty("keyPassword").isNullOrBlank()

kotlin {
    jvmToolchain(17)
    compilerOptions {
        allWarningsAsErrors.set(true)
    }
}

ktlint {
    android.set(true)
    ignoreFailures.set(false)
    filter {
        exclude("**/generated/**")
        exclude("**/build/**")
    }
}

detekt {
    buildUponDefaultConfig = true
    autoCorrect = false
    config.setFrom(rootProject.file("config/detekt/detekt.yml"))
    source.setFrom(files("src/main/java", "src/test/java"))
}

val robolectricSdk34: Configuration by configurations.creating {
    isTransitive = false
}
val robolectricSdk35: Configuration by configurations.creating {
    isTransitive = false
}

val robolectricDepsDir = layout.buildDirectory.dir("robolectric-deps")

val prepareRobolectricDeps by tasks.registering(Copy::class) {
    from(robolectricSdk34)
    from(robolectricSdk35)
    into(robolectricDepsDir)
}

android {
    namespace = "com.example.fakenewsdetection"
    compileSdk {
        version = release(36) {
            minorApiLevel = 1
        }
    }

    defaultConfig {
        applicationId = "com.example.fakenewsdetection"
        minSdk = 24
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    signingConfigs {
        if (hasReleaseSigning) {
            create("release") {
                val storePath = keystoreProperties.getProperty("storeFile")
                val resolvedStoreFile = if (File(storePath).isAbsolute) {
                    File(storePath)
                } else {
                    File(keystorePropertiesFile!!.parentFile, storePath)
                }
                storeFile = resolvedStoreFile
                storePassword = keystoreProperties.getProperty("storePassword")
                keyAlias = keystoreProperties.getProperty("keyAlias")
                keyPassword = keystoreProperties.getProperty("keyPassword")
                enableV1Signing = true
                enableV2Signing = true
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )

            if (hasReleaseSigning) {
                signingConfig = signingConfigs.getByName("release")
            }
        }
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    androidResources {
        // Hindari kompresi ganda pada artefak model biner/GZIP di dalam APK
        noCompress += listOf("gz", "onnx")
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    testOptions {
        unitTests {
            isIncludeAndroidResources = true
            all { testTask ->
                testTask.dependsOn(prepareRobolectricDeps)
                testTask.systemProperty("robolectric.offline", "true")
                testTask.systemProperty(
                    "robolectric.dependency.dir",
                    robolectricDepsDir.get().asFile.absolutePath
                )
            }
        }
    }
}

// Fail-fast bila assembleRelease dijalankan tanpa konfigurasi release keystore
gradle.taskGraph.whenReady {
    val releaseRequested = allTasks.any { task ->
        val name = task.name
        name.equals("assembleRelease", ignoreCase = true) ||
            name.equals("bundleRelease", ignoreCase = true) ||
            name.endsWith("Release", ignoreCase = false) &&
            task.project.name == "app" &&
            !name.contains("UnitTest") &&
            !name.contains("AndroidTest") &&
            !name.contains("lint", ignoreCase = true)
    }

    if (releaseRequested && !hasReleaseSigning) {
        throw GradleException(
            "\n[GAGAL] Konfigurasi rilis tidak lengkap!\n" +
                "Untuk melakukan build release, file 'keystore.properties' diperlukan agar APK ditandatangani.\n" +
                "Langkah penyelesaian:\n" +
                "  1. Salin 'keystore.properties.example' menjadi 'keystore.properties'.\n" +
                "  2. Buat keystore bila belum ada:\n" +
                "     keytool -genkeypair -v -keystore release-key.jks -keyalg RSA -keysize 2048 -validity 10000 -alias release-key\n" +
                "  3. Isi storeFile, storePassword, keyAlias, dan keyPassword di 'keystore.properties'.\n" +
                "Catatan: Untuk build lokal pengembangan, gunakan './gradlew assembleDebug'.\n"
        )
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.graphics)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.viewmodel.ktx)
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.material)

    // ONNX Runtime untuk inferensi model ML di Android
    implementation(libs.onnxruntime.android)

    // Hilt DI dengan KSP
    implementation(libs.hilt.android)
    ksp(libs.hilt.android.compiler)

    debugImplementation(libs.androidx.compose.ui.tooling)

    testImplementation(libs.junit)
    testImplementation(libs.org.json)
    testImplementation(libs.onnxruntime.jvm)
    testImplementation(libs.robolectric)
    robolectricSdk34(libs.robolectric.android.all.api34)
    robolectricSdk35(libs.robolectric.android.all.api35)
    testImplementation(libs.androidx.test.core)
    androidTestImplementation(libs.androidx.junit)
    androidTestImplementation(libs.androidx.espresso.core)
}
