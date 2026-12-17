package com.example.fakenewsdetection

import android.content.Intent
import android.os.Bundle
import android.os.Process
import android.os.SystemClock
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.fakenewsdetection.robustness.AppRoute
import com.example.fakenewsdetection.robustness.InputValidationResult
import com.example.fakenewsdetection.robustness.NewsInputValidator
import com.example.fakenewsdetection.robustness.RedactingDiagnosticLogger
import com.example.fakenewsdetection.robustness.UserErrorMapper
import com.example.fakenewsdetection.ui.FakeNewsBottomBar
import com.example.fakenewsdetection.ui.FakeNewsTheme
import dagger.hilt.android.AndroidEntryPoint
import java.util.concurrent.Executors
import javax.inject.Inject

@AndroidEntryPoint
class MainActivity : ComponentActivity() {

    @Inject
    lateinit var historyManager: LocalHistoryManager

    @Inject
    lateinit var diagnosticLogger: RedactingDiagnosticLogger

    private var classifier: FakeNewsClassifier? = null
    private val mlExecutor = Executors.newSingleThreadExecutor { task ->
        Thread(task, "ML-Worker")
    }

    private var titleText by mutableStateOf("")
    private var contentText by mutableStateOf("")
    private var modelReady by mutableStateOf(false)
    private var isAnalyzing by mutableStateOf(false)
    private var modelStatusText by mutableStateOf("Menyiapkan model offline...")
    private var errorMessage by mutableStateOf<String?>(null)
    private var latestResult by mutableStateOf<FakeNewsClassifier.PredictionResult?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        loadMachineLearningModel()

        setContent {
            FakeNewsTheme {
                DetectionScreen(
                    title = titleText,
                    content = contentText,
                    modelReady = modelReady,
                    isAnalyzing = isAnalyzing,
                    modelStatus = modelStatusText,
                    errorMessage = errorMessage,
                    result = latestResult,
                    onTitleChange = {
                        titleText = it
                        errorMessage = null
                    },
                    onContentChange = {
                        contentText = it
                        errorMessage = null
                    },
                    onDetectClick = { detectButtonClicked() },
                    onResetClick = { resetForm() },
                    onOpenHistory = { openHistory() },
                    onNavigate = { route -> navigateTo(route) }
                )
            }
        }
    }

    private fun navigateTo(route: AppRoute) {
        when (route) {
            AppRoute.HOME -> {
                val intent = Intent(this, HomeActivity::class.java).apply {
                    addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                }
                startActivity(intent)
                finish()
            }
            AppRoute.HISTORY -> openHistory()
            AppRoute.GUIDE -> {
                startActivity(Intent(this, GuideActivity::class.java))
                finish()
            }
            AppRoute.DETECT -> Unit
        }
    }

    private fun openHistory() {
        startActivity(Intent(this, HistoryActivity::class.java))
        finish()
    }

    private fun detectButtonClicked() {
        if (!modelReady) {
            errorMessage = "Model masih dimuat, silakan tunggu."
            return
        }
        when (val validation = NewsInputValidator.validate(titleText, contentText)) {
            is InputValidationResult.Rejected -> {
                errorMessage = validation.userMessage
            }
            is InputValidationResult.Valid -> {
                errorMessage = null
                detectNews(validation.title, validation.content)
            }
        }
    }

    private fun loadMachineLearningModel() {
        modelReady = false
        modelStatusText = "Menyiapkan model offline..."

        mlExecutor.execute {
            Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
            try {
                val startMs = SystemClock.elapsedRealtime()
                val loadedClassifier = FakeNewsClassifier(applicationContext)
                val elapsedMs = SystemClock.elapsedRealtime() - startMs
                diagnosticLogger.log("MainActivity", "Model vocabulary/IDF dimuat dalam ${elapsedMs} ms")
                classifier = loadedClassifier

                runOnUiThread {
                    if (isFinishing || isDestroyed) return@runOnUiThread
                    modelReady = true
                    modelStatusText = "2 model aktif • Bahasa dipilih otomatis"
                }
            } catch (e: Exception) {
                diagnosticLogger.log("MainActivity", "Gagal memuat model: ${e.message}")
                runOnUiThread {
                    if (isFinishing || isDestroyed) return@runOnUiThread
                    modelReady = false
                    modelStatusText = "Model gagal dimuat"
                    errorMessage = UserErrorMapper.toSafeMessage(e)
                }
            }
        }
    }

    private fun detectNews(title: String, content: String) {
        isAnalyzing = true
        mlExecutor.execute {
            Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
            try {
                val activeClassifier = classifier ?: error("Model belum selesai dimuat")
                val result = activeClassifier.predictAuto(title, content)
                runOnUiThread {
                    if (isFinishing || isDestroyed) return@runOnUiThread
                    latestResult = result
                    isAnalyzing = false
                    val predictionText = when (result.label) {
                        FakeNewsClassifier.LABEL_FAKE -> "FAKE NEWS"
                        FakeNewsClassifier.LABEL_REAL -> "REAL NEWS"
                        else -> "UNCERTAIN"
                    }
                    runCatching {
                        historyManager.saveHistory(title, content, predictionText, result.score)
                    }
                }
            } catch (e: Exception) {
                diagnosticLogger.log("MainActivity", "Gagal prediksi: ${e.message}")
                runOnUiThread {
                    if (isFinishing || isDestroyed) return@runOnUiThread
                    isAnalyzing = false
                    errorMessage = UserErrorMapper.toSafeMessage(e)
                }
            }
        }
    }

    private fun resetForm() {
        titleText = ""
        contentText = ""
        errorMessage = null
        latestResult = null
    }

    override fun onDestroy() {
        modelReady = false
        mlExecutor.execute {
            try {
                classifier?.close()
            } finally {
                classifier = null
            }
        }
        mlExecutor.shutdown()
        super.onDestroy()
    }
}

@Composable
fun DetectionScreen(
    title: String,
    content: String,
    modelReady: Boolean,
    isAnalyzing: Boolean,
    modelStatus: String,
    errorMessage: String?,
    result: FakeNewsClassifier.PredictionResult?,
    onTitleChange: (String) -> Unit,
    onContentChange: (String) -> Unit,
    onDetectClick: () -> Unit,
    onResetClick: () -> Unit,
    onOpenHistory: () -> Unit,
    onNavigate: (AppRoute) -> Unit
) {
    Scaffold(
        bottomBar = {
            FakeNewsBottomBar(
                currentRoute = AppRoute.DETECT,
                onNavigate = onNavigate
            )
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .background(MaterialTheme.colorScheme.background)
                .padding(innerPadding)
                .verticalScroll(rememberScrollState())
                .padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Text(
                text = "Deteksi Berita Palsu",
                style = MaterialTheme.typography.headlineSmall,
                fontWeight = FontWeight.Bold
            )
            Text(
                text = modelStatus,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )

            OutlinedTextField(
                value = title,
                onValueChange = onTitleChange,
                label = { Text("Judul Berita") },
                singleLine = true,
                modifier = Modifier
                    .fillMaxWidth()
                    .semantics { contentDescription = "Input Judul Berita" }
            )

            OutlinedTextField(
                value = content,
                onValueChange = onContentChange,
                label = { Text("Isi Berita") },
                minLines = 5,
                modifier = Modifier
                    .fillMaxWidth()
                    .semantics { contentDescription = "Input Isi Berita" }
            )

            if (!errorMessage.isNullOrBlank()) {
                Text(
                    text = errorMessage,
                    color = MaterialTheme.colorScheme.error,
                    style = MaterialTheme.typography.bodySmall
                )
            }

            Button(
                onClick = onDetectClick,
                enabled = modelReady && !isAnalyzing,
                modifier = Modifier
                    .fillMaxWidth()
                    .semantics { contentDescription = "Analisis Berita" }
            ) {
                Text(
                    text = when {
                        !modelReady -> "Memuat model..."
                        isAnalyzing -> "Menganalisis..."
                        else -> "Analisis Berita"
                    }
                )
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                OutlinedButton(
                    onClick = onResetClick,
                    modifier = Modifier
                        .weight(1f)
                        .semantics { contentDescription = "Reset Form" }
                ) {
                    Text("Reset")
                }
                OutlinedButton(
                    onClick = onOpenHistory,
                    modifier = Modifier
                        .weight(1f)
                        .semantics { contentDescription = "Buka Riwayat" }
                ) {
                    Text("Riwayat")
                }
            }

            if (result != null) {
                val (labelText, badgeColor, bgColor) = when (result.label) {
                    FakeNewsClassifier.LABEL_FAKE -> Triple("FAKE NEWS", Color(0xFFC62828), Color(0xFFFEF2F2))
                    FakeNewsClassifier.LABEL_REAL -> Triple("REAL NEWS", Color(0xFF15803D), Color(0xFFF0FDF4))
                    else -> Triple("UNCERTAIN", Color(0xFFB45309), Color(0xFFFFFBEB))
                }
                val (langText, modelInfo, disclaimer) = when (result.language) {
                    FakeNewsClassifier.ModelLanguage.INDONESIAN -> Triple(
                        "Bahasa terdeteksi: Indonesia",
                        "Political v3 • TF-IDF + Linear SVM",
                        "Model Indonesia dilatih pada berita politik. Prediksi berbasis pola teks dan bukan verifikasi fakta real-time."
                    )
                    FakeNewsClassifier.ModelLanguage.ENGLISH -> Triple(
                        "Detected language: English",
                        "English v1.3 • TF-IDF + Linear SVM",
                        "Prediction is based on learned textual patterns and is not real-time fact verification."
                    )
                }

                Card(
                    colors = CardDefaults.cardColors(containerColor = bgColor),
                    shape = RoundedCornerShape(20.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(modifier = Modifier.padding(18.dp)) {
                        Text(
                            text = labelText,
                            style = MaterialTheme.typography.titleLarge,
                            fontWeight = FontWeight.Bold,
                            color = badgeColor
                        )
                        Spacer(modifier = Modifier.height(6.dp))
                        Text(text = langText, style = MaterialTheme.typography.bodyMedium)
                        Text(
                            text = modelInfo,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Spacer(modifier = Modifier.height(8.dp))
                        Text(
                            text = disclaimer,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                }
            }
        }
    }
}
