package com.example.fakenewsdetection.ui.detect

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
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.fakenewsdetection.domain.DetectedNewsLanguage
import com.example.fakenewsdetection.domain.NewsLabel
import com.example.fakenewsdetection.robustness.AppRoute
import com.example.fakenewsdetection.ui.FakeNewsBottomBar

@Composable
fun DetectScreen(viewModel: DetectViewModel, onOpenHistory: () -> Unit, onNavigate: (AppRoute) -> Unit) {
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()
    DetectScreenContent(
        uiState = uiState,
        onTitleChange = viewModel::onTitleChanged,
        onContentChange = viewModel::onContentChanged,
        onDetectClick = viewModel::onAnalyzeClicked,
        onRetryClick = viewModel::onRetryClicked,
        onResetClick = viewModel::onResetClicked,
        onOpenHistory = onOpenHistory,
        onNavigate = onNavigate
    )
}

@Composable
fun DetectScreenContent(
    uiState: DetectUiState,
    onTitleChange: (String) -> Unit,
    onContentChange: (String) -> Unit,
    onDetectClick: () -> Unit,
    onRetryClick: () -> Unit,
    onResetClick: () -> Unit,
    onOpenHistory: () -> Unit,
    onNavigate: (AppRoute) -> Unit
) {
    val isLoading = uiState is DetectUiState.Loading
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
                text = uiState.modelStatus,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )

            OutlinedTextField(
                value = uiState.title,
                onValueChange = onTitleChange,
                label = { Text("Judul Berita") },
                singleLine = true,
                modifier = Modifier
                    .fillMaxWidth()
                    .semantics { contentDescription = "Input Judul Berita" }
            )

            OutlinedTextField(
                value = uiState.content,
                onValueChange = onContentChange,
                label = { Text("Isi Berita") },
                minLines = 5,
                modifier = Modifier
                    .fillMaxWidth()
                    .semantics { contentDescription = "Input Isi Berita" }
            )

            if (uiState is DetectUiState.Error) {
                Text(
                    text = uiState.message,
                    color = MaterialTheme.colorScheme.error,
                    style = MaterialTheme.typography.bodySmall
                )
                if (uiState.canRetry) {
                    OutlinedButton(
                        onClick = onRetryClick,
                        modifier = Modifier
                            .fillMaxWidth()
                            .semantics { contentDescription = "Coba Lagi" }
                    ) {
                        Text("Coba Lagi")
                    }
                }
            }

            Button(
                onClick = onDetectClick,
                enabled = !isLoading,
                modifier = Modifier
                    .fillMaxWidth()
                    .semantics { contentDescription = "Analisis Berita" }
            ) {
                Text(text = if (isLoading) "Menganalisis..." else "Analisis Berita")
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

            if (uiState is DetectUiState.Success) {
                val res = uiState.result
                val (badgeColor, bgColor) = when (res.label) {
                    NewsLabel.FAKE -> Color(0xFFC62828) to Color(0xFFFEF2F2)
                    NewsLabel.REAL -> Color(0xFF15803D) to Color(0xFFF0FDF4)
                    NewsLabel.UNCERTAIN -> Color(0xFFB45309) to Color(0xFFFFFBEB)
                }
                val (langText, modelInfo, disclaimer) = when (res.language) {
                    DetectedNewsLanguage.INDONESIAN -> Triple(
                        "Bahasa terdeteksi: Indonesia",
                        "Political v3 • TF-IDF + Linear SVM",
                        "Model Indonesia dilatih pada berita politik. Prediksi berbasis pola teks dan bukan verifikasi fakta real-time."
                    )
                    DetectedNewsLanguage.ENGLISH -> Triple(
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
                            text = res.displayLabel,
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
