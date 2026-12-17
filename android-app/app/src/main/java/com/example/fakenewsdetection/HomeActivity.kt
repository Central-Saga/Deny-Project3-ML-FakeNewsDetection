package com.example.fakenewsdetection

import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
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
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.fakenewsdetection.robustness.AppRoute
import com.example.fakenewsdetection.ui.FakeNewsBottomBar
import com.example.fakenewsdetection.ui.FakeNewsTheme
import dagger.hilt.android.AndroidEntryPoint

@AndroidEntryPoint
class HomeActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            FakeNewsTheme {
                HomeScreen(
                    onOpenDetection = { startActivity(Intent(this, MainActivity::class.java)) },
                    onOpenHistory = { startActivity(Intent(this, HistoryActivity::class.java)) },
                    onOpenGuide = { startActivity(Intent(this, GuideActivity::class.java)) }
                )
            }
        }
    }
}

@Composable
fun HomeScreen(
    onOpenDetection: () -> Unit,
    onOpenHistory: () -> Unit,
    onOpenGuide: () -> Unit
) {
    Scaffold(
        bottomBar = {
            FakeNewsBottomBar(
                currentRoute = AppRoute.HOME,
                onNavigate = { route ->
                    when (route) {
                        AppRoute.DETECT -> onOpenDetection()
                        AppRoute.HISTORY -> onOpenHistory()
                        AppRoute.GUIDE -> onOpenGuide()
                        AppRoute.HOME -> Unit
                    }
                }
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
            verticalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.primary),
                shape = RoundedCornerShape(24.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(24.dp)) {
                    Text(
                        text = "FakeNews AI",
                        style = MaterialTheme.typography.headlineMedium,
                        fontWeight = FontWeight.Bold,
                        color = Color.White
                    )
                    Spacer(modifier = Modifier.height(8.dp))
                    Text(
                        text = "Deteksi kredibilitas artikel berita secara 100% offline dengan ONNX Runtime di perangkat Android.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = Color(0xFFE0E7FF)
                    )
                    Spacer(modifier = Modifier.height(16.dp))
                    Button(
                        onClick = onOpenDetection,
                        modifier = Modifier
                            .fillMaxWidth()
                            .semantics { contentDescription = "Mulai Analisis Berita" }
                    ) {
                        Text(text = "Mulai Analisis Berita")
                    }
                }
            }

            HomeMenuCard(
                title = "Deteksi Berita",
                subtitle = "Analisis judul dan isi artikel bahasa Inggris atau Indonesia secara offline.",
                onClick = onOpenDetection
            )
            HomeMenuCard(
                title = "Riwayat Analisis",
                subtitle = "Lihat dan kelola hasil deteksi yang tersimpan secara lokal di perangkat.",
                onClick = onOpenHistory
            )
            HomeMenuCard(
                title = "Panduan & Batasan Model",
                subtitle = "Pelajari cara kerja TF-IDF + Linear SVM, zona UNCERTAIN, dan etika penggunaan.",
                onClick = onOpenGuide
            )
        }
    }
}

@Composable
private fun HomeMenuCard(
    title: String,
    subtitle: String,
    onClick: () -> Unit
) {
    Card(
        colors = CardDefaults.cardColors(containerColor = Color.White),
        shape = RoundedCornerShape(20.dp),
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick)
            .semantics { contentDescription = title }
    ) {
        Column(modifier = Modifier.padding(18.dp)) {
            Text(
                text = title,
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
                color = MaterialTheme.colorScheme.onSurface
            )
            Spacer(modifier = Modifier.height(4.dp))
            Text(
                text = subtitle,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
    }
}
