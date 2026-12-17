package com.example.fakenewsdetection

import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.background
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
class GuideActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            FakeNewsTheme {
                GuideScreen(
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
            AppRoute.DETECT -> {
                startActivity(Intent(this, MainActivity::class.java))
                finish()
            }
            AppRoute.HISTORY -> {
                startActivity(Intent(this, HistoryActivity::class.java))
                finish()
            }
            AppRoute.GUIDE -> Unit
        }
    }
}

@Composable
fun GuideScreen(onNavigate: (AppRoute) -> Unit) {
    Scaffold(
        bottomBar = {
            FakeNewsBottomBar(
                currentRoute = AppRoute.GUIDE,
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
                .padding(20.dp)
                .semantics { contentDescription = "Halaman Panduan Penggunaan FakeNews AI" },
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            Text(
                text = "Panduan Penggunaan",
                style = MaterialTheme.typography.headlineSmall,
                fontWeight = FontWeight.Bold
            )

            GuideSectionCard(
                title = "1. Cara Menganalisis Berita",
                body = "Masukkan judul lengkap dan minimal 2–3 paragraf isi berita pada menu Deteksi. " +
                    "Aplikasi mendeteksi bahasa otomatis dan menjalankan model TF-IDF + Linear SVM secara offline via ONNX Runtime."
            )
            GuideSectionCard(
                title = "2. Memahami Label Hasil",
                body = "FAKE NEWS menunjukkan pola leksikal mirip berita hoaks; REAL NEWS menunjukkan pola jurnalistik faktual; " +
                    "UNCERTAIN menandakan skor keyakinan di bawah ambang abstain sehingga perlu verifikasi manual."
            )
            GuideSectionCard(
                title = "3. Batasan & Penafian",
                body = "Aplikasi ini bukan fact-checker real-time dan tidak terhubung ke internet. " +
                    "Selalu lakukan verifikasi silang ke sumber berita resmi atau lembaga pemeriksa fakta " +
                    "seperti CekFakta, MAFINDO, atau Reuters Fact Check."
            )
        }
    }
}

@Composable
private fun GuideSectionCard(title: String, body: String) {
    Card(
        colors = CardDefaults.cardColors(containerColor = Color.White),
        shape = RoundedCornerShape(20.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(18.dp)) {
            Text(
                text = title,
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold
            )
            Spacer(modifier = Modifier.height(6.dp))
            Text(
                text = body,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
    }
}
