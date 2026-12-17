package com.example.fakenewsdetection.ui.guide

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
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.MaterialTheme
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
import com.example.fakenewsdetection.domain.GuideSection
import com.example.fakenewsdetection.robustness.AppRoute
import com.example.fakenewsdetection.ui.FakeNewsBottomBar

@Composable
fun GuideScreen(viewModel: GuideViewModel, onNavigate: (AppRoute) -> Unit) {
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()
    GuideScreenContent(
        uiState = uiState,
        onSelectSection = viewModel::onSelectSection,
        onNavigate = onNavigate
    )
}

@Composable
fun GuideScreenContent(uiState: GuideUiState, onSelectSection: (String) -> Unit, onNavigate: (AppRoute) -> Unit) {
    val ready = uiState as GuideUiState.Ready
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

            ready.sections.forEach { section ->
                GuideSectionCard(
                    section = section,
                    selected = section.id == ready.selectedSectionId,
                    onClick = { onSelectSection(section.id) }
                )
            }
        }
    }
}

@Composable
private fun GuideSectionCard(section: GuideSection, selected: Boolean, onClick: () -> Unit) {
    val containerColor = if (selected) Color(0xFFEEF2FF) else Color.White
    Card(
        colors = CardDefaults.cardColors(containerColor = containerColor),
        shape = RoundedCornerShape(20.dp),
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick)
            .semantics { contentDescription = section.title }
    ) {
        Column(modifier = Modifier.padding(18.dp)) {
            Text(
                text = section.title,
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold
            )
            Spacer(modifier = Modifier.height(6.dp))
            Text(
                text = section.body,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
    }
}
