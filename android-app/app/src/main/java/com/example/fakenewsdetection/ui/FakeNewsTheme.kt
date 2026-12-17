package com.example.fakenewsdetection.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Text
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import com.example.fakenewsdetection.robustness.AppRoute

private val FakeNewsLightColors = lightColorScheme(
    primary = Color(0xFF4F46E5),
    onPrimary = Color.White,
    secondary = Color(0xFF0284C7),
    onSecondary = Color.White,
    background = Color(0xFFF8FAFC),
    onBackground = Color(0xFF0F172A),
    surface = Color.White,
    onSurface = Color(0xFF0F172A),
    surfaceVariant = Color(0xFFF1F5F9),
    onSurfaceVariant = Color(0xFF475569),
    error = Color(0xFFC62828),
    onError = Color.White
)

@Composable
fun FakeNewsTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = FakeNewsLightColors,
        content = content
    )
}

@Composable
fun FakeNewsBottomBar(
    currentRoute: AppRoute,
    onNavigate: (AppRoute) -> Unit
) {
    val items = listOf(
        AppRoute.HOME to "Beranda",
        AppRoute.DETECT to "Deteksi",
        AppRoute.HISTORY to "Riwayat",
        AppRoute.GUIDE to "Panduan"
    )
    NavigationBar(containerColor = Color.White) {
        items.forEach { (route, label) ->
            NavigationBarItem(
                selected = currentRoute == route,
                onClick = { if (currentRoute != route) onNavigate(route) },
                icon = {
                    val symbol = when (route) {
                        AppRoute.HOME -> "H"
                        AppRoute.DETECT -> "D"
                        AppRoute.HISTORY -> "R"
                        AppRoute.GUIDE -> "P"
                    }
                    Text(text = symbol)
                },
                label = { Text(text = label) },
                modifier = Modifier.semantics {
                    contentDescription = "Navigasi $label"
                }
            )
        }
    }
}
