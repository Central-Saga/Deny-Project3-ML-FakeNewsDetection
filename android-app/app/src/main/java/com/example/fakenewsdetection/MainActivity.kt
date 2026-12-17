package com.example.fakenewsdetection

import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import com.example.fakenewsdetection.robustness.AppRoute
import com.example.fakenewsdetection.ui.FakeNewsTheme
import com.example.fakenewsdetection.ui.detect.DetectScreen
import com.example.fakenewsdetection.ui.detect.DetectViewModel
import dagger.hilt.android.AndroidEntryPoint

@AndroidEntryPoint
class MainActivity : ComponentActivity() {

    private val viewModel: DetectViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            FakeNewsTheme {
                DetectScreen(
                    viewModel = viewModel,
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
}
