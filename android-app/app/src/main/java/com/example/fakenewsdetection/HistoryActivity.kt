package com.example.fakenewsdetection

import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import com.example.fakenewsdetection.robustness.AppRoute
import com.example.fakenewsdetection.ui.FakeNewsTheme
import com.example.fakenewsdetection.ui.history.HistoryScreen
import com.example.fakenewsdetection.ui.history.HistoryViewModel
import dagger.hilt.android.AndroidEntryPoint

@AndroidEntryPoint
class HistoryActivity : ComponentActivity() {

    private val viewModel: HistoryViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            FakeNewsTheme {
                HistoryScreen(
                    viewModel = viewModel,
                    onNavigate = { route -> navigateTo(route) }
                )
            }
        }
    }

    override fun onResume() {
        super.onResume()
        viewModel.refresh()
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
            AppRoute.GUIDE -> {
                startActivity(Intent(this, GuideActivity::class.java))
                finish()
            }
            AppRoute.HISTORY -> Unit
        }
    }
}
