package com.example.fakenewsdetection

import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import com.example.fakenewsdetection.ui.FakeNewsTheme
import com.example.fakenewsdetection.ui.home.HomeScreen
import com.example.fakenewsdetection.ui.home.HomeViewModel
import dagger.hilt.android.AndroidEntryPoint

@AndroidEntryPoint
class HomeActivity : ComponentActivity() {

    private val viewModel: HomeViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            FakeNewsTheme {
                HomeScreen(
                    viewModel = viewModel,
                    onOpenDetection = { startActivity(Intent(this, MainActivity::class.java)) },
                    onOpenHistory = { startActivity(Intent(this, HistoryActivity::class.java)) },
                    onOpenGuide = { startActivity(Intent(this, GuideActivity::class.java)) }
                )
            }
        }
    }

    override fun onResume() {
        super.onResume()
        viewModel.refreshSummary()
    }
}
