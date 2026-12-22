package com.example.fakenewsdetection.di

import android.util.Log
import com.example.fakenewsdetection.robustness.AppRoute
import com.example.fakenewsdetection.robustness.RedactingDiagnosticLogger
import com.example.fakenewsdetection.robustness.SafeNavigationRouter
import dagger.Module
import dagger.Provides
import dagger.hilt.InstallIn
import dagger.hilt.components.SingletonComponent
import javax.inject.Singleton

/**
 * Composition root Hilt untuk penyediaan utilitas aplikasi (penyimpanan lokal,
 * logger diagnostik ber-redaksi, dan router navigasi aman).
 */
@Module
@InstallIn(SingletonComponent::class)
object AppModule {

    @Provides
    @Singleton
    fun provideDiagnosticLogger(): RedactingDiagnosticLogger =
        RedactingDiagnosticLogger(sink = { line -> Log.i("FakeNewsDetection", line) })

    @Provides
    @Singleton
    fun provideSafeNavigationRouter(): SafeNavigationRouter = SafeNavigationRouter(initialRoute = AppRoute.HOME)
}
