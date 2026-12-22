package com.example.fakenewsdetection.di

import android.content.Context
import android.content.res.AssetManager
import com.example.fakenewsdetection.core.AppLogger
import com.example.fakenewsdetection.robustness.AppRoute
import com.example.fakenewsdetection.robustness.RedactingDiagnosticLogger
import com.example.fakenewsdetection.robustness.SafeNavigationRouter
import dagger.Module
import dagger.Provides
import dagger.hilt.InstallIn
import dagger.hilt.android.qualifiers.ApplicationContext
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
    fun provideAssetManager(@ApplicationContext context: Context): AssetManager = context.assets

    @Provides
    @Singleton
    fun provideDiagnosticLogger(): RedactingDiagnosticLogger =
        RedactingDiagnosticLogger(sink = { line -> AppLogger.i("FakeNewsDetection", line) })

    @Provides
    @Singleton
    fun provideSafeNavigationRouter(): SafeNavigationRouter = SafeNavigationRouter(initialRoute = AppRoute.HOME)
}
