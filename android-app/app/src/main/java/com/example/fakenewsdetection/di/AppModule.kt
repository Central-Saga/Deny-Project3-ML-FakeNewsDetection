package com.example.fakenewsdetection.di

import android.content.Context
import android.util.Log
import com.example.fakenewsdetection.LocalHistoryManager
import com.example.fakenewsdetection.core.DefaultDispatcherProvider
import com.example.fakenewsdetection.core.DispatcherProvider
import com.example.fakenewsdetection.data.GuideRepositoryImpl
import com.example.fakenewsdetection.data.HistoryRepositoryImpl
import com.example.fakenewsdetection.domain.GuideRepository
import com.example.fakenewsdetection.domain.HistoryRepository
import com.example.fakenewsdetection.domain.NewsAnalyzerEngine
import com.example.fakenewsdetection.ml.OnnxNewsAnalyzerEngine
import com.example.fakenewsdetection.robustness.AppRoute
import com.example.fakenewsdetection.robustness.RedactingDiagnosticLogger
import com.example.fakenewsdetection.robustness.SafeNavigationRouter
import dagger.Module
import dagger.Provides
import dagger.hilt.InstallIn
import dagger.hilt.android.qualifiers.ApplicationContext
import dagger.hilt.components.SingletonComponent
import javax.inject.Singleton

@Module
@InstallIn(SingletonComponent::class)
object AppModule {

    @Provides
    @Singleton
    fun provideDispatcherProvider(): DispatcherProvider = DefaultDispatcherProvider()

    @Provides
    @Singleton
    fun provideLocalHistoryManager(@ApplicationContext context: Context): LocalHistoryManager = LocalHistoryManager(context)

    @Provides
    @Singleton
    fun provideHistoryRepository(impl: HistoryRepositoryImpl): HistoryRepository = impl

    @Provides
    @Singleton
    fun provideGuideRepository(impl: GuideRepositoryImpl): GuideRepository = impl

    @Provides
    @Singleton
    fun provideNewsAnalyzerEngine(impl: OnnxNewsAnalyzerEngine): NewsAnalyzerEngine = impl

    @Provides
    @Singleton
    fun provideDiagnosticLogger(): RedactingDiagnosticLogger =
        RedactingDiagnosticLogger(sink = { line -> Log.i("FakeNewsDetection", line) })

    @Provides
    @Singleton
    fun provideSafeNavigationRouter(): SafeNavigationRouter = SafeNavigationRouter(initialRoute = AppRoute.HOME)
}
