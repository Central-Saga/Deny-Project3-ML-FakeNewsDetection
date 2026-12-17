package com.example.fakenewsdetection.di

import com.example.fakenewsdetection.domain.NewsAnalyzerEngine
import com.example.fakenewsdetection.ml.OnnxNewsAnalyzerEngine
import dagger.Binds
import dagger.Module
import dagger.hilt.InstallIn
import dagger.hilt.components.SingletonComponent
import javax.inject.Singleton

/**
 * Composition root Hilt yang mengikat implementasi inferensi ML ([OnnxNewsAnalyzerEngine])
 * ke kontrak domain [NewsAnalyzerEngine] melalui `@Binds`.
 */
@Module
@InstallIn(SingletonComponent::class)
abstract class MlModule {

    @Binds
    @Singleton
    abstract fun bindNewsAnalyzerEngine(engine: OnnxNewsAnalyzerEngine): NewsAnalyzerEngine
}
