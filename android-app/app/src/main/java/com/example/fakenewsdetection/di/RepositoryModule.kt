package com.example.fakenewsdetection.di

import com.example.fakenewsdetection.data.DefaultGuideRepository
import com.example.fakenewsdetection.data.DefaultHistoryRepository
import com.example.fakenewsdetection.data.DefaultNewsAnalysisRepository
import com.example.fakenewsdetection.domain.GuideRepository
import com.example.fakenewsdetection.domain.HistoryRepository
import com.example.fakenewsdetection.domain.NewsAnalysisRepository
import dagger.Binds
import dagger.Module
import dagger.hilt.InstallIn
import dagger.hilt.components.SingletonComponent
import javax.inject.Singleton

@Module
@InstallIn(SingletonComponent::class)
abstract class RepositoryModule {

    @Binds
    @Singleton
    abstract fun bindHistoryRepository(repository: DefaultHistoryRepository): HistoryRepository

    @Binds
    @Singleton
    abstract fun bindGuideRepository(repository: DefaultGuideRepository): GuideRepository

    @Binds
    @Singleton
    abstract fun bindNewsAnalysisRepository(repository: DefaultNewsAnalysisRepository): NewsAnalysisRepository
}
