package com.example.fakenewsdetection.di

import com.example.fakenewsdetection.core.DefaultDispatcher
import com.example.fakenewsdetection.core.DefaultDispatcherProvider
import com.example.fakenewsdetection.core.DispatcherProvider
import com.example.fakenewsdetection.core.IoDispatcher
import com.example.fakenewsdetection.core.MainDispatcher
import dagger.Binds
import dagger.Module
import dagger.Provides
import dagger.hilt.InstallIn
import dagger.hilt.components.SingletonComponent
import javax.inject.Singleton
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers

/**
 * Composition root Hilt untuk dispatcher coroutine berkualifier tidak ambigu
 * (@DefaultDispatcher, @IoDispatcher, @MainDispatcher) dan binding [DispatcherProvider].
 */
@Module
@InstallIn(SingletonComponent::class)
object DispatcherModule {

    @Provides
    @DefaultDispatcher
    fun provideDefaultDispatcher(): CoroutineDispatcher = Dispatchers.Default

    @Provides
    @IoDispatcher
    fun provideIoDispatcher(): CoroutineDispatcher = Dispatchers.IO

    @Provides
    @MainDispatcher
    fun provideMainDispatcher(): CoroutineDispatcher = Dispatchers.Main.immediate
}

@Module
@InstallIn(SingletonComponent::class)
abstract class DispatcherBindingModule {

    @Binds
    @Singleton
    abstract fun bindDispatcherProvider(provider: DefaultDispatcherProvider): DispatcherProvider
}
