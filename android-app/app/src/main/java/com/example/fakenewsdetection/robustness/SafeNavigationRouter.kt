package com.example.fakenewsdetection.robustness

import com.example.fakenewsdetection.DetectionHistory

enum class AppRoute {
    HOME,
    DETECT,
    HISTORY,
    GUIDE
}

sealed interface NavigationResult {
    data class Navigated(val current: AppRoute, val backStackSize: Int) : NavigationResult
    data class Rejected(val rawRoute: String, val reason: String) : NavigationResult
}

/**
 * Proyeksi ringkasan publik tanpa membocorkan konten privat mentah (AND-09.08).
 */
data class PublicDetectionSummary(
    val id: Long,
    val prediction: String,
    val timestamp: Long
) {
    companion object {
        fun from(record: DetectionHistory): PublicDetectionSummary =
            PublicDetectionSummary(
                id = record.id,
                prediction = record.prediction,
                timestamp = record.timestamp
            )
    }
}

/**
 * Router navigasi & back-stack aman (AND-09.03, AND-09.04, AND-09.07).
 */
class SafeNavigationRouter(
    initialRoute: AppRoute = AppRoute.HOME
) {
    private val backStack = ArrayDeque<AppRoute>().apply { addLast(initialRoute) }

    val currentRoute: AppRoute
        get() = backStack.last()

    val backStackDepth: Int
        get() = backStack.size

    fun navigateTo(route: AppRoute): NavigationResult.Navigated {
        if (backStack.last() != route) {
            backStack.addLast(route)
        }
        return NavigationResult.Navigated(current = currentRoute, backStackSize = backStack.size)
    }

    fun navigateBack(): NavigationResult.Navigated {
        if (backStack.size > 1) {
            backStack.removeLast()
        }
        return NavigationResult.Navigated(current = currentRoute, backStackSize = backStack.size)
    }

    fun resolveDeepLink(rawUri: String): NavigationResult {
        val trimmed = rawUri.trim()
        if (trimmed.isBlank() || trimmed.contains("..") || !trimmed.startsWith("fakenews://")) {
            return NavigationResult.Rejected(trimmed, "Skema atau jalur deep-link tidak sah.")
        }
        val path = trimmed.removePrefix("fakenews://").lowercase()
        val route = when (path) {
            "home" -> AppRoute.HOME
            "detect" -> AppRoute.DETECT
            "history" -> AppRoute.HISTORY
            "guide" -> AppRoute.GUIDE
            else -> return NavigationResult.Rejected(trimmed, "Tujuan rute tidak dikenal.")
        }
        return navigateTo(route)
    }
}
