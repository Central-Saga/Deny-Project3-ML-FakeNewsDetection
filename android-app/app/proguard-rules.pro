# ProGuard / R8 Rules for FakeNews AI

# Preserve line numbers and source file attributes for crash diagnostics
-keepattributes SourceFile,LineNumberTable,*Annotation*,Signature,InnerClasses,EnclosingMethod
-renamesourcefileattribute SourceFile

# ===========================================================================
# ONNX Runtime Android & JNI Rules
# ===========================================================================
-keep class ai.onnxruntime.** { *; }
-keepclassmembers class ai.onnxruntime.** {
    native <methods>;
    *;
}
-dontwarn ai.onnxruntime.**

# Preserve all native methods across the application
-keepclasseswithmembernames class * {
    native <methods>;
}

# ===========================================================================
# ML Pipeline & Classifier Classes
# ===========================================================================
-keep class com.example.fakenewsdetection.FakeNewsClassifier** { *; }
-keep class com.example.fakenewsdetection.ml.OnnxNewsAnalyzerEngine** { *; }
-keep class com.example.fakenewsdetection.TextPreprocessor** { *; }
-keep class com.example.fakenewsdetection.data.LocalHistoryManager** { *; }
-keep class com.example.fakenewsdetection.domain.NewsClassification** { *; }
-keep class com.example.fakenewsdetection.domain.AnalysisOutcome** { *; }

# ===========================================================================
# Strip Debug/Verbose/Info Logging in Release Builds (AND-13.04)
# ===========================================================================
-assumenosideeffects class android.util.Log {
    public static boolean isLoggable(java.lang.String, int);
    public static int v(...);
    public static int d(...);
    public static int i(...);
}