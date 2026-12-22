#!/usr/bin/env bash
set -euo pipefail

adb wait-for-device

for _ in $(seq 1 30); do
  boot_completed="$(adb shell getprop sys.boot_completed 2>/dev/null | tr -d '\r' || true)"
  if [ "$boot_completed" = "1" ] && adb shell pm path android >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

if ! ./gradlew connectedDebugAndroidTest --no-daemon --stacktrace; then
  sleep 5
  adb wait-for-device
  ./gradlew connectedDebugAndroidTest --no-daemon --stacktrace
fi
