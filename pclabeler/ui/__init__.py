"""UI package for PSAM."""

from pclabeler.diagnostics import prepare_windows_dll_environment

# Ensure Windows System32 icuuc.dll is preloaded before any PyQt6 import
prepare_windows_dll_environment()
