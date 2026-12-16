"""Application entrypoint for PSAM.

Implements spec §2 & §8 startup reliability requirements:
- Step-by-step `startup.log` written next to exe BEFORE importing Qt/OpenGL.
- Global exception hook + faulthandler writing `crash.log` + Win32 MessageBoxW error dialog.
- `--version` and `--self-check` CLI self-diagnostics with visible output & proper exit codes.
"""

from __future__ import annotations

import argparse
import os
import sys

from pclabeler import APP_DISPLAY_NAME, APP_NAME, APP_VERSION
from pclabeler.diagnostics import (
    StartupLogger,
    attach_parent_console_if_windows,
    install_global_exception_hook,
    prepare_windows_dll_environment,
    run_self_check,
    show_native_error_dialog,
)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=APP_NAME, add_help=True)
    parser.add_argument("--version", action="store_true", help="输出版本信息并退出")
    parser.add_argument("--self-check", action="store_true", help="运行依赖与模块自检并退出")
    parser.add_argument("--check-model", metavar="ID", help="在合成林分上试运行一个已配置的模型，不读写用户点云")
    parser.add_argument("--demo", action="store_true", help="启动后自动加载 示例点云（12 棵模拟树）")
    parser.add_argument("file", nargs="?", default=None, help="可选：启动时自动打开的点云文件路径")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    is_cli_mode = any(flag in raw_argv for flag in ("--version", "--self-check", "--check-model", "-h", "--help"))
    if is_cli_mode:
        attach_parent_console_if_windows()

    logger = StartupLogger("startup.log")
    logger.log_environment()
    logger.enable_faulthandler()
    install_global_exception_hook(logger)

    try:
        args = parse_args(raw_argv)
    except SystemExit as exc:
        code = int(exc.code) if isinstance(exc.code, int) else 0
        logger.step(f"CLI argparse exit: code={code}")
        logger.close()
        return code

    if args.version:
        out = f"{APP_NAME} {APP_VERSION}"
        logger.step(f"--version -> {out}")
        print(out)
        sys.stdout.flush()
        logger.close()
        return 0

    if args.check_model:
        from pclabeler.diagnostics import check_model

        code = check_model(args.check_model, logger)
        logger.close()
        return code

    if args.self_check:
        logger.step("Running --self-check")
        code = run_self_check(logger)
        logger.step(f"--self-check completed with exit code {code}")
        logger.close()
        return code

    # Configure Qt & OpenGL compatibility before creating QApplication
    logger.step("Step 1/6: Preloading Windows System32 ICU DLLs & Importing PyQt6...")
    prepare_windows_dll_environment(logger)
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            qt_plugins = os.path.join(meipass, "PyQt6", "Qt6", "plugins")
            if os.path.isdir(qt_plugins):
                os.environ["QT_PLUGIN_PATH"] = qt_plugins
                logger.step(f"Set QT_PLUGIN_PATH={qt_plugins}")
    try:
        from PyQt6.QtCore import Qt, QTranslator, QLibraryInfo
        from PyQt6.QtGui import QSurfaceFormat
        from PyQt6.QtWidgets import QApplication
    except Exception as exc:
        logger.write_crash(type(exc), exc, exc.__traceback__)
        show_native_error_dialog(
            f"{APP_DISPLAY_NAME} 启动失败",
            f"无法加载 PyQt6 界面库：{exc}\n\n详见日志：{logger.log_path}",
        )
        logger.close()
        return 2

    logger.step("Step 2/6: Configuring OpenGL surface format (Compatibility Profile)...")
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL, True)
    fmt = QSurfaceFormat()
    fmt.setDepthBufferSize(24)
    fmt.setStencilBufferSize(8)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CompatibilityProfile)
    fmt.setSwapBehavior(QSurfaceFormat.SwapBehavior.DoubleBuffer)
    QSurfaceFormat.setDefaultFormat(fmt)

    logger.step("Step 3/6: Creating QApplication...")
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("PSAM.Desktop")
    app = QApplication([sys.argv[0]])
    from pclabeler.ui.controls import icon

    app.setWindowIcon(icon("logo"))
    app.setStyle("Fusion")
    qt_zh = QTranslator(app)
    if qt_zh.load("qtbase_zh_CN", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
        app.installTranslator(qt_zh)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_DISPLAY_NAME)
    app.setApplicationVersion(APP_VERSION)
    logger.step(f"Qt libraryPaths: {app.libraryPaths()}")
    logger.step(f"Qt platformName: {app.platformName()}")

    logger.step("Step 4/6: Loading theme & MainWindow...")
    from pclabeler.ui.main_window import MainWindow
    from pclabeler.ui.theme import WORKSTATION_STYLE

    app.setStyleSheet(WORKSTATION_STYLE)
    window = MainWindow(startup_logger=logger)

    logger.step("Step 5/6: Showing MainWindow...")
    window.show()
    app.processEvents()

    if args.demo:
        logger.step("Auto-loading synthetic demo forest (--demo)...")
        window.action_load_demo()
    elif args.file and os.path.exists(args.file):
        logger.step(f"Auto-loading initial file: {args.file}")
        window.load_cloud_file(args.file)

    logger.step("Step 6/6: MainWindow visible, entering Qt event loop.")
    exit_code = app.exec()
    logger.step(f"Application exited cleanly with code {exit_code}")
    logger.close()
    return int(exit_code)


if __name__ == "__main__":
    sys.exit(main())
