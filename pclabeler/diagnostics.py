"""Startup diagnostics, crash logging, native Windows error dialog, and CLI console output.

Ensures a windowed Windows .exe NEVER exits silently:
- Writes step-by-step startup logs to `startup.log` next to the executable (or fallback dir).
- Installs `faulthandler` and `sys.excepthook` writing `crash.log` and popping a native Win32 MessageBox.
- Attaches parent console when invoked with `--version` / `--self-check` from cmd/PowerShell.
"""

from __future__ import annotations

import datetime
import faulthandler
import os
import platform
import sys
import traceback
from pathlib import Path
from typing import Optional

from pclabeler import APP_DISPLAY_NAME, APP_NAME, APP_VERSION


def get_app_base_dir() -> Path:
    """Return directory containing the frozen .exe or project root in source mode."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_writable_log_dir() -> Path:
    """Prefer exe sibling directory per spec §8; fallback to %LOCALAPPDATA% if read-only."""
    base = get_app_base_dir()
    try:
        probe = base / ".pcl_write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return base
    except OSError:
        local = os.environ.get("LOCALAPPDATA") or str(Path.home())
        fallback = Path(local) / APP_NAME / "logs"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


class StartupLogger:
    """Step-by-step startup logger writing UTF-8 lines immediately with flush."""

    def __init__(self, log_name: str = "startup.log") -> None:
        self.log_dir = get_writable_log_dir()
        self.log_path = self.log_dir / log_name
        self.crash_path = self.log_dir / "crash.log"
        self._fp = None
        self._fault_fp = None
        try:
            self._fp = open(self.log_path, "w", encoding="utf-8", buffering=1)
        except OSError:
            self._fp = None

    def step(self, message: str) -> None:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        line = f"[{ts}] {message}\n"
        if self._fp is not None:
            try:
                self._fp.write(line)
                self._fp.flush()
            except OSError:
                pass

    def log_environment(self) -> None:
        self.step(f"=== {APP_NAME} ({APP_DISPLAY_NAME}) v{APP_VERSION} 启动 ===")
        self.step(f"Executable: {sys.executable}")
        self.step(f"Frozen: {getattr(sys, 'frozen', False)}")
        self.step(f"Python: {sys.version.replace(os.linesep, ' ')}")
        self.step(f"OS: {platform.platform()} ({platform.machine()})")
        self.step(f"CWD: {os.getcwd()}")
        self.step(f"BaseDir: {get_app_base_dir()}")
        self.step(f"LogPath: {self.log_path}")
        self.step(f"Args: {sys.argv}")

    def enable_faulthandler(self) -> None:
        try:
            self._fault_fp = open(self.crash_path, "a", encoding="utf-8")
            faulthandler.enable(file=self._fault_fp, all_threads=True)
            self.step(f"faulthandler enabled -> {self.crash_path}")
        except Exception as exc:
            self.step(f"faulthandler setup skipped: {exc}")

    def write_crash(self, exc_type, exc_value, exc_tb) -> str:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        block = f"\n=== CRASH {ts} ===\n{formatted}\n"
        self.step(f"FATAL EXCEPTION: {exc_type.__name__}: {exc_value}")
        try:
            with open(self.crash_path, "a", encoding="utf-8") as fp:
                fp.write(block)
        except OSError:
            pass
        return formatted

    def close(self) -> None:
        if self._fp is not None:
            try:
                self._fp.flush()
                self._fp.close()
            except OSError:
                pass
            self._fp = None


def show_native_error_dialog(title: str, message: str) -> None:
    """Show a native Windows error box without relying on Qt (works even if Qt failed to load)."""
    if sys.platform == "win32":
        try:
            import ctypes

            MB_OK = 0x0
            MB_ICONERROR = 0x10
            ctypes.windll.user32.MessageBoxW(None, str(message), str(title), MB_OK | MB_ICONERROR)
            return
        except Exception:
            pass
    try:
        sys.stderr.write(f"\n[{title}]\n{message}\n")
        sys.stderr.flush()
    except Exception:
        pass


def attach_parent_console_if_windows() -> bool:
    """Ensure `--version` / `--self-check` produce visible stdout on Windows even in windowed exe builds.

    Handles both:
    1. Redirected stdout pipes (e.g., `PSAM.exe --version > out.txt` or subprocess capture).
    2. Interactive PowerShell / cmd console via `AttachConsole(ATTACH_PARENT_PROCESS)`.
    """
    if sys.platform != "win32":
        return True
    if sys.stdout is not None and sys.stderr is not None:
        try:
            sys.stdout.fileno()
            if hasattr(sys.stdout, "reconfigure"):
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            if hasattr(sys.stderr, "reconfigure"):
                sys.stderr.reconfigure(encoding="utf-8", errors="replace")
            return True
        except Exception:
            pass
    try:
        import ctypes
        import msvcrt

        kernel32 = ctypes.windll.kernel32
        STD_OUTPUT_HANDLE = -11
        STD_ERROR_HANDLE = -12
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

        out_h = kernel32.GetStdHandle(STD_OUTPUT_HANDLE)
        err_h = kernel32.GetStdHandle(STD_ERROR_HANDLE)
        out_type = kernel32.GetFileType(out_h) if out_h and out_h != INVALID_HANDLE_VALUE else 0
        err_type = kernel32.GetFileType(err_h) if err_h and err_h != INVALID_HANDLE_VALUE else 0

        # Case 1: stdout/stderr already redirected to pipe or file
        if out_type != 0:
            fd_out = msvcrt.open_osfhandle(out_h, os.O_WRONLY)
            sys.stdout = os.fdopen(fd_out, "w", encoding="utf-8", buffering=1)
            if err_type != 0:
                fd_err = msvcrt.open_osfhandle(err_h, os.O_WRONLY)
                sys.stderr = os.fdopen(fd_err, "w", encoding="utf-8", buffering=1)
            else:
                sys.stderr = sys.stdout
            return True

        # Case 2: interactive parent console
        ATTACH_PARENT_PROCESS = -1
        if bool(kernel32.AttachConsole(ATTACH_PARENT_PROCESS)):
            sys.stdout = open("CONOUT$", "w", encoding="utf-8", buffering=1)
            sys.stderr = open("CONOUT$", "w", encoding="utf-8", buffering=1)
            return True
    except Exception:
        pass
    return False


def install_global_exception_hook(logger: StartupLogger) -> None:
    """Install global exception hook so uncaught errors always log + alert the user."""

    def _hook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        formatted = logger.write_crash(exc_type, exc_value, exc_tb)
        short_msg = (
            f"{APP_DISPLAY_NAME} 遇到未捕获异常，已写入崩溃日志：\n"
            f"{logger.crash_path}\n\n"
            f"{exc_type.__name__}: {exc_value}\n\n"
            f"请将 startup.log 与 crash.log 一并反馈。"
        )
        show_native_error_dialog(f"{APP_DISPLAY_NAME} 启动/运行错误", short_msg)
        if sys.stderr is not None:
            try:
                sys.stderr.write(formatted)
                sys.stderr.flush()
            except Exception:
                pass

    sys.excepthook = _hook


def prepare_windows_dll_environment(logger: Optional[StartupLogger] = None) -> None:
    """Guard against Anaconda/MinGW `icuuc.dll` on PATH shadowing Windows System32's ICU DLL.

    Qt 6 links against Windows 11's unversioned `System32\\icuuc.dll` (`ucnv_close`, etc.).
    If Anaconda's `Library\\bin` is on PATH, Windows loads Anaconda's versioned `icuuc.dll`
    first, causing STATUS_ENTRYPOINT_NOT_FOUND (0xc0000139) when importing PyQt6.
    Preloading System32's `icuuc.dll` / `icuin.dll` guarantees Qt6 always binds the right DLL.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        sys32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
        for dll_name in ("icuuc.dll", "icuin.dll"):
            dll_path = os.path.join(sys32, dll_name)
            if os.path.exists(dll_path):
                ctypes.WinDLL(dll_path)
                if logger is not None:
                    logger.step(f"Preloaded Windows native {dll_path}")
    except Exception as exc:
        if logger is not None:
            logger.step(f"Windows ICU preload note: {exc}")


def check_model(model_id: str, logger: StartupLogger) -> int:
    """Exercise the same inference path as the workstation on synthetic, non-user data."""
    try:
        from pclabeler.core.demo_scene import generate_synthetic_forest_scene
        from pclabeler.segmentation.model_registry import (
            build_default_model_registry,
            load_user_and_detected_model_configs,
        )

        registry = build_default_model_registry()
        load_user_and_detected_model_configs(registry)
        if model_id not in registry or registry[model_id].status != "ready":
            ready = ", ".join(k for k, m in registry.items() if m.status == "ready")
            raise ValueError(f"Unsupported or unconfigured model. Available: {ready}")
        cloud, _ = generate_synthetic_forest_scene(num_trees=12, seed=42)
        from pclabeler.core.inventory_pipeline import segment_and_measure

        measured = segment_and_measure(
            registry[model_id], cloud, general=model_id in ("geometric_general", "voxel_dbscan")
        )
        if measured.error:
            raise RuntimeError(measured.error)
        out = measured.segmentation
        r = measured.analysis[0]
        if len(out.instance_id) != cloud.num_points:
            raise ValueError("Output length mismatch")
        message = f"[OK] {model_id}: {cloud.num_points} demo points, {out.num_instances} instances, {r['tree_ids']} measured trees, {r['crown_diameter_m']['n']} crown widths"
        code = 0
    except Exception as exc:
        message = f"[FAIL] {model_id}: {exc}"
        code = 1
    logger.step(message)
    if sys.stdout:
        print(message, flush=True)
    return code


def _check_tree_prompts() -> str:
    """Exercise frozen SciPy graph kernels as well as imports on a small synthetic scene."""
    import numpy as np
    from pclabeler.core.demo_scene import generate_synthetic_forest_scene
    from pclabeler.segmentation.click_segmenter import ClickSegmentParams
    from pclabeler.segmentation.forest_baseline import run_forest_baseline
    from pclabeler.segmentation.prompt_session import PromptSession
    from pclabeler.segmentation.select_any_tree import SelectAnyTreeEngine

    cloud, truth = generate_synthetic_forest_scene(num_trees=12, seed=42)
    engine = SelectAnyTreeEngine(cloud)
    tree = np.flatnonzero(truth == 1)
    agl = engine.cache.agl[tree]
    trunk = int(tree[(agl > 1.1) & (agl < 1.8)][0])
    tip = int(tree[agl.argmax()])
    proposals = run_forest_baseline(cloud).instance_id
    session = PromptSession(engine, trunk, ClickSegmentParams(mode="tree"), True, proposals)
    original = session.mask.copy()
    if not original[trunk] or not original[tip] or original.sum() < 500:
        raise RuntimeError("No first-click tree proposal")
    session.add(tip, False, 0)
    reduced = session.mask.copy()
    session.add(tip, True, 0)
    if reduced[tip] or not session.mask[tip] or session.mask.sum() <= reduced.sum() + 5:
        raise RuntimeError("Negative or positive tree correction failed")
    session.move(2)
    if not np.array_equal(session.mask, reduced) or cloud.labeled_mask().any():
        raise RuntimeError("Prompt undo or label protection failed")
    return f"[OK] Tree prompts: {int(original.sum())} proposed, {int(reduced.sum())} after exclusion, restored and undone"


def _check_datasets():
    """Exercise frozen h5py DLLs, the standalone reader resource, and stand computation."""
    import json
    import tempfile
    from zipfile import ZipFile
    import numpy as np
    import h5py
    from pclabeler.core.data_model import PointCloudData
    from pclabeler.core.exchange import export_training
    from pclabeler.core.stand import analyze_stand

    xyz = np.column_stack((np.zeros(96), np.zeros(96), np.linspace(0, 7, 96)))
    cloud = PointCloudData(
        xyz, np.zeros(3), ground_z=np.zeros(96), instance_id=np.ones(96), semantic_id=np.ones(96)
    )
    with tempfile.TemporaryDirectory(prefix="psam-check-") as tmp:
        path = export_training(cloud, Path(tmp) / "check.zip", ["npz", "pointcept", "h5", "treelearn"])
        with ZipFile(path) as z:
            manifest = json.loads(z.read("manifest.json"))
            if not z.read("read_training.py") or z.testzip():
                raise RuntimeError("Training pack incomplete")
            with h5py.File(z.extract(manifest["files"]["h5"]["path"], tmp), "r") as h:
                if int(h["mask"][:].sum()) != 96:
                    raise RuntimeError("HDF5 mask mismatch")
    report, _ = analyze_stand(cloud)
    if report["tree_ids"] != 1 or report["dbh_cm"]["n"]:
        raise RuntimeError("Stand summary mismatch")
    from pclabeler.core.forestry import Assumptions, per_hectare

    angle = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    x = np.cos(angle)
    y = np.sin(angle)
    points = np.vstack(
        [
            np.c_[x * w, y * w, np.full(len(x), z)]
            for w, z in ((0.15, 1.3), (1.0, 4.0), (1.0, 4.25), (1.0, 5.0), (1.0, 9.0))
        ]
    )
    n = len(points)
    sample = PointCloudData(
        points, np.zeros(3), ground_z=np.zeros(n), instance_id=np.ones(n), semantic_id=np.ones(n)
    )
    r, _ = analyze_stand(sample, assumptions=Assumptions(0.5, 500, 1.2))
    inv = per_hectare(r, confirmed=True, plot=dict(shape="rectangle", x=0.0, y=0.0, size=4.0, height=4.0))
    if not (0.19 < inv["canopy_cover"] < 0.20 and 190 < r["trees"][0]["biomass_kg"] < 192):
        raise RuntimeError("Crown union or biomass estimate failed")
    return "[OK] Training pack and stand: NPZ / Pointcept / HDF5 / TreeLearn, 96 source rows; circle fit, crown overlay and biomass"


def run_self_check(logger: Optional[StartupLogger] = None) -> int:
    """Verify core runtime dependencies and Qt/OpenGL importability. Returns 0 on success."""
    prepare_windows_dll_environment(logger)
    checks = []
    required = [
        ("numpy", "numpy"),
        ("scipy.spatial", "scipy.spatial"),
        ("scipy.ndimage", "scipy.ndimage"),
        ("scipy.sparse.csgraph", "scipy.sparse.csgraph"),
        ("h5py", "h5py"),
        ("shapely", "shapely"),
        ("laspy", "laspy"),
        ("lazrs", "lazrs"),
        ("PyQt6", "PyQt6.QtWidgets"),
        ("PyOpenGL", "OpenGL.GL"),
    ]
    failed = []
    for label, mod_name in required:
        try:
            mod = __import__(mod_name, fromlist=["__name__"])
            ver = getattr(mod, "__version__", "ok")
            checks.append(f"[OK] {label}: {ver}")
        except Exception as exc:
            msg = f"[FAIL] {label}: {type(exc).__name__}: {exc}"
            checks.append(msg)
            failed.append(msg)

    # Check internal core imports
    for label, mod_name in [
        ("pclabeler.core.io_engine", "pclabeler.core.io_engine"),
        ("pclabeler.segmentation.click_segmenter", "pclabeler.segmentation.click_segmenter"),
        ("pclabeler.segmentation.forest_baseline", "pclabeler.segmentation.forest_baseline"),
        ("pclabeler.ui.main_window", "pclabeler.ui.main_window"),
    ]:
        try:
            __import__(mod_name, fromlist=["*"])
            checks.append(f"[OK] {label}")
        except Exception as exc:
            msg = f"[FAIL] {label}: {type(exc).__name__}: {exc}"
            checks.append(msg)
            failed.append(msg)

    if not failed:
        try:
            checks.append(_check_tree_prompts())
            checks.append(_check_datasets())
        except Exception as exc:
            msg = f"[FAIL] Functional self-check: {type(exc).__name__}: {exc}"
            checks.append(msg)
            failed.append(msg)

    report = "\n".join([f"{APP_NAME} v{APP_VERSION} self-check:"] + checks)
    if logger is not None:
        for line in checks:
            logger.step(f"self-check: {line}")
    try:
        print(report)
        sys.stdout.flush()
    except Exception:
        pass
    return 0 if not failed else 1
