"""Native Windows 11 PyInstaller build & post-build verification script (§8).

Produces:
- dist/PSAM/PSAM.exe (clean onedir distribution, fast startup, no temp unpack delay)
- release/PSAM-v<version>-win64.zip (portable ready-to-run archive)

Automatically verifies:
1. Zero case-insensitive filename collisions across the entire bundle.
2. Zero Wine fake DLLs; scans DLL inventory.
3. Unpacks the release ZIP to a fresh clean directory and runs `--version` and `--self-check` there.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from pclabeler import APP_NAME, APP_VERSION

ROOT = Path(__file__).resolve().parent
DIST_DIR = ROOT / "dist"
BUILD_DIR = ROOT / "build"
RELEASE_DIR = ROOT / "release"
VERSION = APP_VERSION


def run_pyinstaller() -> Path:
    py = Path(sys.executable)
    site_packages = ROOT / ".venv" / "Lib" / "site-packages"
    qt_plugins = site_packages / "PyQt6" / "Qt6" / "plugins"
    extra_bins = []
    for sub in ("platforms", "styles", "imageformats", "iconengines"):
        src_dir = qt_plugins / sub
        if src_dir.is_dir():
            extra_bins += ["--add-binary", f"{src_dir};PyQt6/Qt6/plugins/{sub}"]

    cmd = [
        str(py),
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--version-file",
        str(BUILD_DIR / "psam_version.txt"),
        "--icon",
        str(ROOT / "pclabeler" / "ui" / "PSAM.ico"),
        "--onedir",
        "--name",
        APP_NAME,
        "--collect-submodules",
        "pclabeler",
        "--collect-all",
        "lazrs",
        *extra_bins,
        "--add-data",
        f"{ROOT / 'pclabeler' / 'core' / 'read_training.py'};pclabeler/core",
        "--add-data",
        f"{qt_plugins.parent / 'translations' / 'qtbase_zh_CN.qm'};PyQt6/Qt6/translations",
        "--hidden-import",
        "PyQt6.QtOpenGLWidgets",
        "--hidden-import",
        "PyQt6.QtOpenGL",
        "--hidden-import",
        "OpenGL.GL",
        "--hidden-import",
        "OpenGL.GL.shaders",
        "--hidden-import",
        "OpenGL.platform.win32",
        "--hidden-import",
        "OpenGL.arrays.numpymodule",
        "--hidden-import",
        "OpenGL.arrays.ctypesarrays",
        "--hidden-import",
        "OpenGL.arrays.ctypespointers",
        "--hidden-import",
        "OpenGL.arrays.lists",
        "--hidden-import",
        "OpenGL.arrays.nones",
        "--hidden-import",
        "OpenGL.arrays.vbo",
        "--exclude-module",
        "OpenGL.Tk",
        "--exclude-module",
        "tkinter",
        "--exclude-module",
        "matplotlib",
        "--exclude-module",
        "pytest",
        str(ROOT / "app.py"),
    ]
    subprocess.run([str(py), "-m", "tools.build_identity"], cwd=str(ROOT), check=True)
    print("[BUILD] Running PyInstaller...")
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    bundle_dir = DIST_DIR / APP_NAME
    if not (bundle_dir / f"{APP_NAME}.exe").exists():
        raise RuntimeError(f"Expected exe not found at {bundle_dir / f'{APP_NAME}.exe'}")
    qwin = list(bundle_dir.rglob("qwindows.dll"))
    if not qwin:
        raise RuntimeError("Qt platform plugin qwindows.dll was NOT bundled! Check PyQt6 plugins.")
    print(f"[CHECK] Qt platform plugin verified: {qwin[0].relative_to(bundle_dir)}")
    for manual in ("README.md", "PROMPT_GUIDE.md", "PSAM_RESEARCH.md", "TRAINING_AND_STAND.md"):
        shutil.copy2(ROOT / manual, bundle_dir / manual)
    (bundle_dir / "tools").mkdir(exist_ok=True)
    shutil.copy2(ROOT / "tools" / "treex_laz.py", bundle_dir / "tools" / "treex_laz.py")
    shutil.copy2(ROOT / "tools" / "segmentanytree_v2.py", bundle_dir / "tools" / "segmentanytree_v2.py")
    return bundle_dir


def check_case_collisions(bundle_dir: Path) -> None:
    seen: dict[str, Path] = {}
    collisions = []
    for p in bundle_dir.rglob("*"):
        rel = p.relative_to(bundle_dir).as_posix()
        key = rel.lower()
        if key in seen:
            collisions.append((str(seen[key]), rel))
        else:
            seen[key] = Path(rel)
    if collisions:
        raise RuntimeError(f"Case-insensitive path collisions found: {collisions}")
    print(f"[CHECK] Case-collision scan passed: 0 collisions across {len(seen)} entries.")


def check_dll_integrity(bundle_dir: Path) -> None:
    # Remove any conflicting Anaconda/MinGW icu*.dll if PyInstaller picked them up from PATH
    removed_icu = []
    for bad in ("icuuc.dll", "icuin.dll", "icudt*.dll"):
        for p in bundle_dir.rglob(bad):
            p.unlink(missing_ok=True)
            removed_icu.append(str(p.relative_to(bundle_dir)))
    if removed_icu:
        print(f"[CHECK] Removed conflicting bundled ICU DLLs (using Windows System32 ICU): {removed_icu}")

    dlls = list(bundle_dir.rglob("*.dll"))
    suspicious = []
    for dll in dlls:
        try:
            head = dll.read_bytes()[:4096]
            if b"Wine placeholder DLL" in head or b"wine_unix_call" in head:
                suspicious.append(str(dll.relative_to(bundle_dir)))
        except OSError:
            pass
    if suspicious:
        raise RuntimeError(f"Wine fake DLLs detected: {suspicious}")
    print(f"[CHECK] DLL scan passed: {len(dlls)} native Windows DLLs verified, 0 Wine DLLs.")


def package_zip(bundle_dir: Path) -> Path:
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RELEASE_DIR / f"{APP_NAME}-v{VERSION}-win64.zip"
    if zip_path.exists():
        zip_path.unlink()
    print(f"[PACKAGE] Creating portable archive: {zip_path}")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(bundle_dir.rglob("*")):
            if p.is_file():
                arc = Path(APP_NAME) / p.relative_to(bundle_dir)
                zf.write(p, arc.as_posix())
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[PACKAGE] Done: {zip_path} ({size_mb:.1f} MB)")
    return zip_path


def smoke_test_clean_unzip(zip_path: Path) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    with tempfile.TemporaryDirectory(prefix="pcl_clean_test_") as tmp:
        tmp_path = Path(tmp)
        print(f"[SMOKE] Extracting archive to clean directory: {tmp_path}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_path)
        exe = tmp_path / APP_NAME / f"{APP_NAME}.exe"
        assert exe.exists(), f"Missing {exe}"

        # Run --version
        r_ver = subprocess.run(
            [str(exe), "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30
        )
        log_file = exe.parent / "startup.log"
        log_text = log_file.read_text(encoding="utf-8", errors="replace") if log_file.exists() else ""
        print(f"[SMOKE] --version exit={r_ver.returncode}, stdout={r_ver.stdout.strip()!r}")
        if r_ver.returncode != 0 or APP_NAME not in (r_ver.stdout + log_text):
            raise RuntimeError(f"--version failed: rc={r_ver.returncode}, out={r_ver.stdout!r}, log={log_text!r}")

        # Run --self-check
        r_chk = subprocess.run(
            [str(exe), "--self-check"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        log_text = log_file.read_text(encoding="utf-8", errors="replace") if log_file.exists() else ""
        print(f"[SMOKE] --self-check exit={r_chk.returncode}")
        print(r_chk.stdout.strip())
        if r_chk.returncode != 0 or "[OK] Tree prompts:" not in (r_chk.stdout + log_text):
            raise RuntimeError(
                f"--self-check failed: rc={r_chk.returncode}\nSTDOUT:\n{r_chk.stdout}\nLOG:\n{log_text}"
            )
        print("[SMOKE] Clean-unzip self-check PASSED (exit=0, startup.log written next to exe).")

        for model_id in ("stem_paths", "voxel_dbscan", "axis_forest", "slam_forest"):
            check = subprocess.run(
                [str(exe), "--check-model", model_id],
                cwd=exe.parent,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=45,
            )
            print(f"[SMOKE] {check.stdout.strip()}")
            if check.returncode != 0 or f"[OK] {model_id}" not in check.stdout:
                raise RuntimeError(f"Packaged inference failed: {model_id} {check.stderr} {check.stdout}")

        # The OpenGL canvas is lazy: load the demo so this exercises the real shader pipeline.
        import time

        if log_file.exists():
            log_file.unlink()
        proc = subprocess.Popen([str(exe), "--demo"], cwd=str(exe.parent))
        gui_ready = False
        gl_ready = False
        for _ in range(40):
            time.sleep(0.25)
            if log_file.exists():
                t = log_file.read_text(encoding="utf-8", errors="replace")
                if "Step 6/6: MainWindow visible" in t:
                    gui_ready = True
                if "GLSL EDL: ON" in t:
                    gl_ready = True
                if gui_ready and gl_ready:
                    break
            if proc.poll() is not None:
                break
        stayed_alive = proc.poll() is None
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        gui_log = log_file.read_text(encoding="utf-8", errors="replace") if log_file.exists() else ""
        if not (stayed_alive and gui_ready and gl_ready):
            raise RuntimeError(
                f"GUI launch failed (alive={stayed_alive}, gui_ready={gui_ready}, gl_ready={gl_ready})\nLOG:\n{gui_log}"
            )
        gl_line = [ln for ln in gui_log.splitlines() if "OpenGL:" in ln][-1]
        print(f"[SMOKE] Clean-unzip real GUI launch PASSED! {gl_line}")


def main() -> int:
    bundle_dir = run_pyinstaller()
    check_case_collisions(bundle_dir)
    check_dll_integrity(bundle_dir)
    zip_path = package_zip(bundle_dir)
    smoke_test_clean_unzip(zip_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
