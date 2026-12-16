"""Build Windows icon and executable version resources from PSAM's Qt artwork."""

from pathlib import Path
import struct
from pclabeler import APP_NAME, APP_VERSION
from pclabeler.diagnostics import prepare_windows_dll_environment


def generate(root):
    prepare_windows_dll_environment()
    from PyQt6.QtCore import QBuffer, QIODevice
    from PyQt6.QtWidgets import QApplication
    from pclabeler.ui.brand import mark_image, SIZES

    app = QApplication.instance() or QApplication([])
    ui = Path(root) / "pclabeler/ui"
    folder = Path(root) / "build"
    folder.mkdir(exist_ok=True)
    offset = 6 + 16 * len(SIZES)
    entries = []
    data = []
    for size in SIZES:
        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        assert mark_image(size).save(buf, "PNG")
        blob = bytes(buf.data())
        data.append(blob)
        entries.append(struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(blob), offset))
        offset += len(blob)
    (ui / "PSAM.ico").write_bytes(struct.pack("<HHH", 0, 1, len(data)) + b"".join(entries + data))
    version = tuple(map(int, APP_VERSION.split("."))) + (0,)
    entries = {
        "FileDescription": "PSAM · 点云标注与分割",
        "ProductName": APP_NAME,
        "InternalName": APP_NAME,
        "OriginalFilename": APP_NAME + ".exe",
        "FileVersion": APP_VERSION,
        "ProductVersion": APP_VERSION,
    }
    strings = ",".join(f"StringStruct({k!r},{v!r})" for k, v in entries.items())
    (folder / "psam_version.txt").write_text(
        f"VSVersionInfo(ffi=FixedFileInfo(filevers={version},prodvers={version},mask=63,flags=0,OS=0x40004,fileType=1,subtype=0,date=(0,0)),kids=[StringFileInfo([StringTable('080404B0',[{strings}])]),VarFileInfo([VarStruct('Translation',[2052,1200])])])",
        encoding="utf8",
    )
    return app


if __name__ == "__main__":
    generate(Path(__file__).resolve().parents[1])
