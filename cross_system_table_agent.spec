# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules


project_root = Path(SPEC).resolve().parent
docs = [
    (str(project_root / "docs" / "AGENT_PROMPTS.md"), "docs"),
    (str(project_root / "docs" / "SANDBOX_SECURITY.md"), "docs"),
]
hiddenimports = (
    collect_submodules("keyring.backends")
    + collect_submodules("pandas.io.excel")
    + [
        "charset_normalizer",
        "openpyxl",
        "openpyxl.cell._writer",
        "xlrd",
        "xlwt",
    ]
)

a = Analysis(
    [str(project_root / "src" / "cross_system_table_agent" / "__main__.py")],
    pathex=[str(project_root / "src")],
    binaries=[],
    datas=docs + collect_data_files("certifi"),
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "notebook", "pytest", "_pytest"],
    noarchive=False,
    optimize=1,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="CrossSystemTableAgent",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    version=str(project_root / "windows_version_info.txt"),
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
