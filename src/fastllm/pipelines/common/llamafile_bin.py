"""Locate the llamafile tools (llamafile-convert, llamafile-quantize, ...).

The submissions copied a vendored llamafile release, plus Cosmopolitan
wget/unzip binaries, out of the source tree into /tmp, because the offline
competition machine provided neither. Here the release is installed once with
``scripts/download_llamafile.sh`` into ``LLAMAFILE_HOME`` and added to PATH.
"""

from __future__ import annotations

import os
import shutil

from fastllm.paths import cosmos_home, llamafile_home


class LlamafileNotFound(RuntimeError):
    pass


def ensure_llamafile_on_path() -> None:
    bin_dir = llamafile_home() / "bin"
    extra = [str(bin_dir)]
    cosmos = cosmos_home()
    if cosmos is not None:
        extra.append(str(cosmos))
    path = os.environ.get("PATH", "")
    for d in extra:
        if d not in path.split(os.pathsep):
            path = path + os.pathsep + d
    os.environ["PATH"] = path
    if bin_dir.is_dir():
        for f in bin_dir.iterdir():
            if f.is_file() and not os.access(f, os.X_OK):
                f.chmod(0o755)
    missing = [tool for tool in ("llamafile-convert", "llamafile-quantize") if shutil.which(tool) is None]
    if missing:
        raise LlamafileNotFound(
            f"{', '.join(missing)} not found. Run scripts/download_llamafile.sh "
            f"(installs to {llamafile_home()}) or set LLAMAFILE_HOME."
        )


def ape_command(tool: str, *args) -> list[str]:
    """Command line for a llamafile tool or .llamafile executable.

    These are Actually Portable Executables. Some Linux hosts register a binfmt
    handler (WINE/run-detectors) for their ``MZ`` header, so executing them
    directly fails with "unable to find an interpreter". Running them through
    ``sh`` works everywhere, because an APE file is also a valid shell script.
    """
    path = shutil.which(tool) or tool
    return ["sh", path, *map(str, args)]
