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


def llamafile_convert(gguf_file) -> "os.PathLike":
    """Embed a GGUF into a self-contained ``<name>.llamafile`` next to it.

    Same steps as the release's ``llamafile-convert`` script (copy the golden
    ``llamafile`` binary, add a ``.args`` file, ``zipalign -j0``). It is done here
    because that script runs ``zipalign`` directly, which fails on hosts that
    cannot exec APE binaries (see ``ape_command``).
    """
    import subprocess
    from pathlib import Path

    gguf = Path(gguf_file)
    out = gguf.with_suffix(".llamafile")
    golden = shutil.which("llamafile")
    if golden is None:
        raise LlamafileNotFound("llamafile binary not found; run scripts/download_llamafile.sh")
    shutil.copyfile(golden, out)
    args = gguf.parent / ".args"
    args.write_text(f"-m\n{gguf.name}\n...\n")
    try:
        subprocess.run(ape_command("zipalign", "-j0", out.name, gguf.name, ".args"), check=True, cwd=gguf.parent)
    except BaseException:
        out.unlink(missing_ok=True)
        raise
    finally:
        args.unlink(missing_ok=True)
    out.chmod(0o755)
    return out
