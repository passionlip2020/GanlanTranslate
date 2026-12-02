"""Safely rebuild the development EXE while preserving legacy user data."""

import argparse
from pathlib import Path
import subprocess
import sys


PRESERVED_PATHS = tuple(map(Path, (
    "local_asr_models",
    "local_translation_models",
    "local_asr/models/silero_vad",
    "vr_overlay/settings.json",
    "vr_overlay/data/user_lexicon.json",
    "hot_words_private",
)))


def _inside(root, relative):
    path = root / relative
    if path.resolve() != path:
        raise ValueError(f"Refusing redirected build path: {path}")
    return path


def _restore(source, destination):
    if destination.resolve() != destination:
        raise ValueError(f"Refusing redirected restore path: {destination}")
    if source.is_symlink() or getattr(source, "is_junction", lambda: False)():
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.rename(destination)
        return
    if source.is_dir() and destination.is_dir() and not destination.is_symlink():
        for child in source.iterdir():
            _restore(child, destination / child.name)
        source.rmdir()
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.replace(destination)


def build_dev_exe(project: Path, *, dry_run=False, runner=subprocess.run):
    project = project.resolve()
    installer = _inside(project, Path("build_installer"))
    dist = _inside(installer, Path("dist/GanlanTranslate"))
    staging = _inside(installer, Path("_preserved_user_data"))
    work = _inside(installer, Path("work"))
    paths = [(relative, _inside(dist, relative)) for relative in PRESERVED_PATHS]
    # The exclusive staging directory also guards against concurrent rebuilds.
    installer.mkdir(parents=True, exist_ok=True)
    try:
        staging.mkdir()
    except FileExistsError:
        raise RuntimeError(f"Existing preservation directory requires recovery before building: {staging}") from None

    moved = []
    try:
        for relative, source in paths:
            if source.exists():
                backup = staging / relative
                backup.parent.mkdir(parents=True, exist_ok=True)
                source.rename(backup)
                moved.append((relative, backup))
        if not dry_run:
            runner([
                sys.executable, "-m", "PyInstaller", "GanlanTranslate.spec", "--noconfirm",
                "--distpath", str(dist.parent), "--workpath", str(work),
            ], cwd=project, check=True)
    finally:
        errors = []
        for relative, backup in moved:
            try:
                _restore(backup, _inside(dist, relative))
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError(f"User data remains recoverable in {staging}: {', '.join(errors)}")
        for directory in sorted(staging.rglob("*"), key=lambda path: len(path.parts), reverse=True):
            directory.rmdir()
        staging.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Exercise backup and restore without building.")
    build_dev_exe(Path(__file__).resolve().parents[1], dry_run=parser.parse_args().dry_run)
