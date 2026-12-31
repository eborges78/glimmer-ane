"""Downloads Muse Glimmer 1.5 30B for the Neural Engine and serves it.

The target's 3-bit GGUF gives the token table, the norms and the heads; eborges78/glimmer-ane gives the layers, as
programs of the Neural Engine, and the DFlash2 draft. An option this command does not know goes to the server.
"""

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from .local import prepare_local_model

ROOT = Path(__file__).resolve().parents[1]
TARGET = "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"
GGUF = "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
VISION = "meta-models/Muse-Glimmer-1.5-30B-GGUF"
PROJECTOR = "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
LAYERS = "eborges78/glimmer-ane"
SERVER = {
    "--model": "local/glimmer-ane",
    "--binary": str(ROOT / "build/splash"),
    "--token-table": "ssd",
    "--default-reasoning-effort": "low",
    "--max-context": "128K",
}


def prepare(directory: Path, images: bool) -> Path:
    """The directory the server loads. The files stay plain ones: the Neural Engine's service opens the programs itself."""
    gguf = hf_hub_download(TARGET, GGUF, local_dir=directory)
    projector = (
        hf_hub_download(VISION, PROJECTOR, local_dir=directory) if images else None
    )
    snapshot_download(
        LAYERS, local_dir=directory, allow_patterns=["neural-layers/*", "draft/*"]
    )
    root = prepare_local_model(
        gguf,
        draft=directory / "draft",
        mmproj=projector,
        language_only=not images,
        models_dir=directory / "prepared",
    )
    layers = root / "neural-layers"
    if not layers.is_symlink():
        layers.symlink_to(directory / "neural-layers")
    return root


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="glimmer-ane", description=__doc__.splitlines()[0], allow_abbrev=False
    )
    parser.add_argument(
        "--models",
        type=Path,
        default=Path("~/Models/glimmer-ane"),
        help="where the files go, 23 GB",
    )
    parser.add_argument(
        "--images", action="store_true", help="read images too: 1.7 GB more to download"
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="download and prepare, without serving",
    )
    args, options = parser.parse_known_args()
    root = prepare(args.models.expanduser().resolve(), args.images)
    if args.prepare_only:
        print(root)
        return
    given = {option.split("=")[0] for option in options}
    # The vision tower takes 1.6 GB while an image is read, and none before the first.
    server = SERVER | {"--max-memory": "17600M" if args.images else "16G"}
    defaults = [
        word
        for name, value in server.items()
        if name not in given
        for word in (name, value)
    ]
    command = [
        sys.executable,
        "-u",
        "-P",
        "-m",
        "server.server",
        str(root),
        *defaults,
        *options,
    ]
    os.execve(sys.executable, command, dict(os.environ, PYTHONPATH=str(ROOT)))


if __name__ == "__main__":
    main()
