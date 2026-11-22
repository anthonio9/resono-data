"""Download EGDB from the authors' Google Drive folder.

EGDB (Chen et al., ICASSP 2022) is shared only as a public Drive folder,
linked from https://ss12f32v.github.io/Guitar-Transcription. It has no
archive, checksum or API, so files are fetched one at a time with gdown.
The folder holds:

    audio_DI/        240 clips, {n}.wav   clean hexaphonic pickup, summed, no amp
    audio_label/     240 clips, {n}.midi  six note tracks, one per string
    audio_{tone}/    the same 240 clips re-amped through Guitar Rig 5
                     (Marshall, Ftwin, Mesa: the paper's training tones;
                     JCjazz, Plexi: its held-out test tones)
    RealData/        5 real-world clips with labels, used only in the paper's demo
    README.txt

Only DI and labels are fetched by default (~620 MB). Each amp tone adds
about as much again; pass ``tones`` to get them.

The README gives no licence. Treat EGDB as research-only and do not
redistribute it.
"""
import time
from pathlib import Path

EGDB_DIRNAME = "egdb"
FOLDER_ID = "1h9DrB4dk4QstgjNaHh7lL7IMeKdYw82_"

TONES = ("DI", "Marshall", "Ftwin", "Mesa", "JCjazz", "Plexi")
LABEL_DIR = "audio_label"


def download(
    raw_dir: Path,
    tones: tuple[str, ...] = ("DI",),
    progress: bool = True,
) -> None:
    """Fetch EGDB audio for the given tones, plus labels and the README.

    Files already present at a plausible size are skipped. Drive does not
    publish checksums, so a file counts as "plausible" when it is not empty.
    A broken file is caught at preprocess time, when soundfile or mido fails
    to open it.
    """
    try:
        import gdown
    except ImportError as error:
        raise ImportError(
            "EGDB is hosted on Google Drive; install gdown to fetch it "
            "(pip install 'resono-data[egdb]')"
        ) from error

    unknown = [tone for tone in tones if tone not in TONES]
    if unknown:
        raise ValueError(f"unknown tone(s) {unknown}; choose from {TONES}")

    wanted = {f"audio_{tone}" for tone in tones} | {LABEL_DIR}
    dest = Path(raw_dir) / EGDB_DIRNAME

    listing = gdown.download_folder(id=FOLDER_ID, skip_download=True, quiet=True)
    if not listing:
        raise RuntimeError(f"Drive folder {FOLDER_ID} listed no files")

    todo = [
        entry for entry in listing
        if entry.path == "README.txt" or entry.path.split("/")[0] in wanted
    ]
    missing_dirs = wanted - {entry.path.split("/")[0] for entry in todo}
    if missing_dirs:
        raise RuntimeError(f"Drive folder no longer has {sorted(missing_dirs)}")

    fetched = 0
    for entry in todo:
        target = dest / entry.path
        if target.exists() and target.stat().st_size > 0:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        part.unlink(missing_ok=True)
        _fetch(gdown, entry, part, progress)
        part.replace(target)
        fetched += 1

    print(f"EGDB: {fetched} files fetched, {len(todo) - fetched} already present "
          f"→ {dest}")


# Drive throttles anonymous bulk downloads: after ~50 files in quick
# succession it stops serving the public link ("Cannot retrieve the public
# link ... or have had many accesses") for a while. Backing off and retrying
# rides that out; if it does not, re-running download resumes from the skip.
_BACKOFF_SECONDS = (60, 120, 300, 600, 900)


def _fetch(gdown, entry, part: Path, progress: bool) -> None:
    for attempt, wait in enumerate((*_BACKOFF_SECONDS, None), start=1):
        part.unlink(missing_ok=True)
        try:
            result = gdown.download(
                id=entry.id, output=str(part), quiet=not progress, resume=False
            )
        except Exception as error:
            result = None
            reason = str(error).strip().splitlines()[0] if str(error).strip() else repr(error)
        else:
            reason = "empty response"
        if result is not None and part.exists() and part.stat().st_size > 0:
            return
        part.unlink(missing_ok=True)
        if wait is None:
            break
        print(f"  {entry.path}: attempt {attempt} failed ({reason}); "
              f"Drive is probably rate-limiting, retrying in {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError(
        f"Drive kept refusing {entry.path}. Wait a while and re-run "
        "download, which resumes where it stopped."
    )
