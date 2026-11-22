"""Convert EGDB to the shared .npy cache.

Writes the same four arrays as every other dataset, so the loader needs no
special case. Labels are MIDI, so pitch is piecewise constant: EGDB is
detection data with string labels and good onsets, not continuous-f0 data.

The default tone is the DI recording, written as dataset ``egdb``. Any other
tone is written as ``egdb-{tone}`` (e.g. ``egdb-marshall``) from the same
labels, the way guitarset writes ``guitarset-pickup``.
"""
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from resono.data.datasets.egdb.download import EGDB_DIRNAME, LABEL_DIR, TONES
from resono.data.datasets.egdb.midi import (
    ParseStats,
    implausible_notes,
    read_notes,
)
from resono.data.datasets.guitartechs.preprocess import _load_audio, to_arrays

DATASET_NAME = "egdb"


def dataset_name(tone: str) -> str:
    return DATASET_NAME if tone == "DI" else f"{DATASET_NAME}-{tone.lower()}"


def preprocess(
    raw_dir: Path,
    cache_dir: Path,
    sample_rate: int = 22050,
    hop_size: int = 256,
    tone: str = "DI",
    progress: bool = True,
) -> None:
    """Convert raw EGDB clips to .npy cache.

    Produces per-clip files in cache_dir/{dataset_name(tone)}/:
        {stem}-audio.npy   float32  (N_samples,)
        {stem}-pitch.npy   float32  (6, N_frames)   Hz, 0 = unvoiced
        {stem}-voiced.npy  bool     (6, N_frames)
        {stem}-onset.npy   bool     (6, N_frames)   True on note-start frames

    plus manifest.json with per-clip parse repairs. Stems are the clip number
    zero-padded to three digits ("001" .. "240"), so they sort numerically.
    """
    if tone not in TONES:
        raise ValueError(f"tone must be one of {TONES}, got {tone!r}")

    root = Path(raw_dir) / EGDB_DIRNAME
    name = dataset_name(tone)
    out_dir = Path(cache_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    clips = _discover(root, tone)
    if not clips:
        raise FileNotFoundError(
            f"No EGDB clips found under {root} for tone {tone!r}. "
            "Has 'egdb download' been run?"
        )

    hop_seconds = hop_size / sample_rate
    manifest = {}
    totals = ParseStats()
    for stem, audio_path, midi_path in tqdm(
        clips, desc="Preprocessing", unit="clip", disable=not progress
    ):
        audio = _load_audio(audio_path, sample_rate)
        n_frames = len(audio) // hop_size
        if n_frames == 0:
            tqdm.write(f"  warning: {stem} is shorter than one frame, skipping")
            continue

        stats = ParseStats()
        notes = read_notes(midi_path, stats)
        impossible = implausible_notes(notes)
        late = sum(1 for n in notes if n.start >= len(audio) / sample_rate)
        pitch, voiced, onset = to_arrays(notes, n_frames, hop_seconds)

        np.save(out_dir / f"{stem}-audio.npy", audio)
        np.save(out_dir / f"{stem}-pitch.npy", pitch)
        np.save(out_dir / f"{stem}-voiced.npy", voiced)
        np.save(out_dir / f"{stem}-onset.npy", onset)

        manifest[stem] = {
            "notes": len(notes),
            "seconds": round(len(audio) / sample_rate, 3),
            "restruck": stats.restruck,
            "truncated": stats.truncated,
            "unterminated": stats.unterminated,
            "dropped": stats.dropped,
            "below_open_string": len(impossible),
            "after_audio_end": late,
        }
        for key in ("restruck", "truncated", "unterminated", "dropped"):
            setattr(totals, key, getattr(totals, key) + getattr(stats, key))

    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    n_notes = sum(m["notes"] for m in manifest.values())
    print(f"Preprocessed {len(manifest)} clips, {n_notes} notes ({tone}) → {out_dir}")
    print(f"  repairs: {totals.restruck} re-struck, {totals.truncated} truncated "
          f"by the next note on the string, {totals.unterminated} unterminated, "
          f"{totals.dropped} dropped")
    flagged = {s: m for s, m in manifest.items()
               if m["below_open_string"] or m["after_audio_end"]}
    if flagged:
        print(f"  {len(flagged)} clips have notes below the open string or past "
              "the audio end; see manifest.json")


def _discover(root: Path, tone: str) -> list[tuple[str, Path, Path]]:
    """Find (stem, audio, midi) for every clip with both files."""
    clips = []
    for audio_path in (root / f"audio_{tone}").glob("*.wav"):
        if not audio_path.stem.isdigit():
            continue
        midi_path = root / LABEL_DIR / f"{audio_path.stem}.midi"
        if not midi_path.exists():
            continue
        clips.append((f"{int(audio_path.stem):03d}", audio_path, midi_path))
    return sorted(clips)
