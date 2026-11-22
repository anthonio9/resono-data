"""Train/valid/test split for EGDB.

By default every clip goes to train, as with guitartechs and goat: EGDB is
extra training material, and GuitarSet stays the yardstick.

``official=True`` reproduces the README's clip-wise 9:1 split: clips 216
onward are held out ("216 to 241", but clip 241 does not exist, so it is 25
clips). They go to both valid and test, since 25 clips are too few to split
again. That is enough to compare with the paper, not to tune on.

EGDB has a single guitar and, as far as the paper says, a single player, so
there is no player split to make.
"""
import json
from pathlib import Path

from resono.data.datasets.egdb.preprocess import DATASET_NAME

FIRST_TEST_CLIP = 216


def partition(
    cache_dir: Path,
    partitions_dir: Path,
    name: str = DATASET_NAME,
    official: bool = False,
) -> None:
    """Write {name}.json listing which clips go to which split."""
    root = Path(cache_dir) / name
    stems = sorted(p.name[: -len("-audio.npy")] for p in root.glob("*-audio.npy"))
    if not stems:
        raise FileNotFoundError(f"No preprocessed files found in {root}")

    if official:
        held = [s for s in stems if int(s) >= FIRST_TEST_CLIP]
        rest = [s for s in stems if int(s) < FIRST_TEST_CLIP]
        result = {"train": rest, "valid": held, "test": held}
    else:
        result = {"train": stems, "valid": [], "test": []}

    Path(partitions_dir).mkdir(parents=True, exist_ok=True)
    out = Path(partitions_dir) / f"{name}.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Partition saved → {out}: {len(result['train'])} train / "
          f"{len(result['valid'])} valid / {len(result['test'])} test"
          + ("  (official clip split)" if official else ""))
