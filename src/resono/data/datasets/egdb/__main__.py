"""CLI for the EGDB pipeline.

Usage:
    python -m resono.data.datasets.egdb download   [--raw-dir DIR] [--tones T [T ...]]
                                                   [--no-progress-bar]
    python -m resono.data.datasets.egdb preprocess [--raw-dir DIR] [--cache-dir DIR]
                                                   [--sample-rate SR] [--hop-size H]
                                                   [--tone T] [--no-progress-bar]
    python -m resono.data.datasets.egdb partition  [--cache-dir DIR] [--partitions-dir DIR]
                                                   [--tone T] [--official]

Electric guitar, 240 clips (~2 h), with labels per string from a hexaphonic
pickup. The DI tone is written as dataset 'egdb', others as 'egdb-{tone}'.
"""
import argparse
from pathlib import Path

from resono.data.datasets.egdb.download import TONES, download
from resono.data.datasets.egdb.partition import partition
from resono.data.datasets.egdb.preprocess import dataset_name, preprocess


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m resono.data.datasets.egdb",
        description="EGDB data pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download", help="Download from Google Drive")
    dl.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    dl.add_argument("--tones", nargs="+", default=["DI"], choices=TONES,
                    help="Audio versions to fetch (default DI, ~620 MB each)")
    dl.add_argument("--no-progress-bar", dest="progress",
                    action="store_false", default=True)

    pp = sub.add_parser("preprocess", help="Convert raw files to .npy cache")
    pp.add_argument("--raw-dir",     type=Path, default=Path("data/raw"))
    pp.add_argument("--cache-dir",   type=Path, default=Path("data/cache"))
    pp.add_argument("--sample-rate", type=int,  default=22050)
    pp.add_argument("--hop-size",    type=int,  default=256)
    pp.add_argument("--tone", choices=TONES, default="DI")
    pp.add_argument("--no-progress-bar", dest="progress",
                    action="store_false", default=True)

    pt = sub.add_parser("partition", help="Write the train/valid/test split")
    pt.add_argument("--cache-dir",      type=Path, default=Path("data/cache"))
    pt.add_argument("--partitions-dir", type=Path, default=Path("data/partitions"))
    pt.add_argument("--tone", choices=TONES, default="DI")
    pt.add_argument("--official", action="store_true",
                    help="Hold out clips 216-240 as valid+test (README split); "
                         "default puts everything in train")

    args = parser.parse_args()

    if args.command == "download":
        download(args.raw_dir, tones=tuple(args.tones), progress=args.progress)
    elif args.command == "preprocess":
        preprocess(args.raw_dir, args.cache_dir,
                   sample_rate=args.sample_rate, hop_size=args.hop_size,
                   tone=args.tone, progress=args.progress)
    elif args.command == "partition":
        partition(args.cache_dir, args.partitions_dir,
                  name=dataset_name(args.tone), official=args.official)


if __name__ == "__main__":
    main()
