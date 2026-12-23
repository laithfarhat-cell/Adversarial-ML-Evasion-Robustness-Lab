"""Build a labelled flow-feature CSV from a PCAP via the shared extractor.

Usage (research only; the PCAP is never stored by the serving layer):
    python -m experiments.build_dataset_from_pcap --pcap sample.pcap \
        --labels five_tuple_labels.csv --out flows.csv

IP addresses are used only to attach labels and are dropped from the output.
Unmatched flows are counted and reported, not guessed.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from features.extraction import (
    PRODUCTION_FEATURES,
    extract_flows_pcap,
    label_by_five_tuple,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcap", required=True)
    parser.add_argument("--labels", required=True, help="Five-tuple label mapping CSV.")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    records = extract_flows_pcap(args.pcap)
    labelled, unlabelled = label_by_five_tuple(records, args.labels)
    out = Path(args.out)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=[*PRODUCTION_FEATURES, "Label"])
        writer.writeheader()
        for record in labelled:
            writer.writerow(
                {name: record[name] for name in PRODUCTION_FEATURES}
                | {"Label": record["label"]}
            )
    print(f"Wrote {len(labelled)} labelled flows to {out}; {unlabelled} unmatched (excluded).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
