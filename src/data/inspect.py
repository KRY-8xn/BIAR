"""Inspect LTAFDB dataset records, rhythm labels, and candidate window lengths."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import wfdb
import yaml


def format_duration(num_samples: int, fs: float) -> str:
    seconds = num_samples / fs
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = seconds / 60.0
    return f"{minutes:.2f}m"


def main() -> None:
    cfg_path = Path("configs/data.yaml")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ltafdb_dir = Path(cfg["ltafdb_dir"])
    candidate_lens = [int(x) for x in cfg["candidate_lens"]]
    sampling_rate = float(cfg["sampling_rate"])
    purity_threshold = float(cfg["purity_threshold"])

    hea_files = sorted(ltafdb_dir.glob("*.hea"))
    record_ids = [p.stem for p in hea_files]

    parsed_count = 0
    failed_records: list[tuple[str, str]] = []
    rhythm_minutes: dict[str, float] = defaultdict(float)
    other_aux_counts: dict[str, int] = defaultdict(int)
    unlabeled_minutes = 0.0
    fs_set: set[float] = set()

    window_stats = {
        L: {"eligible": 0, "af": 0, "non_af": 0, "discarded": 0}
        for L in candidate_lens
    }

    for rec_id in record_ids:
        rec_path = str(ltafdb_dir / rec_id)
        try:
            header = wfdb.rdheader(rec_path)
            ann = wfdb.rdann(rec_path, "atr")
        except Exception as exc:
            failed_records.append((rec_id, str(exc)))
            continue

        sig_len = int(header.sig_len)
        fs = float(header.fs)
        fs_set.add(fs)

        # Extract valid rhythm transition annotations (sample index, aux_note)
        rhythm_events: list[tuple[int, str]] = []
        for sample_idx, aux in zip(ann.sample, ann.aux_note):
            note = (aux or "").replace("\x00", "").strip()
            if not note:
                continue
            if note.startswith("("):
                idx = max(0, min(int(sample_idx), sig_len))
                rhythm_events.append((idx, note))
            else:
                other_aux_counts[note] += 1

        # Build sample-level label map: -1=unlabeled, 0=non-AF, 1=AF
        labels = np.full(sig_len, -1, dtype=np.int8)

        if rhythm_events:
            # Leading unlabeled region before first rhythm annotation
            if rhythm_events[0][0] > 0:
                unlabeled_minutes += rhythm_events[0][0] / (fs * 60.0)

            for i, (start, note) in enumerate(rhythm_events):
                end = rhythm_events[i + 1][0] if i + 1 < len(rhythm_events) else sig_len
                if end <= start:
                    continue
                rhythm_minutes[note] += (end - start) / (fs * 60.0)
                labels[start:end] = 1 if note == "(AFIB" else 0
        else:
            unlabeled_minutes += sig_len / (fs * 60.0)

        # Evaluate non-overlapping windows for each candidate length
        for L in candidate_lens:
            n_windows = sig_len // L
            if n_windows == 0:
                continue
            wins = labels[: n_windows * L].reshape(n_windows, L)
            af_frac = (wins == 1).mean(axis=1)
            non_af_frac = (wins == 0).mean(axis=1)

            is_af = af_frac >= purity_threshold
            is_non_af = non_af_frac >= purity_threshold
            af_count = int(is_af.sum())
            non_af_count = int(is_non_af.sum())
            eligible = af_count + non_af_count
            discarded = n_windows - eligible

            stats = window_stats[L]
            stats["af"] += af_count
            stats["non_af"] += non_af_count
            stats["eligible"] += eligible
            stats["discarded"] += discarded

        parsed_count += 1

    lines: list[str] = []
    lines.append("LTAFDB Dataset Inspection Report")
    lines.append("=" * 72)
    lines.append(f"Directory: {ltafdb_dir.as_posix()}")
    lines.append(f"Config sampling_rate: {sampling_rate:g} Hz | Observed header fs: {sorted(fs_set)}")
    lines.append(f"Purity threshold: {purity_threshold:.2f}")
    lines.append(f"Records found (.hea): {len(record_ids)}")
    lines.append(f"Records parsed: {parsed_count}")
    if failed_records:
        lines.append(f"Failed/skipped records ({len(failed_records)}):")
        for rec_id, err in failed_records:
            lines.append(f"  - {rec_id}: {err}")
    else:
        lines.append("Failed/skipped records: 0")

    lines.append("")
    lines.append("Unique aux_note rhythm labels (total minutes):")
    total_labeled_min = sum(rhythm_minutes.values())
    for note, mins in sorted(rhythm_minutes.items(), key=lambda kv: kv[1], reverse=True):
        cls_tag = "AF (1)" if note == "(AFIB" else "non-AF (0)"
        lines.append(f"  {note:<12} {mins:>10.2f} min  [{cls_tag}]")
    lines.append(f"  {'(unlabeled)':<12} {unlabeled_minutes:>10.2f} min  [ignored]")
    lines.append(f"  {'TOTAL':<12} {total_labeled_min + unlabeled_minutes:>10.2f} min")

    if other_aux_counts:
        lines.append("")
        lines.append("Other non-rhythm aux_note tokens observed (count):")
        for note, cnt in sorted(other_aux_counts.items(), key=lambda kv: kv[1], reverse=True):
            lines.append(f"  {note:<12} {cnt}")

    lines.append("")
    lines.append("Candidate Window Length Summary (non-overlapping):")
    header_row = (
        f"{'L':>8} | {'Duration':>8} | {'Eligible':>8} | {'AF':>7} | "
        f"{'Non-AF':>7} | {'AF%':>6} | {'Discarded':>9}"
    )
    sep_row = "-" * len(header_row)
    lines.append(sep_row)
    lines.append(header_row)
    lines.append(sep_row)
    for L in candidate_lens:
        st = window_stats[L]
        dur = format_duration(L, sampling_rate)
        af_pct = (100.0 * st["af"] / st["eligible"]) if st["eligible"] > 0 else 0.0
        lines.append(
            f"{L:>8} | {dur:>8} | {st['eligible']:>8} | {st['af']:>7} | "
            f"{st['non_af']:>7} | {af_pct:>5.1f}% | {st['discarded']:>9}"
        )
    lines.append(sep_row)

    report = "\n".join(lines) + "\n"
    print(report, end="")

    out_path = Path("experiments/results/ltafdb_inspect.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
