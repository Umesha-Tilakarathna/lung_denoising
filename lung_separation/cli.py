"""Single-file/batch denoising and plot-free Gini evaluation."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .audio import load_audio, save_audio
from .separation import METHODS, separate
from .gini.evaluation import evaluate


def dataset_rows(root, split=None, manifest=None):
    base = root / split if split else root
    if manifest is not None:
        # Supports the supplied Mondal HLS-320 manifest schema.
        with manifest.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                def resolve(key):
                    path = Path(row[key].replace("\\", "/"))
                    direct = base / path
                    if direct.exists():
                        return direct
                    if path.parts[:2] == ("data", "processed"):
                        return base / Path(*path.parts[3:])
                    return direct
                yield row["heart_class"], str(int(row["pair_number"])).zfill(4), resolve("mixed_hls_path"), resolve("lung_reference_path"), resolve("heart_reference_path")
        return
    for mix in sorted((base / "HLS").glob("*/*.wav")):
        cls = mix.parent.name
        # Both original mix_0001.wav and HLS-320 names end with an index.
        import re
        match = re.search(r"(\d+)$", mix.stem)
        if not match:
            raise ValueError(f"No final numeric index in {mix.name}; use --manifest")
        n = int(match.group(1))
        idx = str(n).zfill(4)
        def reference(source):
            folder = base / f"{source}_clean" / cls
            names = [mix.name.replace("_HLS_", f"_{source}_reference_", 1), mix.name.replace("HLS", f"{source}_reference", 1)] if "HLS" in mix.name else []
            names += [f"{source.lower()}_{n:04d}.wav", f"{source.lower()}_{n:03d}.wav", f"{source.lower()}_{n}.wav"]
            for name in names:
                if (folder / name).is_file():
                    return folder / name
            candidates = [path for path in folder.glob("*.wav") if (m := re.search(r"(\d+)$", path.stem)) and int(m.group(1)) == n]
            if len(candidates) > 1:
                raise ValueError(f"Ambiguous reference for {mix}; use --manifest")
            return candidates[0] if candidates else folder / names[-3]
        yield cls, idx, mix, reference("LS"), reference("HS")


def estimate_paths(root, cls, idx):
    return root / "HS_est" / cls / f"hs_est_{idx}.wav", root / "LS_est" / cls / f"ls_est_{idx}.wav"


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run_batch(args):
    rows = list(dataset_rows(args.dataset, args.split, args.manifest))
    if not rows:
        raise SystemExit("No HLS/<class>/*.wav files found. Check dataset root/split.")
    if args.limit is not None:
        rows = rows[:args.limit]
    out = args.output / args.split if args.split else args.output
    if args.command == "batch" and args.method == "nmf_dl":
        raise SystemExit("NMF–DL inference code is missing; provide external estimates for Gini.")
    if args.command == "gini" and args.method == "nmf_dl" and args.estimates is None:
        raise SystemExit("NMF–DL Gini requires --estimates pointing to precomputed LS_est files.")
    if len({(cls, idx) for cls, idx, *_ in rows}) != len(rows):
        raise SystemExit("Duplicate class/index pairs; check the dataset or manifest.")
    results = []
    for cls, idx, mix, ref_lung, ref_heart in rows:
        row = {"class": cls, "index": idx, "method": args.method, "mixture": str(mix)}
        try:
            x = load_audio(mix)
            if args.command == "gini" and args.estimates is not None:
                _, lp = estimate_paths(args.estimates, cls, idx)
                if not lp.exists():
                    # Original EMD Gini runner used this alternate layout.
                    alternate = args.estimates / cls / f"{cls}_{int(idx):03d}_separated_ls.wav"
                    if alternate.is_file():
                        lp = alternate
                lung = load_audio(lp)
            else:
                heart, lung = separate(x, args.method)
                hp, lp = estimate_paths(out, cls, idx)
                save_audio(hp, heart)
                save_audio(lp, lung)
            row["lung_estimate"] = str(lp)
            if args.command == "gini":
                row.update(evaluate(x, load_audio(ref_lung), load_audio(ref_heart), lung, protocol=args.protocol))
                row["protocol"] = args.protocol
            row["status"] = "ok"
        except Exception as exc:
            row.update(status="error", error=f"{type(exc).__name__}: {exc}")
        results.append(row)
    write_csv(out / f"{args.command}_results.csv", results)
    good = [r for r in results if r["status"] == "ok"]
    summary = {"method": args.method, "total": len(results), "successful": len(good), "failed": len(results) - len(good)}
    if args.command == "gini" and good:
        v = np.array([r["gini_error_reduction"] for r in good])
        summary.update(protocol=args.protocol, mean_error_recovery=float(v.mean()), sample_sd=float(v.std(ddof=1)) if len(v)>1 else None, closer_percent=float(100*np.mean(v>1e-12)), farther_percent=float(100*np.mean(v< -1e-12)))
    (out / f"{args.command}_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if len(good) != len(results):
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    one = sub.add_parser("denoise", help="Separate a single WAV")
    one.add_argument("--method", choices=METHODS, required=True)
    one.add_argument("--input", type=Path, required=True)
    one.add_argument("--output", type=Path, required=True)
    for name in ("batch", "gini"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--method", choices=METHODS, required=True)
        cmd.add_argument("--dataset", type=Path, required=True)
        cmd.add_argument("--manifest", type=Path, help="Optional HLS-320 CSV manifest")
        cmd.add_argument("--split", choices=("train", "val", "test"))
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--limit", type=int)
        if name == "gini":
            cmd.add_argument("--estimates", type=Path, help="Existing output root containing LS_est/<class>/ls_est_*.wav (include split directory if relevant)")
            cmd.add_argument("--protocol", choices=("refined", "mean"), default="refined")
    args = p.parse_args()
    if args.command == "denoise":
        heart, lung = separate(load_audio(args.input), args.method)
        save_audio(args.output / "heart.wav", heart)
        save_audio(args.output / "lung.wav", lung)
    else:
        if args.limit is not None and args.limit < 1:
            p.error("--limit must be positive")
        run_batch(args)


if __name__ == "__main__":
    main()

