"""Resumable, failure-tolerant execution of the O5 experiment grid.

This module is deliberately independent of Ultralytics/torch so that the selection,
resume, failure-handling and aggregation logic can be unit-tested on a CPU laptop. The
Kaggle notebook supplies a ``train_fn`` that performs the real training and evaluation.

Layout of ``results_dir`` (the folder that is zipped and uploaded to the dashboard)::

    experiment_manifest.json, experiment_config.json
    runs/<variant>/seed_<s>/run_status.json       every attempted run (completed / failed / running)
    runs/<variant>/seed_<s>/results_summary.json  only for completed runs (real metrics only)
    runs/<variant>/seed_<s>/results.csv           Ultralytics per-epoch training log
    runs/<variant>/seed_<s>/args.yaml, noise_log.json
    runs_index.csv, comparison.csv, experiment_status.json

Model weights go to a separate ``artifacts_dir`` so the results ZIP stays small.
"""

from __future__ import annotations

import json
import shutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

import yaml

from annotalens.experiments.experiment_config import TEST_DIR_NAME, ExperimentConfig
from annotalens.experiments.result_comparison import METRICS, compare_to_baseline, load_results

NATURE = "controlled simulation of training-label noise (not real annotator behaviour)"
TrainFn = Callable[..., dict]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_dir(results_dir: Path, variant: str, seed: int) -> Path:
    return Path(results_dir) / "runs" / variant / f"seed_{seed}"


def read_status(rdir: Path) -> dict | None:
    p = rdir / "run_status.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def write_status(rdir: Path, **fields) -> dict:
    rdir.mkdir(parents=True, exist_ok=True)
    status = {**(read_status(rdir) or {}), **fields, "updated": _now()}
    (rdir / "run_status.json").write_text(json.dumps(status, indent=2, default=str), encoding="utf-8")
    return status


def is_completed(rdir: Path, config_hash: str | None = None) -> bool:
    st = read_status(rdir)
    if not st or st.get("status") != "completed" or not (rdir / "results_summary.json").exists():
        return False
    return config_hash is None or st.get("config_hash") == config_hash


def plan_runs(cfg: ExperimentConfig, mode: str | list[str], results_dir: Path,
              retry_failed: bool = True) -> list[tuple[str, int]]:
    """(variant, training seed) pairs still to run. Completed runs with the same config hash are skipped."""
    plan = []
    for seed in cfg.train_seeds:
        for v in cfg.select(mode):
            rdir = run_dir(results_dir, v, seed)
            if is_completed(rdir, cfg.config_hash()):
                continue
            st = read_status(rdir)
            if st and st.get("status") == "failed" and not retry_failed:
                continue
            plan.append((v, seed))
    return plan


def import_previous_results(search_roots: list[str | Path], results_dir: Path, cfg: ExperimentConfig,
                            manifest: dict | None = None) -> dict:
    """Copy completed runs from earlier sessions' outputs (e.g. /kaggle/input/<prev-version>).

    Only runs whose ``config_hash`` equals the current configuration are imported, so runs
    with different settings can never be mixed into one comparison. With ``manifest`` the
    run's training/validation label hashes must also equal this session's regenerated data.
    """
    imported, rejected, rejected_data = [], [], []
    expected = {v["name"]: v for v in (manifest or {}).get("variants", [])}
    h = cfg.config_hash()
    results_dir = Path(results_dir)
    for root in search_roots:
        for status_file in sorted(Path(root).rglob("run_status.json")):
            src = status_file.parent
            st = read_status(src)
            if not st or st.get("status") != "completed" or not (src / "results_summary.json").exists():
                continue
            if results_dir.resolve() in src.resolve().parents:
                continue
            key = f"{st['variant']}/seed_{st['seed']}"
            if st.get("config_hash") != h:
                rejected.append(key)
                continue
            if st["variant"] in expected:
                summ = json.loads((src / "results_summary.json").read_text(encoding="utf-8"))
                exp = expected[st["variant"]]
                keys = ("train_label_sha", "val_label_sha", "test_label_sha")
                if tuple(summ.get(k) for k in keys) != tuple(exp.get(k) for k in keys):
                    rejected_data.append(key)
                    continue
            dst = run_dir(results_dir, st["variant"], st["seed"])
            if is_completed(dst, h):
                continue
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            imported.append(key)
    return {"imported": imported, "rejected_config_mismatch": rejected, "rejected_data_mismatch": rejected_data}


def parse_training_log(csv_path: str | Path) -> dict:
    """Training-time *validation* information from an Ultralytics ``results.csv``.

    ``best_epoch`` uses Ultralytics' default fitness 0.1·mAP50 + 0.9·mAP50-95 on the
    validation split. ``val_*`` are validation-split metrics at the final epoch and
    ``val_best_*`` at the best epoch. These are monitoring metrics only – never the
    primary result, which comes from the held-out test set. Epochs are 1-based.
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    if df.empty:
        raise ValueError(f"empty training log {csv_path}")
    fit = 0.1 * df["metrics/mAP50(B)"] + 0.9 * df["metrics/mAP50-95(B)"]
    epoch = df["epoch"] if "epoch" in df else pd.Series(range(1, len(df) + 1))
    b = int(fit.values.argmax())
    cols = {"precision": "metrics/precision(B)", "recall": "metrics/recall(B)", "map50": "metrics/mAP50(B)",
            "map50_95": "metrics/mAP50-95(B)"}
    out = {"best_epoch": int(epoch.iloc[b]), "final_epoch": int(epoch.iloc[-1]),
           "epochs_completed": int(len(df)), "best_fitness": float(fit.max())}
    for k, c in cols.items():
        if c in df:
            out[f"val_{k}"] = float(df[c].iloc[-1])
            out[f"val_best_{k}"] = float(df[c].iloc[b])
    return out


def check_training_yaml(data_yaml: Path, test_files: list[str] | None = None) -> None:
    """Refuse to train on a config that could expose the held-out test set."""
    d = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    if "test" in d:
        raise ValueError(f"{data_yaml}: training config must not contain a 'test' key")
    if TEST_DIR_NAME in str(d.get("path", "")):
        raise ValueError(f"{data_yaml}: training config points at the held-out test directory")
    if test_files:
        root = Path(d["path"])
        leaked = [f for f in test_files for split in ("train", "val") if (root / "images" / split / f).exists()]
        if leaked:
            raise ValueError(f"held-out test images found in training variant: {leaked[:3]}")


def _validate_metrics(m: dict, label: str) -> dict:
    out = {}
    for k in METRICS:
        v = m.get(k)
        if v is None or not isinstance(v, (int, float)) or v != v:
            raise ValueError(f"{label}: metric '{k}' missing or not a number ({v!r}); refusing to record")
        out[k] = float(v)
    return out


def execute_plan(plan: list[tuple[str, int]], cfg: ExperimentConfig, variant_root: Path, results_dir: Path,
                 train_fn: TrainFn, artifacts_dir: Path | None = None, time_budget_s: float | None = None,
                 initial_run_estimate_s: float = 600.0, manifest: dict | None = None,
                 env: dict | None = None, log: Callable[[str], None] = print) -> dict:
    """Run every planned (variant, seed); one failure never stops the others.

    ``train_fn(variant, seed, data_yaml, test_yaml, work_dir)`` trains on ``data_yaml``
    (train + clean val) and evaluates on ``test_yaml`` (held-out clean test). It must return::

        {"metrics": {precision, recall, map50, map50_95},        # TEST set, cfg.eval_weights
         "metrics_alt": {...} | None,                            # TEST set, the other weights
         "results_csv": path, "args_yaml": path | None,
         "weights": {"last": path, "best": path} | None, "train_seconds": float}

    New runs are not started when ``time_budget_s`` would be exceeded (estimated from the
    mean duration of runs completed so far); they remain pending for the next session.
    """
    results_dir, variant_root = Path(results_dir), Path(variant_root)
    t0 = time.perf_counter()
    durations: list[float] = []
    variants = {v["name"]: v for v in (manifest or {}).get("variants", [])}
    test_yaml = variant_root / TEST_DIR_NAME / "data.yaml"
    test_files = (manifest or {}).get("test_files")
    summary = {"completed": [], "failed": [], "skipped_time_budget": []}
    for i, (variant, seed) in enumerate(plan):
        est = (sum(durations) / len(durations)) if durations else initial_run_estimate_s
        elapsed = time.perf_counter() - t0
        if time_budget_s is not None and elapsed + est > time_budget_s:
            summary["skipped_time_budget"] = [f"{v}/seed_{s}" for v, s in plan[i:]]
            log(f"Time budget reached ({elapsed / 60:.1f} min used); {len(plan) - i} run(s) left for the next session.")
            break
        rdir = run_dir(results_dir, variant, seed)
        vmeta = variants.get(variant, {})
        write_status(rdir, run_id=f"{variant}/seed_{seed}", variant=variant, seed=seed, status="running",
                     started=_now(), config_hash=cfg.config_hash(), error=None,
                     attempts=(read_status(rdir) or {}).get("attempts", 0) + 1)
        log(f"[{i + 1}/{len(plan)}] {variant} seed={seed} …")
        r0 = time.perf_counter()
        try:
            data_yaml = variant_root / variant / "data.yaml"
            if not data_yaml.exists():
                raise FileNotFoundError(f"variant dataset missing: {data_yaml}")
            if not test_yaml.exists():
                raise FileNotFoundError(f"held-out test dataset missing: {test_yaml}")
            check_training_yaml(data_yaml, test_files)
            out = train_fn(variant=variant, seed=seed, data_yaml=data_yaml, test_yaml=test_yaml, work_dir=rdir)
            metrics = _validate_metrics(out.get("metrics") or {}, f"{variant}/seed_{seed}")
            alt = out.get("metrics_alt")
            alt = _validate_metrics(alt, "alt") if alt else None
            csv = Path(out["results_csv"])
            shutil.copy2(csv, rdir / "results.csv") if csv.resolve() != (rdir / "results.csv").resolve() else None
            log_info = parse_training_log(rdir / "results.csv")
            if out.get("args_yaml") and Path(out["args_yaml"]).exists():
                shutil.copy2(out["args_yaml"], rdir / "args.yaml")
            noise_log = variant_root / variant / "noise_log.json"
            if noise_log.exists():
                shutil.copy2(noise_log, rdir / "noise_log.json")
            weights_saved = {}
            if artifacts_dir and out.get("weights"):
                adir = Path(artifacts_dir) / variant / f"seed_{seed}"
                adir.mkdir(parents=True, exist_ok=True)
                for k, p in out["weights"].items():
                    if p and Path(p).exists():
                        shutil.copy2(p, adir / f"{k}.pt")
                        weights_saved[k] = str((adir / f"{k}.pt").relative_to(Path(artifacts_dir)))
            alt_name = "best" if cfg.eval_weights == "last" else "last"
            result = {
                "variant": variant, "noise_type": vmeta.get("noise_type"), "rate": vmeta.get("rate", 0.0),
                "noise_seed": vmeta.get("noise_seed"), "seed": seed, "status": "completed", "nature": NATURE,
                **metrics, "metrics_split": "test", "eval_weights": cfg.eval_weights,
                "eval_dataset": TEST_DIR_NAME, f"test_metrics_{alt_name}_weights": alt,
                "metrics_note": (f"Primary metrics: held-out clean TEST set, {cfg.eval_weights}-epoch weights. "
                                 "val_* fields are training-time validation (monitoring) metrics from the "
                                 "Ultralytics log and are not the reported result."),
                "train_seconds": float(out.get("train_seconds", time.perf_counter() - r0)),
                **log_info, "n_label_changes": vmeta.get("n_changes"),
                "train_label_sha": vmeta.get("train_label_sha"), "val_label_sha": vmeta.get("val_label_sha"),
                "test_label_sha": vmeta.get("test_label_sha"),
                "config": cfg.to_dict(), "config_hash": cfg.config_hash(), "environment": env or {},
                "weights": weights_saved, "finished": _now(),
                **(out.get("extra") or {}),
            }
            (rdir / "results_summary.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
            write_status(rdir, status="completed", finished=_now(), train_seconds=result["train_seconds"])
            durations.append(time.perf_counter() - r0)
            summary["completed"].append(f"{variant}/seed_{seed}")
            log(f"    done in {durations[-1] / 60:.1f} min: " + ", ".join(f"{k}={metrics[k]:.4f}" for k in METRICS))
        except Exception as exc:  # keep going; record the failure
            (rdir / "results_summary.json").unlink(missing_ok=True)
            write_status(rdir, status="failed", finished=_now(), error=f"{type(exc).__name__}: {exc}",
                         traceback=traceback.format_exc()[-4000:])
            summary["failed"].append(f"{variant}/seed_{seed}")
            log(f"    FAILED: {type(exc).__name__}: {exc}")
    return summary


def consolidate(results_dir: Path, cfg: ExperimentConfig) -> dict:
    """Write runs_index.csv, comparison.csv and experiment_status.json from what exists on disk."""
    results_dir = Path(results_dir)
    rows = []
    for seed in cfg.train_seeds:
        for v in cfg.select("full"):
            st = read_status(run_dir(results_dir, v, seed)) or {}
            rows.append({"variant": v, "seed": seed, "status": st.get("status", "pending"),
                         "config_hash_matches": st.get("config_hash") in (None, cfg.config_hash()),
                         "attempts": st.get("attempts", 0), "error": st.get("error")})
    index = pd.DataFrame(rows)
    index.to_csv(results_dir / "runs_index.csv", index=False)
    results = load_results(results_dir)
    if not results.empty and "config_hash" in results:
        results = results[results.config_hash == cfg.config_hash()]
    cmp = compare_to_baseline(results)
    if not cmp.empty:
        cmp.to_csv(results_dir / "comparison.csv", index=False)
    counts = index.status.value_counts().to_dict()
    status = {"experiment": cfg.name, "nature": NATURE, "config_hash": cfg.config_hash(),
              "design_runs": int(len(index)), "status_counts": counts,
              "complete": bool(counts.get("completed", 0) == len(index)),
              "baseline_available": bool(not cmp.empty), "updated": _now()}
    (results_dir / "experiment_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status
