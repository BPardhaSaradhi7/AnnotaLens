"""Structured annotation-quality diagnostic reports (§3.4).

Each report entry has the six required parts – finding, subject (image/object/
annotator/class), supporting metric, observed disagreement, possible interpretation,
recommended action – plus ``trace`` pointing to the underlying records.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from annotalens.data.schemas import AnnotationStore
from annotalens.pipeline import AnalysisResult
from annotalens.utils import finite_or_none

REPORT_COLUMNS = ["section", "finding", "subject", "metric", "observed", "interpretation", "action", "trace"]


def build_report(store: AnnotationStore, res: AnalysisResult, top_images: int = 10) -> pd.DataFrame:
    rows: list[dict] = []
    cfg = res.config

    # Overall
    o = res.overall
    if len(o):
        rows.append({"section": "Overall", "finding": "Dataset-level agreement",
                     "subject": f"{store.info.dataset_name} ({res.mode} mode)",
                     "metric": (f"mean IoU={o.mean_iou:.3f}, class agreement={o.class_agreement:.3f}, "
                                f"missing rate={o.missing_rate:.3f}, extra rate={o.extra_rate:.3f}"),
                     "observed": f"{int(o.n_matched)} matched, {int(o.n_missing)} missing, {int(o.n_extra)} extra",
                     "interpretation": "Descriptive summary across all comparison pairs.",
                     "action": "Use the sections below to locate the sources of disagreement.",
                     "trace": "object table (all rows)"})

    # Review queue
    for r in res.review_queue.head(top_images).itertuples(index=False):
        if r.priority <= 0:
            continue
        rows.append({"section": "Review priority", "finding": f"Review rank {r.rank}",
                     "subject": f"image {r.image_id}", "metric": f"priority={r.priority:.3f}",
                     "observed": r.reason, "interpretation": "Heuristic weighted score; see weights in configuration.",
                     "action": "Prioritise human review of this image.",
                     "trace": f"findings where image_id={r.image_id}"})

    # Class ambiguity
    for r in res.ambiguity[res.ambiguity.ambiguous].itertuples(index=False):
        rows.append({"section": "Class ambiguity", "finding": f"Confusion between {r.class_a} and {r.class_b}",
                     "subject": f"classes {r.class_a} / {r.class_b}",
                     "metric": f"{r.count} confusions ({r.confusion_pct:.1f}%), {r.n_images} images",
                     "observed": f"repeated on images {r.repeated_images[:10]}" if r.repeated_images else
                     "no image confused by more than one pair",
                     "interpretation": r.evidence_provenance, "action": r.recommendation,
                     "trace": f"findings type=class_label, classes {r.class_a}/{r.class_b}"})

    # Annotator profiles
    for r in res.profiles.itertuples(index=False):
        rows.append({"section": "Annotator profile", "finding": f"Behaviour profile of {r.annotator}",
                     "subject": f"annotator {r.annotator}",
                     "metric": (f"mean IoU={finite_or_none(r.mean_iou)}, box size ratio="
                                f"{finite_or_none(r.box_size_ratio)}, missing={finite_or_none(r.missing_rate)}"),
                     "observed": r.evidence,
                     "interpretation": "Descriptive tendencies relative to compared annotations; not a quality grade.",
                     "action": "Discuss tendencies with the annotator alongside example images.",
                     "trace": f"object table rows involving {r.annotator}"})

    # Drift
    if res.temporal_available and not res.drift_tests.empty:
        for r in res.drift_tests[res.drift_tests.significant].itertuples(index=False):
            adj = res.difficulty_changes
            match = adj[(adj.annotator == r.annotator) & (adj.metric == r.metric)] if not adj.empty else adj
            interp = match.interpretation.iloc[0] if len(match) else "No difficulty-adjusted estimate available."
            rows.append({"section": "Temporal drift", "finding": f"{r.metric} changed for {r.annotator}",
                         "subject": f"annotator {r.annotator}, periods {r.early_period}→{r.late_period}",
                         "metric": f"{r.test}, p_adj={r.p_adjusted:.3g}, n={r.n_early}/{r.n_late}",
                         "observed": r.statement, "interpretation": interp,
                         "action": "Review samples from early and late periods side by side before concluding drift.",
                         "trace": f"object table, cand_annotator={r.annotator}, periods {r.early_period},{r.late_period}"})
    elif not res.temporal_available:
        rows.append({"section": "Temporal drift", "finding": "Drift analysis not possible", "subject": "dataset",
                     "metric": "-", "observed": "No timestamps or stages in the data.",
                     "interpretation": "Temporal claims cannot be made.", "action": "Record annotation timestamps.",
                     "trace": "-"})

    for note in res.notes:
        rows.append({"section": "Provenance", "finding": "Data provenance note", "subject": "dataset",
                     "metric": "-", "observed": note, "interpretation": "-", "action": "-", "trace": "dataset manifest"})
    return pd.DataFrame(rows, columns=REPORT_COLUMNS)


def report_markdown(store: AnnotationStore, res: AnalysisResult, report: pd.DataFrame | None = None) -> str:
    rep = report if report is not None else build_report(store, res)
    cfg = res.config
    lines = [f"# AnnotaLens diagnostic report – {store.info.dataset_name}", "",
             f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} · data type: "
             f"**{store.info.data_type.label}** · mode: {res.mode}"
             + (f" (reference: {res.reference_annotator})" if res.reference_annotator else ""), "",
             f"Configuration: match IoU ≥ {cfg.match_iou_threshold}, localization IoU threshold "
             f"{cfg.localization_iou_threshold}, ambiguity margin {cfg.ambiguity_margin}, "
             f"min observations {cfg.min_observations}, α={cfg.significance_level}.", ""]
    for section, g in rep.groupby("section", sort=False):
        lines += [f"## {section}", ""]
        for r in g.itertuples(index=False):
            lines += [f"### {r.finding}", f"- **Subject:** {r.subject}", f"- **Metric:** {r.metric}",
                      f"- **Observed:** {r.observed}", f"- **Interpretation:** {r.interpretation}",
                      f"- **Recommended action:** {r.action}", f"- **Trace:** {r.trace}", ""]
    return "\n".join(lines)
