"""End-to-end analysis orchestration.

``run_analysis`` executes every analytical module once on an :class:`AnnotationStore`
and returns an :class:`AnalysisResult` bundle. The dashboard, scripts and reports all
consume this bundle, so no calculation is duplicated in UI code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from annotalens.config import AnalysisConfig
from annotalens.data.schemas import AnnotationStore
from annotalens.diagnostics.annotator_profiles import build_profiles
from annotalens.diagnostics.class_ambiguity import ambiguity_report, category_diagnostics
from annotalens.diagnostics.disagreement import decompose, image_disagreement_summary
from annotalens.diagnostics.review_priority import prioritize
from annotalens.drift.difficulty_analysis import difficulty_adjusted_changes, stratum_period_table
from annotalens.drift.temporal_analysis import early_late_tests, has_temporal_data, period_metrics
from annotalens.metrics.agreement import annotator_summary, compare_all, summarize
from annotalens.metrics.classification import confusion_matrix, confused_pairs
from annotalens.metrics.localization import localization_summary


@dataclass
class AnalysisResult:
    config: AnalysisConfig
    mode: str
    reference_annotator: str | None
    objects: pd.DataFrame
    overall: pd.Series
    by_pair: pd.DataFrame
    by_image: pd.DataFrame
    by_category: pd.DataFrame
    by_annotator: pd.DataFrame
    localization_by_pair: pd.DataFrame
    confusion: pd.DataFrame
    confused_pairs: pd.DataFrame
    findings: pd.DataFrame
    image_findings: pd.DataFrame
    profiles: pd.DataFrame
    ambiguity: pd.DataFrame
    category_diagnostics: pd.DataFrame
    review_queue: pd.DataFrame
    temporal_available: bool
    period_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    drift_tests: pd.DataFrame = field(default_factory=pd.DataFrame)
    difficulty_changes: pd.DataFrame = field(default_factory=pd.DataFrame)
    stratum_periods: pd.DataFrame = field(default_factory=pd.DataFrame)
    notes: list[str] = field(default_factory=list)


def default_mode(store: AnnotationStore) -> tuple[str, str | None]:
    """Use reference mode when a 'reference' annotator exists, otherwise pairwise."""
    ids = store.annotator_ids
    for cand in ("reference", "coco_reference"):
        if cand in ids:
            return "reference", cand
    return "pairwise", None


def run_analysis(store: AnnotationStore, config: AnalysisConfig | None = None, mode: str | None = None,
                 reference_annotator: str | None = None) -> AnalysisResult:
    cfg = config or AnalysisConfig()
    if mode is None:
        mode, reference_annotator = default_mode(store)
    if len(store.annotator_ids) < 2:
        raise ValueError("At least two annotators (or a reference plus one annotator) are required "
                         f"for consistency analysis; found {store.annotator_ids}.")
    objects = compare_all(store, cfg, mode=mode, reference_annotator=reference_annotator)
    notes = []
    if store.info.data_type.value in ("simulated", "corrupted") or any(
            not r.annotator_type.is_genuine for r in store.annotators.values()):
        notes.append("This dataset contains SIMULATED or CORRUPTED annotations. Behavioural findings describe "
                     "injected settings and must not be read as genuine human behaviour.")
    n_invalid = int((~store.annotations["valid"].astype(bool)).sum())
    if n_invalid:
        notes.append(f"{n_invalid} invalid annotation(s) excluded from matching; see Dataset Management.")

    findings = decompose(objects, cfg)
    temporal = has_temporal_data(objects) if len(objects) else False
    res = AnalysisResult(
        config=cfg, mode=mode, reference_annotator=reference_annotator, objects=objects,
        overall=summarize(objects).iloc[0] if len(objects) else pd.Series(dtype=float),
        by_pair=summarize(objects, by="pair"),
        by_image=summarize(objects, by="image_id"),
        by_category=summarize(objects[objects.ref_category.notna()], by="ref_category"),
        by_annotator=annotator_summary(objects),
        localization_by_pair=localization_summary(objects, by="pair", config=cfg),
        confusion=confusion_matrix(objects, sorted(store.categories.values())),
        confused_pairs=confused_pairs(objects),
        findings=findings,
        image_findings=image_disagreement_summary(findings),
        profiles=build_profiles(objects, cfg, reference_annotator if mode == "reference" else None),
        ambiguity=ambiguity_report(objects, cfg),
        category_diagnostics=category_diagnostics(objects),
        review_queue=prioritize(objects, cfg),
        temporal_available=temporal,
        notes=notes,
    )
    if temporal:
        res.period_metrics = period_metrics(objects, cfg)
        res.drift_tests = early_late_tests(objects, cfg)
        res.difficulty_changes = difficulty_adjusted_changes(objects, cfg)
        res.stratum_periods = stratum_period_table(objects, cfg)
    else:
        notes.append("No timestamps or stages available: temporal drift analysis not performed.")
    return res
