"""Annotation-level audit of controlled noise (CPU-only, no model training).

Measures each noisy variant against its clean source with the same consistency
engine used for annotators. This (a) verifies that the noise generator injects what
it claims and (b) gives the annotation-agreement axis against which model metrics
from the GPU runs can later be plotted.
"""

from __future__ import annotations

import pandas as pd

from annotalens.config import AnalysisConfig
from annotalens.data.schemas import AnnotationStore, SourceType
from annotalens.experiments.noise_generator import NoiseSpec, apply_noise
from annotalens.ingestion.coco_loader import merge_stores, store_from_coco, store_to_coco
from annotalens.metrics.agreement import compare_pair, summarize


def audit_noise(store: AnnotationStore, reference_annotator: str, specs: list[NoiseSpec],
                config: AnalysisConfig | None = None) -> pd.DataFrame:
    """Agreement of every noisy variant with the clean reference annotations."""
    clean = store_to_coco(store, annotator_id=reference_annotator)
    for a in clean["annotations"]:
        a.pop("annotator_id", None)
    clean.pop("annotalens", None)
    clean_store = store_from_coco(clean, default_annotator="clean", default_source_type=SourceType.ORIGINAL_REFERENCE)
    rows = []
    for spec in specs:
        noisy, log = apply_noise(clean, spec)
        noisy_store = store_from_coco(noisy, default_annotator="noisy", default_source_type=SourceType.CORRUPTED)
        merged = merge_stores([clean_store, noisy_store], "noise_audit")
        s = summarize(compare_pair(merged, "clean", "noisy", config)).iloc[0].to_dict()
        rows.append({"variant": spec.name, "noise_type": spec.noise_type, "rate": spec.rate,
                     "n_changes": len(log), **s})
    return pd.DataFrame(rows)
