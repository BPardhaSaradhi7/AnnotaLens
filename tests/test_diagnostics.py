from annotalens.diagnostics.disagreement import decompose, image_disagreement_summary
from annotalens.metrics.agreement import compare_pair


def test_decomposition_types(tiny_store):
    f = decompose(compare_pair(tiny_store, "ref", "cand"))
    assert sorted(f.disagreement_type.tolist()) == ["class_label", "extra_annotation", "localization",
                                                    "missing_object"]
    assert f.finding_id.is_unique
    assert f.explanation.str.len().min() > 20 and f.suggested_action.notna().all()
    assert (f.provenance == "includes simulated annotation").all()


def test_multiple_types_per_image(tiny_store):
    s = image_disagreement_summary(decompose(compare_pair(tiny_store, "ref", "cand")))
    row = s.set_index("image_id").loc[1]
    assert row.n_types == 4 and bool(row.multiple_types)
