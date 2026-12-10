"""The default scorer must match the live feature set.

The relabelling renamed three features (`..._within_35a` to `..._within_3_5a`)
and retrained into `checkpoints/frozen_v2`. The superseded `checkpoints/frozen`
still expects the old names, so resolving it in preference to frozen_v2 makes
the GUI raise KeyError('competing_donors_within_35a') during scoring and render
an empty diagram. Every test in the suite passed while that was true, because
nothing exercised the default checkpoint resolution.
"""

from __future__ import annotations

import pytest
from models.fusion.score_complex import (
    _FROZEN_CKPT_DIR,
    _FROZEN_V2_CKPT_DIR,
    MLScorer,
)
from models.lgbm.features import EXTENDED_FEATURE_NAMES, FEATURE_NAMES


def test_frozen_v2_is_preferred_over_frozen() -> None:
    """Resolution order decides which feature names the scorer demands."""
    if not (_FROZEN_V2_CKPT_DIR / "phase2_lgbm.pkl").is_file():
        pytest.skip("frozen_v2 checkpoints absent")
    scorer = MLScorer.try_default()
    assert scorer is not None
    assert scorer.lgbm is not None
    names = list(scorer.lgbm.feature_names or FEATURE_NAMES)
    # The submission checkpoint adds the two restored angles. The live extractor
    # writes both into every contact row; FEATURE_NAMES stays at 71 so the older
    # frozen checkpoint still lines up.
    unknown = sorted(set(names) - set(EXTENDED_FEATURE_NAMES))
    assert not unknown, f"default scorer wants features the extractor never emits: {unknown}"


def test_renamed_features_use_the_current_spelling() -> None:
    """`3_5a` reads as 3.5 Angstrom; `35a` was the ambiguous older spelling."""
    assert "competing_donors_within_3_5a" in FEATURE_NAMES
    assert "competing_acceptors_within_3_5a" in FEATURE_NAMES
    assert not [n for n in FEATURE_NAMES if n.endswith("within_35a")]


def test_default_resolves_to_the_v2_feature_set() -> None:
    """Behavioural check: the resolved model wants the new spelling, not the old.

    Both checkpoint directories exist on a working tree, so this fails if the
    search order regresses to frozen-first, independently of how that order is
    expressed in the code.
    """
    if not (_FROZEN_V2_CKPT_DIR / "phase2_lgbm.pkl").is_file():
        pytest.skip("frozen_v2 checkpoints absent")
    if not (_FROZEN_CKPT_DIR / "phase2_lgbm.pkl").is_file():
        pytest.skip("superseded frozen checkpoints absent, nothing to mis-resolve")
    scorer = MLScorer.try_default()
    assert scorer is not None and scorer.lgbm is not None
    names = set(scorer.lgbm.feature_names or FEATURE_NAMES)
    assert "competing_donors_within_3_5a" in names
    assert "competing_donors_within_35a" not in names, (
        "resolved the superseded frozen checkpoint, which breaks GUI scoring"
    )
