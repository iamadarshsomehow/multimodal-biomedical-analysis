"""Other ways to join confidence and quality, and the reference that may learn from damaged data."""
import numpy as np

from warnlight import fusion
from warnlight.scores import QualityScore, auroc_f


def test_mean_rank_and_mean_z_average_the_two_signals():
    clean = np.linspace(0, 1, 101)
    score = fusion.mean_rank(np.array([0.2, 0.8, 0.8]), np.array([0.8, 0.2, 0.9]), clean, clean)
    assert abs(score[0] - score[1]) < 0.01 and score[2] > score[1] + 0.3
    z = fusion.mean_z(np.array([clean.mean() + clean.std()]), np.array([clean.mean() - clean.std()]), clean, clean)
    np.testing.assert_allclose(z, 0, atol=1e-9)


def made_up(rng, n, useful):
    """Two damage kinds move one quality measure. If useful, that same measure decides the mistakes."""
    conditions = ["clean", "a:1", "b:1"]
    quality = rng.normal(size=(3, n, 2))
    quality[1:, :, 0] += rng.uniform(0, 6, (2, n))
    confidence = rng.uniform(0.5, 1, (3, n))
    risk = np.where(quality[..., 0] > 2.5, 0.8, 0.05) if useful else np.full((3, n), 0.3)
    return conditions, confidence, quality, rng.random((3, n)) < risk


def test_reference_uses_quality_when_it_explains_mistakes_and_not_otherwise():
    rng = np.random.default_rng(0)
    for useful in (True, False):
        c, conf_v, qual_v, wrong_v = made_up(rng, 1500, useful)
        _, conf_t, qual_t, wrong_t = made_up(rng, 1500, useful)
        scale = QualityScore(qual_v[0])
        with_q, without_q = (fusion.reference(c, conf_v, q_v, wrong_v, c, conf_t, q_t) for q_v, q_t in ((scale.parts(qual_v), scale.parts(qual_t)), (None, None)))
        gain = auroc_f(with_q.ravel(), wrong_t.ravel()) - auroc_f(without_q.ravel(), wrong_t.ravel())
        assert gain > 0.2 if useful else abs(gain) < 0.03


def test_reference_never_sees_the_damage_kind_it_is_judged_on():
    rng = np.random.default_rng(1)
    c, conf, qual, wrong = made_up(rng, 400, True)
    scale = QualityScore(qual[0])
    before = fusion.reference(c, conf, scale.parts(qual), wrong, c, conf, scale.parts(qual))
    changed = wrong.copy()
    changed[1] = ~changed[1]  # other answers for kind "a" in the learning data
    after = fusion.reference(c, conf, scale.parts(qual), changed, c, conf, scale.parts(qual))
    np.testing.assert_allclose(before[1], after[1])
    assert not np.allclose(before[2], after[2])


def test_reference_copes_with_no_mistakes_at_all():
    c = ["clean", "a:1", "b:1"]
    x = np.random.default_rng(0).uniform(0.5, 1, (3, 50))
    out = fusion.reference(c, x, None, np.zeros((3, 50), bool), c, x, None)
    assert np.isfinite(out).all() and out.shape == (3, 50)
