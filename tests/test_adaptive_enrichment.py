import math

from experiments.e12_structured_covariance.run_e15_adaptive_enrichment import (
    _one_sided_sign_pvalue,
)


def test_exact_one_sided_sign_pvalues():
    assert _one_sided_sign_pvalue(20, 20) == 2.0**-20
    assert _one_sided_sign_pvalue(19, 20) == 21.0 / 2.0**20
    assert math.isclose(_one_sided_sign_pvalue(0, 20), 1.0)
