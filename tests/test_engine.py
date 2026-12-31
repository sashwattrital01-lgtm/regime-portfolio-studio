from decimal import Decimal
from regime_portfolio_studio.engine import compute_weighted_return_bps

def test_weighted_return_bps() -> None:
    bps = compute_weighted_return_bps(
        [Decimal("0.45"), Decimal("0.25"), Decimal("0.15"), Decimal("0.15")],
        [Decimal("0.095"), Decimal("0.048"), Decimal("0.060"), Decimal("0.052")],
        fee_bps=10,
    )
    assert bps == 715
