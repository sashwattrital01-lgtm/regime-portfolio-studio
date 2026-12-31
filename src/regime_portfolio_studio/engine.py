from decimal import Decimal

def compute_weighted_return_bps(
    weights: list[Decimal],
    expected_returns: list[Decimal],
    fee_bps: int = 0,
) -> int:
    if len(weights) != len(expected_returns):
        raise ValueError("weights and expected_returns must have equal length")
    gross = sum((w * r for w, r in zip(weights, expected_returns)), Decimal("0"))
    net = gross - (Decimal(fee_bps) / Decimal("10000"))
    return int((net * Decimal("10000")).quantize(Decimal("1")))
