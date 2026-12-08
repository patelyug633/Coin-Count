"""Adapter between the Streamlit UI and the coin counting pipeline."""

from __future__ import annotations

from typing import Any

import streamlit as st


@st.cache_resource
def get_pipeline() -> Any:
    """Load the model once and reuse it across Streamlit reruns."""
    # Import lazily so the UI can still start and show a useful scan-time error
    # if model dependencies or the trained checkpoint have not been installed.
    from src.CoinPipeline import CoinCountingPipeline

    return CoinCountingPipeline()


def process_coins(image: bytes) -> dict[str, Any]:
    """Run a JPEG upload through the real model and adapt its result for the UI."""
    result = get_pipeline().predict(image)
    coins_detected = len(result.coins)
    unknown_count = result.unknown_count
    denomination_totals_cents: dict[str, int] = {}
    for coin in result.coins:
        if coin.value_cents is not None:
            denomination_totals_cents[coin.denomination] = (
                denomination_totals_cents.get(coin.denomination, 0) + coin.value_cents
            )
    summary_text = f"Detected {coins_detected} coins"
    if unknown_count:
        summary_text += (
            f"; {unknown_count} classified as Unknown and excluded from the total"
        )

    return {
        "summary_text": summary_text,
        "total_cost": result.total_usd,
        "coins_detected": coins_detected,
        "unknown_count": unknown_count,
        "denomination_counts": result.denomination_counts,
        "denomination_totals_cents": denomination_totals_cents,
        "annotated_image": result.annotated_image,
    }
