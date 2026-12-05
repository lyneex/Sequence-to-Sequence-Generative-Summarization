"""Source-attribution helpers.

For neural backends we aggregate decoder cross-attention over generated steps,
layers and heads.  For the extractive/demo backends we expose a transparent
lexical-salience map so the UI still has something meaningful to show.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from typing import Any

from backend.app.schemas.summarization import AttentionReport, AttentionToken
from backend.app.services.stopwords import stopwords
from backend.app.services.text_utils import words

_CONTROL_TOKEN_RE = re.compile(r"^<[^>]+>$")


def lexical_attention(text: str, language: str = "en", top_k: int = 60) -> AttentionReport:
    tokens = words(text)
    if not tokens:
        return AttentionReport(available=False, method="lexical-salience", note="Empty source.")
    stops = stopwords(language)
    content = [token.lower() for token in tokens if token.lower() not in stops and len(token) >= 2]
    frequencies = Counter(content)
    max_frequency = max(frequencies.values(), default=1)
    scored: list[AttentionToken] = []
    for index, token in enumerate(tokens):
        lowered = token.lower()
        weight = frequencies.get(lowered, 0) / max_frequency
        if any(char.isdigit() for char in token):
            weight += 0.25
        if len(token) >= 6:
            weight += 0.08
        if index == 0:
            weight += 0.1
        scored.append(AttentionToken(token=token, weight=round(min(weight, 1.0), 4), index=index))
    selected = sorted(scored, key=lambda item: item.weight, reverse=True)[:top_k]
    selected.sort(key=lambda item: item.index)
    top_spans = _top_spans(scored)
    return AttentionReport(
        available=True,
        method="lexical-salience",
        tokens=selected,
        top_spans=top_spans,
        note="Lexical frequency/position salience (no neural attention for this backend).",
    )


def aggregate_cross_attention(
    cross_attentions: Iterable[Any],
    source_tokens: list[str],
    *,
    top_k: int = 80,
) -> AttentionReport:
    """Aggregate ``generate(output_attentions=True)`` cross-attention tensors.

    ``cross_attentions`` is a tuple (one entry per generated step) of tuples
    (one per decoder layer) of tensors shaped ``[batch, heads, tgt_len, src_len]``.
    """
    try:

        steps = list(cross_attentions)
        if not steps:
            raise ValueError("no cross-attention tensors")
        # Last few steps are least affected by the start token; cap memory use.
        accumulated = None
        for step in steps[- min(8, len(steps)) :]:
            for layer in step:
                if layer is None:
                    continue
                # [B, H, T, S] -> [B, S]
                layer_mean = layer.float().mean(dim=1).mean(dim=1)
                if accumulated is None:
                    accumulated = layer_mean
                else:
                    accumulated = accumulated + layer_mean
        if accumulated is None:
            raise ValueError("empty attention tensors")
        weights = accumulated[0].detach().cpu()
        total = float(weights.sum())
        if total <= 0:
            raise ValueError("zero attention mass")
        weights = (weights / total).tolist()
    except Exception as exc:
        return AttentionReport(
            available=False,
            method="decoder-cross-attention",
            note=f"Cross-attention extraction failed: {type(exc).__name__}: {exc}",
        )

    length = min(len(weights), len(source_tokens))
    # Language tags and EOS/pad tokens carry no lexical content, yet they often
    # absorb a large share of the cross-attention mass. Drop them and renormalise
    # over the real source tokens so the attribution view is meaningful.
    kept = [
        index
        for index in range(length)
        if not _CONTROL_TOKEN_RE.match(source_tokens[index].strip())
    ]
    if not kept:
        return AttentionReport(
            available=False,
            method="decoder-cross-attention",
            note="No non-special source tokens were attended.",
        )
    kept_mass = sum(float(weights[index]) for index in kept) or 1.0
    scored = [
        AttentionToken(
            token=_display_token(source_tokens[index]),
            weight=round(float(weights[index]) / kept_mass, 4),
            index=index,
        )
        for index in kept
    ]
    scored = [item for item in scored if item.token.strip()]
    if not scored:
        return AttentionReport(
            available=False,
            method="decoder-cross-attention",
            note="No non-special source tokens were attended.",
        )
    max_weight = max(item.weight for item in scored) or 1.0
    for item in scored:
        item.weight = round(item.weight / max_weight, 4)
    selected = sorted(scored, key=lambda item: item.weight, reverse=True)[:top_k]
    selected.sort(key=lambda item: item.index)
    return AttentionReport(
        available=True,
        method="decoder-cross-attention",
        tokens=selected,
        top_spans=_top_spans(scored),
        note=(
            "Mean decoder cross-attention over the last generated steps, all layers and heads. "
            "Attention is an attribution signal, not a causal explanation."
        ),
    )


def _display_token(token: str) -> str:
    token = token.replace("▁", " ")
    token = token.replace("</s>", "").replace("<s>", "").replace("<pad>", "")
    return token


def _top_spans(tokens: list[AttentionToken], threshold: float = 0.55, limit: int = 5) -> list[str]:
    spans: list[str] = []
    current: list[str] = []
    for item in tokens:
        if item.weight >= threshold and item.token.strip():
            current.append(item.token)
        elif current:
            spans.append(" ".join(current))
            current = []
    if current:
        spans.append(" ".join(current))
    spans = [span for span in spans if len(span) > 3]
    if not spans:
        top = sorted(tokens, key=lambda item: item.weight, reverse=True)[:3]
        spans = [" ".join(item.token for item in top if item.token.strip())]
    return [span[:160] for span in spans[:limit] if span.strip()]
