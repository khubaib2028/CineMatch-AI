"""Deterministic, original CSS artwork for CineMatch AI movie cards.

This module creates decorative movie-card visuals locally. It does not fetch,
copy, or imitate official film posters, copyrighted characters, or film stills.
"""

from __future__ import annotations

import hashlib
import html
from typing import Iterable


# Each entry is (dark base, secondary base, glow). Multiple palettes per genre
# keep cards visually distinct even when recommendations share a genre.
GENRE_PALETTES: dict[str, tuple[tuple[str, str, str], ...]] = {
    "Action": (("#1B3D58", "#10263C", "#2B7186"), ("#214761", "#122B43", "#55A7B8")),
    "Adventure": (("#064B5B", "#102446", "#54E0D0"), ("#174B65", "#171E45", "#7BD6FF")),
    "Animation": (("#502B83", "#17204D", "#FF9EE8"), ("#164D65", "#22205B", "#7FF5E5")),
    "Children": (("#075B60", "#173D5E", "#FFE17A"), ("#31517D", "#40245C", "#FFB6CF")),
    "Comedy": (("#743A19", "#3D1D3A", "#FFD16B"), ("#77304A", "#30204D", "#FFAA79")),
    "Crime": (("#303D59", "#101626", "#E46E67"), ("#3E283E", "#131D31", "#D6B16B")),
    "Documentary": (("#31533C", "#142A36", "#B8D58A"),),
    "Drama": (("#672A4C", "#231D3B", "#F5A2B8"), ("#4E344F", "#17243C", "#E7B17D")),
    "Fantasy": (("#40247A", "#101E4A", "#C5A3FF"), ("#174B69", "#20205A", "#83F2E0")),
    "Horror": (("#351B32", "#101622", "#C65B68"), ("#39261F", "#111A29", "#A5A1C9")),
    "Mystery": (("#282B68", "#102A3F", "#7DCBDF"), ("#34305E", "#101B32", "#C3A9ED")),
    "Romance": (("#7A3156", "#33214B", "#FFB0C8"), ("#783A46", "#30204A", "#FFD2A2")),
    "Sci-Fi": (("#06445D", "#111B42", "#55E6FF"), ("#233D77", "#151A3F", "#A8B5FF")),
    "Thriller": (("#283343", "#101725", "#EF795B"), ("#3D263D", "#111B2C", "#D5A36C")),
    "War": (("#4E4430", "#1D2630", "#D3B77C"),),
    "Western": (("#74401F", "#351D25", "#F2BB70"),),
}

DEFAULT_PALETTES = (("#14516A", "#1B2050", "#66DFF0"), ("#45306D", "#172747", "#B5A1FF"))


def _stable_variant(movie_title: str, genre_list: list[str]) -> tuple[int, bytes]:
    seed_text = f"{movie_title}|{'|'.join(genre_list)}".encode("utf-8", errors="replace")
    digest = hashlib.sha256(seed_text).digest()
    return digest[0] % 5, digest


def build_original_artwork_card(
    movie_title: str,
    genres: Iterable[str] | None = None,
    year: str | int | None = None,
    index: int = 1,
    match_score: float | None = None,
) -> str:
    """Return a self-contained HTML card using original CSS-only artwork."""
    title = str(movie_title or "Untitled movie").strip() or "Untitled movie"
    genre_list = [str(value).strip() for value in (genres or []) if str(value).strip()]
    primary_genre = genre_list[0] if genre_list else "CineMatch Original"
    year_text = str(year or "")
    motif, digest = _stable_variant(title, genre_list)
    palettes = GENRE_PALETTES.get(primary_genre, DEFAULT_PALETTES)
    palette = palettes[digest[1] % len(palettes)]
    art_a, art_b, art_glow = palette
    # Tiny deterministic layout differences make same-genre cards distinct too.
    art_angle = 132 + (digest[2] % 58)
    light_x = 48 + (digest[3] % 48)
    light_y = 10 + (digest[4] % 32)
    art_rotate = -24 + (digest[5] % 49)
    art_shift_x = -8 + (digest[6] % 17)
    ring_size = 138 + (digest[7] % 54)

    is_action = primary_genre.casefold() == "action"
    card_class = "cm-original-art cm-original-art-action" if is_action else "cm-original-art"
    safe_title = html.escape(title)
    safe_genre = html.escape(primary_genre)
    safe_year = html.escape(year_text)
    safe_index = max(1, int(index))
    safe_score = ""
    if match_score is not None:
        try:
            numeric_score = float(match_score)
            if 0.0 <= numeric_score <= 1.0:
                safe_score = f" · {numeric_score:.1%} MATCH"
        except (TypeError, ValueError):
            pass

    return f"""\
<div class="{card_class}" style="--art-a:{art_a};--art-b:{art_b};--art-glow:{art_glow};--art-angle:{art_angle}deg;--art-light-x:{light_x}%;--art-light-y:{light_y}%;--art-rotate:{art_rotate}deg;--art-shift-x:{art_shift_x}px;--art-ring-size:{ring_size}px;">
  <div class="cm-art-meta"><span>CINEMATCH ORIGINAL</span><span>{safe_index:02d}</span></div>
  <div class="cm-art-scene cm-art-scene-{motif}">
    <span class="cm-art-shape cm-art-shape-one"></span>
    <span class="cm-art-shape cm-art-shape-two"></span>
    <span class="cm-art-shape cm-art-shape-three"></span>
  </div>
  {('<div class="cm-art-motif" aria-hidden="true" style="position:absolute;z-index:0;top:62px;right:31px;font-size:64px;line-height:1;color:#FFB347;filter:drop-shadow(0 0 12px rgba(255,179,71,.85));transform:rotate(8deg);">⚡</div>') if is_action else ''}
  <div class="cm-art-title-wrap">
    <div class="cm-art-kicker" style="{ 'color:#7DE1EA;' if is_action else '' }">{safe_genre} / ORIGINAL VISUAL</div>
    <div class="cm-art-movie-title">{safe_title}</div>
  </div>
  <div class="cm-art-footer" style="{'color:#B9D8E6;' if is_action else ''}"><span>{safe_year}</span><span>{safe_score.strip(' ·')}</span></div>
</div>"""
