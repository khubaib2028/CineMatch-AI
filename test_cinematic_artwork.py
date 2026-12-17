from cinematic_artwork import build_original_artwork_card


def test_card_is_deterministic_for_same_movie():
    first = build_original_artwork_card(
        "Toy Story 2 (1999)", ["Adventure", "Animation", "Children"], "1999", 1, 0.929
    )
    second = build_original_artwork_card(
        "Toy Story 2 (1999)", ["Adventure", "Animation", "Children"], "1999", 1, 0.929
    )
    assert first == second


def test_different_movies_get_distinct_title_and_style_seed():
    first = build_original_artwork_card("Toy Story 2 (1999)", ["Animation"], "1999")
    second = build_original_artwork_card("Toy Soldiers (1991)", ["Action"], "1991")
    assert first != second
    assert "Toy Story 2" in first
    assert "Toy Soldiers" in second


def test_user_supplied_title_is_html_escaped():
    result = build_original_artwork_card(
        '<img src=x onerror="alert(1)">', ["Drama"], "2020"
    )
    assert "&lt;img" in result
    assert "onerror=&quot;" in result
    assert "<img" not in result


def test_card_labels_itself_as_original_not_official_artwork():
    result = build_original_artwork_card("Example Movie", ["Mystery"], "2025")
    assert "CINEMATCH ORIGINAL" in result
    assert "not official" not in result.lower()


def test_optional_match_score_is_displayed_as_percentage():
    result = build_original_artwork_card("Example Movie", ["Sci-Fi"], "2025", match_score=0.845)
    assert "84.5% MATCH" in result


def test_invalid_match_score_is_omitted():
    result = build_original_artwork_card("Example Movie", ["Sci-Fi"], "2025", match_score=4.2)
    assert "4.2" not in result
    assert "0.0% MATCH" not in result


def test_action_uses_the_selected_navy_cyan_amber_theme():
    result = build_original_artwork_card("Toy Soldiers (1991)", ["Action", "Drama"], "1991")
    assert "#1B3D58" in result or "#214761" in result
    assert "#2B7186" in result or "#55A7B8" in result
    assert "#FFB347" in result
    assert "#7DE1EA" in result
    assert "cm-original-art-action" in result
    assert "⚡" in result


def test_non_action_genre_does_not_get_action_lightning_motif():
    result = build_original_artwork_card("The Wizard (1990)", ["Adventure"], "1990")
    assert "cm-art-motif" not in result
    assert "⚡" not in result
    assert "cm-original-art-action" not in result
