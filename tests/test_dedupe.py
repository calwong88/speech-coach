from speech_coach.dedupe import find_repeats


def test_repeats_point_to_the_first_entry() -> None:
    assert find_repeats(["a", "b", "a", "a"]) == {2: 0, 3: 0}


def test_different_recordings_are_all_kept() -> None:
    assert find_repeats(["a", "b", "c"]) == {}


def test_missing_recordings_are_never_called_repeats() -> None:
    # Two missing files look alike (both None), but that doesn't prove they were the same audio.
    assert find_repeats([None, "a", None]) == {}
