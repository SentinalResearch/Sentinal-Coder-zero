from sentinal.eval.fim import first_line, score_exact_match


def test_first_line_strips_and_cuts():
    assert first_line("    return a + b\n\nprint(1)") == "return a + b"


def test_exact_match_ignores_surrounding_whitespace():
    assert score_exact_match(["  return x\nmore", "return y"], ["return x\n", "return x"]) == [
        True,
        False,
    ]
