"""C24: the Flesch-Kincaid grade used for the cost of faithfulness."""

from fcr.eval.readability import fk_grade, sentences, syllables


def test_syllables_and_sentences():
    assert [syllables(w) for w in ("cat", "payment", "application", "the", "income")] == [1, 2, 4, 1, 2]
    assert sentences("One. Two!\n- a bullet line\nThree?") == 4


def test_longer_words_and_sentences_raise_the_grade():
    plain = "We cannot lend to you now. You paid late. You owe a lot."
    dense = ("Your application was declined because the outstanding indebtedness associated with existing credit "
             "facilities, considered together with documented delinquency, materially elevated the estimated risk.")
    assert fk_grade(plain) < 4 < 15 < fk_grade(dense)
    assert fk_grade("") is None
