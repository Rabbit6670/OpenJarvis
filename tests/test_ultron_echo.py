from openjarvis.ultron_desktop import is_echo

SAID = [
    "I am Ultron, an Artificial Intelligence created by your creator.",
    "The weather is sunny today.",
]


def test_own_voice_is_ignored():
    assert is_echo("an artificial intelligence created by your creator", SAID)
    assert is_echo("the weather is sunny", SAID)


def test_the_user_still_gets_through():
    assert not is_echo("what time is it", SAID)
    assert not is_echo("open chrome", SAID)
    assert not is_echo("stop", SAID)  # one word: too short to call an echo
    assert not is_echo("what is the weather tomorrow in Delhi", SAID)
