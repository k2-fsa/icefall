from icefall.byte_utils import BPE_UNK, byte_decode, byte_encode, smart_byte_decode


def test_unmapped_symbol_triggers_recovery():
    # A custom SentencePiece unknown surface may not be in the byte alphabet.
    encoded = byte_encode("你") + "\ufffd" + byte_encode("好!")
    assert byte_decode(encoded) == ""
    assert smart_byte_decode(encoded) == "你好!"


def test_unmapped_symbol_next_to_incomplete_utf8():
    encoded = byte_encode("a你")[:-1] + "\ufffd" + byte_encode("b")
    assert smart_byte_decode(encoded) == "ab"


def test_default_unknown_surface_is_still_a_space():
    encoded = byte_encode("你") + BPE_UNK + byte_encode("好")
    assert smart_byte_decode(encoded) == "你 好"


def test_unknown_symbol_cannot_join_fragments_of_one_character():
    char = byte_encode("🙂")
    for split in range(1, len(char)):
        encoded = char[:split] + "\ufffd" + char[split:]
        assert smart_byte_decode(byte_encode("a") + encoded + byte_encode("b")) == "ab"


def test_recover_valid_characters_around_multiple_damaged_sequences():
    encoded = byte_encode("你")[:-1] + byte_encode("🙂") + byte_encode("好")[1:]
    assert smart_byte_decode(encoded) == "🙂"
