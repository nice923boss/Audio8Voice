import fakes  # noqa: F401  (sets sys.path)
import textsplit
from textsplit import split_text, to_model_text


def test_to_model_text_converts_traditional_to_simplified():
    assert to_model_text("會議紀錄，透過網路傳到手機") == "会议纪录，透过网路传到手机"


def test_short_text_is_one_chunk():
    assert split_text("今天天氣很好，我們一起去公園散步吧。") == ["今天天氣很好，我們一起去公園散步吧。"]


def test_sentences_merge_up_to_limit(monkeypatch):
    monkeypatch.setattr(textsplit, "MAX_CHARS", 10)
    assert split_text("你好。我是小明。今天下雨了嗎？") == ["你好。我是小明。", "今天下雨了嗎？"]


def test_long_sentence_splits_at_commas_then_hard_cut(monkeypatch):
    monkeypatch.setattr(textsplit, "MAX_CHARS", 6)
    chunks = split_text("一二三四，五六七八九十一二三。")
    assert all(len(c) <= 6 for c in chunks)
    assert "".join(chunks) == "一二三四，五六七八九十一二三。"


def test_closing_quote_stays_with_its_sentence(monkeypatch):
    monkeypatch.setattr(textsplit, "MAX_CHARS", 8)
    assert split_text("他說：「好啊。」我們走吧！") == ["他說：「好啊。」", "我們走吧！"]


def test_lines_without_punctuation_get_a_full_stop():
    assert split_text("標題\n\n內文第一句") == ["標題。內文第一句。"]


def test_punctuation_only_is_dropped():
    assert split_text("。。！？") == []
    assert split_text("……") == []
