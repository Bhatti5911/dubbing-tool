"""Minimal stanza stub: argostranslate imports stanza but we use MiniSBD for
sentence splitting, so the real (heavy, torch-based) stanza is not needed."""
import re


class _Sentence:
    def __init__(self, text):
        self.text = text


class _Doc:
    def __init__(self, text):
        parts = re.split(r'(?<=[.!?؟۔])\s+', text.strip())
        self.sentences = [_Sentence(p) for p in parts if p]


class Pipeline:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, text):
        return _Doc(text)


def download(*args, **kwargs):
    pass
