"""Speech-to-text: turn a WAV file into a list of timed words."""
from pathlib import Path

import torch
from crisperwhisper import CrisperWhisperModel
from transformers.utils import logging

from speech_coach.words import Word, split_token

MODEL_NAME = "nyralabs/CrisperWhisper2.0_large"


class Transcriber:
    def __init__(self, model_name: str = MODEL_NAME) -> None:
        logging.set_verbosity_error()  # hide the library's developer messages
        # The faster "ct2" backend is Linux only, so this uses PyTorch.
        self._model = CrisperWhisperModel(model_name, backend="transformers", device="cuda")

    def transcribe(self, wav: Path) -> list[Word]:
        result = self._model.transcribe(wav, language="en", word_timestamps=True)
        torch.cuda.empty_cache()  # give spare GPU memory back, so the coach model has room
        # One token can hold several words (e.g. "um" + "I"), which then share its times.
        return [
            Word(text, token.start, token.end)
            for token in result.words
            for text in split_token(token.word)
        ]


if __name__ == "__main__":
    for word in Transcriber().transcribe(Path("data/smoke_test.wav")):
        print(f"{word.start:6.2f}-{word.end:6.2f}s {word.text!r}")
