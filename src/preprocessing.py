"""Shared text preparation for the notebook and inference."""

import json
import re
import unicodedata
from pathlib import Path

import keras
import numpy as np


LABEL_NAMES = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    text = re.sub(r"\b(?:can't|cant|cannot)\b", "can not", text)
    text = re.sub(r"\b(?:won't|wont)\b", "will not", text)
    text = re.sub(r"\b(don|doesn|didn|isn|aren|wasn|weren|haven|hasn|hadn|couldn|wouldn|shouldn|mustn)'?t\b",
                  lambda match: match[1][:-1] + " not", text)
    text = text.replace("'", "")
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(text.split())


def encode_texts(texts, tokenizer):
    texts = [normalize_text(text) for text in texts]
    return tokenizer(np.asarray(texts, dtype=str)).numpy().astype("int32")


def save_preprocessing(tokenizer, parameters, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer_data = {
        "config": tokenizer.get_config(),
        "vocabulary": tokenizer.get_vocabulary(),
    }
    (directory / "tokenizer.json").write_text(
        json.dumps(tokenizer_data, indent=2), encoding="utf-8"
    )
    (directory / "preprocessing.json").write_text(
        json.dumps(parameters, indent=2), encoding="utf-8"
    )


def load_preprocessing(directory):
    directory = Path(directory)
    saved = json.loads((directory / "tokenizer.json").read_text(encoding="utf-8"))
    tokenizer = keras.layers.TextVectorization.from_config(saved["config"])
    tokenizer.set_vocabulary(saved["vocabulary"])
    parameters = json.loads(
        (directory / "preprocessing.json").read_text(encoding="utf-8")
    )
    parameters["class_weight"] = {
        int(label): weight for label, weight in parameters["class_weight"].items()
    }
    return tokenizer, parameters
