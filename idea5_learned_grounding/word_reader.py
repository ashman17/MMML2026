"""Word-only prompts for predicted horizontal centers.

The diagnostic builder reads gold coordinates from a row. This formatter does not.
It accepts a phrase and two predicted x values, and it matches the diagnostic
strings when those values are the gold ones.
"""
import numpy as np

from data import displacement
from reader_diagnostic import REPLY, parse


def stem(phrase):
    return (f"From image 1 to image 2, how did the horizontal screen position of {phrase} "
            'change? A shift of at most 10% of image width counts as roughly unchanged.')


def slot(value):
    if value is None:
        return 'unknown'
    value = float(value)
    if not np.isfinite(value):
        return 'unknown'
    return f'{value:.4f}'


def images_prompt(phrase):
    return f'{stem(phrase)} {REPLY}'


def coordinates_prompt(phrase, x1, x2):
    return (f'{stem(phrase)} Normalized horizontal centers (x increases to the right): '
            f'image 1 {slot(x1)}, image 2 {slot(x2)}. {REPLY}')


def ask_word(reader, paths, phrase, x1=None, x2=None, evidence=False):
    prompt = coordinates_prompt(phrase, x1, x2) if evidence else images_prompt(phrase)
    reply = reader.ask(paths, prompt)
    return reply, parse(reply)


def display_changes_class(src, xy):
    """True when four-decimal prompt values cross the 10% boundary differently."""
    exact = displacement(src, xy)
    if src is None or xy is None or exact is None:
        return False
    shown = displacement([float(f'{src[0]:.4f}'), 0.0], [float(f'{xy[0]:.4f}'), 0.0])
    return shown != exact


def counts_as_error(prediction, label):
    return prediction != label
