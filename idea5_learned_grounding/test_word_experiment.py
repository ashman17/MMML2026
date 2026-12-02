import inspect
import json
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import torch

from data import LABELS, displacement, manifest
from experiment import run
from reader_diagnostic import prompts
from test_experiment import fixture
from word_experiment import QWEN_REVISION, code_hashes, fit_heads, smoke, validate, verify
from word_reader import (coordinates_prompt, counts_as_error, display_changes_class, images_prompt,
                         parse, slot)


class OffsetGrounder:
    def encode(self, path, phrase):
        logits = torch.full((16, 16), -5.)
        logits[:, :4] = 5.
        return logits, torch.ones(3, 16, 16)


class RecordingReader:
    def __init__(self):
        self.prompts = []

    def ask(self, paths, prompt):
        self.prompts.append(prompt)
        return 'purple' if len(self.prompts) == 1 else 'right'


def diagnostic_sample(frame):
    rows = []
    index = 0
    for label in LABELS:
        for i in range(8):
            image = label if label == 'right' or (label == 'roughly unchanged' and i == 0) else 'right'
            coordinate = label if label != 'roughly unchanged' else 'left'
            rows.append(dict(video=f'v{index % 10}', frame=frame, obj=index + 1, phrase='a gray object',
                             label=label, split='dev', images=dict(pred=image, reply=image),
                             coordinates=dict(pred=coordinate, reply=coordinate)))
            index += 1
    return rows


def history_directory(root):
    from word_experiment import balanced_word
    primary, confirmation = diagnostic_sample('00010'), diagnostic_sample('00020')
    def block(rows):
        gain = balanced_word(rows, 'coordinates') - balanced_word(rows, 'images')
        return dict(items=rows, paired=dict(coordinates_minus_images=dict(balanced=gain)))
    letter = []
    for i in range(24):
        label = LABELS[i % 3]
        prediction = label if i < 11 else ('left' if label != 'left' else 'right')
        letter.append(dict(video='p', frame=f'{i:05d}', obj=1, label=label, raw=prediction, oracle=prediction))
    manifest_rows = [dict(split=split, video=f'{split}-{i}', frame='00001', obj=1, label='left')
                     for split, count in (('train', 847), ('dev', 240), ('val', 482)) for i in range(count)]
    (root / 'audit.json').write_text(json.dumps(dict(rows=dict(train=847, dev=240, val=482), passed=True)))
    (root / 'manifest.json').write_text(json.dumps(manifest_rows))
    (root / 'pilot.json').write_text(json.dumps(dict(passed=False, items=letter)))
    (root / 'revisions.json').write_text(json.dumps({'Qwen/Qwen3-VL-8B-Instruct': QWEN_REVISION}))
    (root / 'reader_diagnostic.json').write_text(json.dumps(dict(
        revision=QWEN_REVISION, fit_authorized=False, primary=block(primary), confirmation=block(confirmation))))


class WordProtocolTest(unittest.TestCase):
    def test_prompts_match_the_diagnostic_and_ignore_gold(self):
        row = dict(phrase='a gray koala', first=[0.2500, 0.7777], last=[0.8100, 0.8888], split='dev')
        self.assertEqual(images_prompt(row['phrase']), prompts(row)['images'])
        self.assertEqual(coordinates_prompt(row['phrase'], row['first'][0], row['last'][0]), prompts(row)['coordinates'])
        self.assertEqual(list(inspect.signature(coordinates_prompt).parameters), ['phrase', 'x1', 'x2'])
        predicted = coordinates_prompt(row['phrase'], 0.5555, 0.6666)
        self.assertIn('image 1 0.5555, image 2 0.6666', predicted)
        for hidden in ('0.2500', '0.8100', '0.7777', '0.8888', 'x2-x1', 'A. ', 'B. ', 'C. '):
            self.assertNotIn(hidden, predicted)
        self.assertIn('image 1 unknown, image 2 0.2000', coordinates_prompt(row['phrase'], None, 0.2))
        self.assertEqual(slot(float('nan')), 'unknown')

    def test_threshold_boundaries_and_missing_mask(self):
        from grounding import prediction
        self.assertEqual(displacement([0, 0], [0.0999999999, 0]), 'roughly unchanged')
        self.assertEqual(displacement([0, 0], [0.1, 0]), 'roughly unchanged')
        self.assertEqual(displacement([0, 0], [0.1000000001, 0]), 'right')
        self.assertEqual(displacement([0, 0], [-0.0999999999, 0]), 'roughly unchanged')
        self.assertEqual(displacement([0, 0], [-0.1, 0]), 'roughly unchanged')
        self.assertEqual(displacement([0, 0], [-0.1000000001, 0]), 'left')
        self.assertTrue(display_changes_class([0, 0], [0.1000000001, 0]))
        mask, center = prediction(torch.full((2, 4, 4), -10.), [1., 0., 0.], (8, 8))
        self.assertIsNone(center)
        self.assertEqual(mask.shape, (8, 8))
        self.assertTrue(counts_as_error(parse('sideways'), 'left'))
        self.assertEqual(parse('sideways'), 'invalid')
        retained = [dict(label='left', pred='invalid'), dict(label='right', pred='right')]
        self.assertEqual(len(retained), 2)
        self.assertEqual(sum(counts_as_error(row['pred'], row['label']) for row in retained), 1)

    def test_failed_pilot_stops_historical_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            out = root / 'run'
            self.assertTrue(run('audit', root, out, 'cpu')['passed'])
            (out / 'pilot.json').write_text(json.dumps(dict(passed=False, raw=.4, oracle=.4, items=[])))
            with self.assertRaises(ValueError) as caught:
                run('fit', root, out, 'cpu')
            self.assertIn('Oracle pilot failed', str(caught.exception))
            self.assertFalse(json.loads((out / 'pilot.json').read_text())['passed'])

    def test_verify_recomputes_without_rewriting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history_directory(root)
            before = {path.name: path.read_bytes() for path in root.iterdir()}
            checked = verify(root)
            after = {path.name: path.read_bytes() for path in root.iterdir()}
            self.assertEqual(before, after)
            self.assertFalse(json.loads((root / 'reader_diagnostic.json').read_text())['fit_authorized'])
            self.assertIn('pilot.json', checked['parent'])
            text = (root / 'reader_diagnostic.json').read_text().replace('"fit_authorized": false', '"fit_authorized": true')
            (root / 'reader_diagnostic.json').write_text(text)
            with self.assertRaises(ValueError):
                verify(root)

    def test_validation_prompts_use_predicted_centers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            out = root / 'word'
            out.mkdir()
            rows = manifest(root)
            (out / 'manifest.json').write_text(json.dumps(rows))
            (out / 'protocol.json').write_text(json.dumps(dict(
                parent={}, code_hashes=code_hashes(), qwen_revision=QWEN_REVISION, clipseg_revision='fixture')))
            reader = RecordingReader()
            ground = OffsetGrounder()
            estimate = smoke(root, out, ground, reader)
            self.assertLess(estimate['gpu_hours'], 4)
            weights = fit_heads(root, out, ground, expect_train=None)
            self.assertEqual(weights['fixed'], [1.0, 1.0, 0.0])
            self.assertTrue(weights['finite'])
            reader.prompts.clear()
            result = validate(root, out, ground, reader, weights, time.monotonic() + 60, lambda: None)
            self.assertEqual(result['n'], result['expected_primary'])
            self.assertTrue(result['complete'])
            self.assertGreaterEqual(result['invalid']['raw'], 1)
            self.assertFalse(result['mmsi_opened'])
            saved = json.loads((out / 'predictions.json').read_text())
            predicted = set()
            gold = set()
            for row in saved:
                gold.add(f"{row['first'][0]:.4f}")
                gold.add(f"{row['last'][0]:.4f}")
                gold.add(f"{row['first'][1]:.4f}")
                gold.add(f"{row['last'][1]:.4f}")
                for arm in ('learned', 'independent', 'fixed'):
                    center = row[f'predicted_center_{arm}']
                    predicted.add(None if row['src_center'] is None else f"{row['src_center'][0]:.4f}")
                    predicted.add(None if center is None else f'{center[0]:.4f}')
            predicted.discard(None)
            self.assertTrue(gold - predicted)
            evidence = [prompt for prompt in reader.prompts if 'Normalized horizontal centers' in prompt]
            self.assertTrue(evidence)
            for prompt in reader.prompts:
                self.assertNotIn('x2-x1', prompt)
                self.assertNotIn('A. ', prompt)
                self.assertNotIn('B. ', prompt)
                self.assertNotIn('C. ', prompt)
                for value in gold - predicted:
                    self.assertNotIn(value, prompt)
            for prompt in evidence:
                self.assertIn('image 1 ', prompt)
                self.assertTrue(any(value in prompt for value in predicted))
