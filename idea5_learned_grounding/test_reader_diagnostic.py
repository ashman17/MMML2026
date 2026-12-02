import json
import tempfile
import unittest
from pathlib import Path

from data import LABELS
from reader_diagnostic import displayed_label, held_out_development, parse, prompts, run, signed_difference


def row(video, frame, obj, label, x1, x2):
    return dict(video=video, frame=f'{frame:05d}', obj=obj, phrase='a gray object', label=label,
                split='dev', first=[x1, 0.7777], last=[x2, 0.8888],
                src=f'{video}-a.jpg', dst=f'{video}-b.jpg')


def pilot_rows():
    rows = []
    for label, x2 in (('left', 0.20), ('roughly unchanged', 0.45), ('right', 0.70)):
        for i in range(8):
            rows.append(row(f'{label}-{i}', i, 1, label, 0.40, x2))
    return rows


class FakeReader:
    def __init__(self, mode):
        self.mode = mode
        self.calls = []

    def ask(self, paths, prompt):
        self.calls.append(prompt)
        if self.mode == 'flat' or 'Normalized horizontal centers' not in prompt:
            return 'right'
        phrase_label = prompt.split('position of ', 1)[1].split(' change', 1)[0]
        return phrase_label if phrase_label in LABELS else 'right'


class DiagnosticTest(unittest.TestCase):
    def test_prompts_keep_threshold_and_drop_letters(self):
        item = row('boat', 53, 1, 'left', 0.40, 0.21)
        text = prompts(item)
        self.assertEqual(signed_difference(item), round(0.21 - 0.40, 10))
        self.assertEqual(displayed_label(signed_difference(item)), 'left')
        for prompt in text.values():
            self.assertIn('at most 10% of image width', prompt)
            self.assertIn('Reply with one of these words only: left, roughly unchanged, right.', prompt)
            self.assertNotIn('A. ', prompt)
            self.assertNotIn('B. ', prompt)
            self.assertNotIn('C. ', prompt)
            self.assertNotIn('0.7777', prompt)
            self.assertNotIn('0.8888', prompt)
        self.assertNotIn('x2-x1', text['images'])
        self.assertNotIn('x2-x1', text['coordinates'])
        self.assertIn('image 1 0.4000, image 2 0.2100', text['coordinates'])
        self.assertIn('x2-x1=-0.1900', text['difference'])
        self.assertEqual(parse('Right.'), 'right')
        self.assertEqual(parse('roughly unchanged'), 'roughly unchanged')
        self.assertEqual(parse('left, not right'), 'invalid')

    def test_flat_reader_does_not_draw_a_second_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'pilot.json').write_text(json.dumps(dict(items=pilot_rows())))
            reader = FakeReader('flat')
            result = run(out, out, 'cpu', reader)
            self.assertEqual(len(reader.calls), 72)
            self.assertNotIn('confirmation', result)
            self.assertFalse(result['fit_authorized'])
            self.assertFalse(result['validation_used'])
            self.assertLess(result['coordinate_gain'], 0.10)

    def test_coordinate_gain_uses_held_out_development_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            first = pilot_rows()
            # Make the named object the gold label so the fake coordinate reader can recover it.
            for item in first:
                item['phrase'] = item['label']
            (out / 'pilot.json').write_text(json.dumps(dict(items=first)))
            fresh = []
            for label, x2 in (('left', 0.20), ('roughly unchanged', 0.45), ('right', 0.70)):
                for i in range(8):
                    item = row(f'fresh-{label}', i, 1, label, 0.40, x2)
                    item['phrase'] = label
                    fresh.append(item)
            leaked = row('val-video', 1, 1, 'left', 0.40, 0.20)
            leaked['split'] = 'val'
            leaked['phrase'] = 'left'
            (out / 'manifest.json').write_text(json.dumps(fresh + [leaked]))
            reader = FakeReader('coordinates')
            result = run(out, out, 'cpu', reader)
            self.assertEqual(len(reader.calls), 144)
            self.assertTrue(result['coordinate_interface_replicated'])
            self.assertFalse(result['fit_authorized'])
            seen = {(r['video'], r['frame'], r['obj']) for r in result['confirmation']['items']}
            self.assertTrue(seen.isdisjoint({(r['video'], r['frame'], r['obj']) for r in first}))
            self.assertNotIn('val-video', {r['video'] for r in result['confirmation']['items']})
            drawn = held_out_development(out, {(r['video'], r['frame'], r['obj']) for r in first})
            self.assertEqual({(r['video'], r['frame'], r['obj']) for r in drawn},
                             {(r['video'], r['frame'], r['obj']) for r in fresh})
