"""Exercise transfer including freeze, overlap detection and shared-image grouping."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from experiment import run
from test_experiment import fixture, FixtureGrounder, FixtureReader
from transfer import evaluate


class TransferReader(FixtureReader):
    def ask(self, paths, prompt):
        if not paths:
            assert 'Options' not in prompt
            return 'red square'
        return 'B'


class TransferTest(unittest.TestCase):
    def test_frozen_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            out = root/'run'
            run('audit',root,out,'cpu')
            rows=json.loads((out/'manifest.json').read_text())
            r=next(r for r in rows if r['split']=='train')
            pair=[(root/r[k]).read_bytes() for k in ('src','dst')]
            parquet=root/'fixture.parquet'
            record=dict(images=pair,question='Which way did the red square move? Options: A. up B. down C. left D. right',
                        answer='B',question_type='Motion (Obj.)')
            pq.write_table(pa.Table.from_pylist([dict(record,id=1),dict(record,id=2)]),parquet)
            (out/'validation.json').write_text('{"passed":true}')
            (out/'weights.json').write_text('{"learned":[1,1,0],"independent":[1,1,0]}')
            (out/'revisions.json').write_text('{"CIDAS/clipseg-rd64-refined":"fixture","Qwen/Qwen3-VL-8B-Instruct":"fixture"}')
            with patch('transfer.DATASET_SHA256',hashlib.sha256(parquet.read_bytes()).hexdigest()),patch('transfer.Reader',TransferReader),patch('transfer.Grounder',FixtureGrounder):
                evaluate(parquet,root,out,'cpu')
                result=json.loads((out/'transfer/summary.json').read_text())
                self.assertEqual(result['all']['groups'],1)
                self.assertEqual(result['all']['n'],2)
                self.assertEqual(result['all']['learned'],1)
                self.assertEqual(result['overlap_free']['n'],0)
