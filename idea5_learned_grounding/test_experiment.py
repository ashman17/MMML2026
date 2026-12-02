import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from data import center, displacement, LABELS, audit, manifest
from experiment import run
from grounding import features, prototype


class FixtureGrounder:
    def __init__(self,*args):
        pass

    def encode(self,path,phrase):
        with Image.open(path) as im:
            pixels = np.array(im.convert("RGB"))
        channel = int("green" in phrase)
        logits = torch.tensor(pixels[:,:,channel].copy(),dtype=torch.float32)/16-5
        return logits, torch.tensor(pixels.copy()).float().permute(2,0,1)


class FixtureReader:
    def __init__(self,*args):
        pass

    def answer(self,root,row,evidence):
        return displacement(*evidence) if evidence else LABELS[1]


def fixture(root):
    splits = root/'DAVIS/ImageSets/2017'
    splits.mkdir(parents=True)
    lines = []
    for name,n in [('train',12),('val',20)]:
        videos = [f'{name}-{i}' for i in range(n)]
        (splits/f'{name}.txt').write_text('\n'.join(videos))
        for v in videos:
            lines.extend([f'{v} 1 "red square"',f'{v} 2 "green square"'])
            for idx, shifts in enumerate([(0,0),(0,0),(-4,4),(4,-4)]):
                mask = np.zeros((16,16),np.uint8)
                for o,s in enumerate(shifts):
                    mask[o*8:o*8+6,6+s:10+s]=o+1
                rgb=np.stack([mask==1,mask==2,mask==3],-1).astype(np.uint8)*255
                for directory,ext,array in [('Annotations','png',mask),('JPEGImages','jpg',rgb)]:
                    path=root/'DAVIS'/directory/'480p'/v/f'{idx:05d}.{ext}'
                    path.parent.mkdir(parents=True,exist_ok=True)
                    Image.fromarray(array).save(path)
    for i in (1,2):
        (root/f'Davis17_annot{i}.txt').write_text('\n'.join(lines))


class PipelineTest(unittest.TestCase):
    def test_boundaries_and_binding(self):
        self.assertIsNone(center(np.zeros((3,3))))
        self.assertEqual(displacement([.4,0],[.5,0]),LABELS[1])
        f=torch.eye(2).reshape(2,1,2)
        a=(torch.tensor([[20.,-20.]]),f)
        b=(a[0].flip([1]),f)
        self.assertFalse(torch.equal(features(a,prototype(a)),features(a,prototype(b))))

    def test_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fixture(root)
            out=root/'run'
            with patch('reader.Reader',FixtureReader),patch('grounding.Grounder',FixtureGrounder):
                self.assertTrue(run('audit',root,out,'cpu')['passed'])
                (out/'revisions.json').write_text('{"Qwen/Qwen3-VL-8B-Instruct":"fixture","CIDAS/clipseg-rd64-refined":"fixture"}')
                self.assertTrue(run('pilot',root,out,'cpu')['passed'])
                self.assertEqual(len(run('fit',root,out,'cpu')['learned']),3)
                result=run('validate',root,out,'cpu')
                self.assertEqual(result['n'],120)
                self.assertFalse(result['passed'])  # matched controls are already perfect
                import json
                swaps=json.loads((out/'validation.json').read_text())['phrase_swaps']
                self.assertTrue(any(s['different_labels'] and s['both_correct'] for s in swaps))


if __name__=='__main__':
    unittest.main()
