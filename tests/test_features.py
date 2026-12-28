import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image, ImageDraw
from fastapi import HTTPException

import api
import core


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.data_patch = patch.object(core, 'DATA', Path(cls.temp.name))
        cls.data_patch.start()
        cls.db_patch = patch.object(core, 'DB', Path(cls.temp.name)/'test.sqlite3')
        cls.db_patch.start()
        cls.bundle_patch = patch.object(core, 'BUNDLED_MODEL', Path(cls.temp.name)/'missing.pt')
        cls.bundle_patch.start()
        core.init()
        cls.runs_patch = patch.object(core, 'get_runs', return_value=[{'id':'sample','status':'completed'}, {'id':'sample2','status':'completed'}])
        cls.runs_patch.start()
        model = core.model_for('cnn')
        torch.save({'model':'cnn','state_dict':model.state_dict()}, Path(cls.temp.name)/'sample.pt')
        torch.save({'model':'cnn','state_dict':model.state_dict()}, Path(cls.temp.name)/'sample2.pt')

    @classmethod
    def tearDownClass(cls):
        cls.runs_patch.stop()
        cls.bundle_patch.stop()
        cls.db_patch.stop()
        cls.data_patch.stop()
        cls.temp.cleanup()

    def drawing(self, blank=False):
        image = Image.new('RGB', (280,280), 'black')
        if not blank:
            ImageDraw.Draw(image).line((140,40,140,240), fill='white', width=20)
        buf = io.BytesIO()
        image.save(buf,format='PNG')
        return base64.b64encode(buf.getvalue()).decode()

    def test_drawing_and_blank_validation(self):
        result = core.predict_drawing('sample',self.drawing())
        self.assertEqual(len(result['processed_image']),8)
        self.assertAlmostEqual(sum(result['probabilities']),1,places=5)
        with self.assertRaisesRegex(ValueError,'Draw a digit'):
            core.predict_drawing('sample',self.drawing(blank=True))

    def test_augmentation_is_seeded_and_preserves_input(self):
        original = torch.zeros((3,1,28,28))
        original[:,0,8:20,10:16] = 1
        before = original.clone()
        one = core.augment_mnist(original,torch.Generator().manual_seed(7))
        two = core.augment_mnist(original,torch.Generator().manual_seed(7))
        self.assertTrue(torch.equal(one,two))
        self.assertTrue(torch.equal(original,before))
        self.assertFalse(torch.equal(one,original))
        self.assertGreaterEqual(float(one.min()),0)
        self.assertLessEqual(float(one.max()),1)
        with self.assertRaises(HTTPException) as raised:
            api.start(api.Experiment(dataset='digits',augmentation=True))
        self.assertEqual(raised.exception.status_code,422)

    def test_mass_centering_and_legacy_shape(self):
        image = Image.new('RGB',(280,280),'black')
        d = ImageDraw.Draw(image)
        d.rectangle((30,30,130,50),fill='white')
        d.rectangle((110,30,130,220),fill='white')
        b = io.BytesIO(); image.save(b,format='PNG')
        encoded = base64.b64encode(b.getvalue()).decode()
        legacy = core.preprocess_drawing(encoded,28,'legacy')
        centered = core.preprocess_drawing(encoded,28,'center_mass_v1')
        y,x = core.np.indices(centered.shape)
        distance = lambda arr: abs((x*arr).sum()/arr.sum()-13.5)+abs((y*arr).sum()/arr.sum()-13.5)
        self.assertEqual(centered.shape,(28,28))
        self.assertLess(distance(centered),distance(legacy))

    def test_fresh_install_loads_bundled_model_without_overwriting_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asset = root/'asset.pt'
            asset.write_bytes(b'example model')
            metadata = root/'asset.json'
            metadata.write_text(json.dumps({'config':{'model':'cnn'},'metrics':{'val_accuracy':0.9},'history':[]}),encoding='utf-8')
            with patch.object(core,'DATA',root), patch.object(core,'DB',root/'runs.sqlite3'), patch.object(core,'BUNDLED_MODEL',asset), patch.object(core,'BUNDLED_METADATA',metadata):
                core.init()
                with core.db() as con:
                    self.assertEqual(con.execute('SELECT count(*) FROM runs').fetchone()[0],1)
                self.assertEqual((root/'bundled-mnist-cnn.pt').read_bytes(),b'example model')
                core.init()
                with core.db() as con:
                    self.assertEqual(con.execute('SELECT count(*) FROM runs').fetchone()[0],1)

    def test_bundled_checkpoint_loads_for_inference(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            with patch.object(core,'DATA',data), patch.object(core,'DB',data/'runs.sqlite3'), patch.object(core,'BUNDLED_MODEL',root/'assets'/'mnist-cnn.pt'), patch.object(core,'BUNDLED_METADATA',root/'assets'/'mnist-cnn.json'):
                core.init()
                # The test class normally stubs run lookup; use the real function here.
                with patch.object(core,'get_runs',side_effect=lambda:[{'id':'bundled-mnist-cnn','status':'completed'}]):
                    model=core.load_model('bundled-mnist-cnn')
                    with torch.no_grad(): output=model(torch.zeros((1,1,28,28)))
                self.assertEqual(tuple(output.shape),(1,10))

    def test_confusion_matrix_counts_all_test_samples(self):
        result = core.evaluate('sample')
        self.assertEqual(sum(map(sum,result['confusion_matrix'])),360)
        self.assertEqual(len(result['per_class']),10)
        self.assertEqual(result['error_count'],360-sum(result['confusion_matrix'][i][i] for i in range(10)))

    def test_labeled_drawing_roundtrip(self):
        saved = core.save_drawing('sample',1,self.drawing())
        rows = core.get_drawings('sample')
        row = next(r for r in rows if r['id']==saved['id'])
        self.assertEqual(row['label'],1)
        self.assertEqual(row['prediction'],saved['prediction'])
        self.assertEqual(base64.b64decode(row['image_base64']),base64.b64decode(self.drawing()))
        evaluation = core.evaluate_drawings('sample')
        self.assertEqual(evaluation['count'],len(rows))
        self.assertEqual(evaluation['correct'],sum(d['label']==d['prediction'] for d in evaluation['drawings']))
        other = core.evaluate_drawings('sample2')
        self.assertEqual([x['id'] for x in evaluation['drawings']],[x['id'] for x in other['drawings']])

    def test_monitor_reports_failure_and_timeout(self):
        for status, expected in [('failed',409),('queued',504)]:
            run = {'id':'sample','status':status,'error':'example'}
            with self.subTest(status=status), patch('api.get_run',return_value=run):
                with self.assertRaises(HTTPException) as raised:
                    api.monitor('sample',timeout=1)
                self.assertEqual(raised.exception.status_code,expected)

    def test_report_selects_by_validation_and_includes_drawings(self):
        rows = [
            {'id':'sample','status':'completed','config':{'model':'mlp','epochs':1},'metrics':{'train_samples':1000,'val_accuracy':0.9,'test_accuracy':0.7,'test_macro_f1':0.7}},
            {'id':'sample2','status':'completed','config':{'model':'cnn','epochs':1},'metrics':{'train_samples':1000,'val_accuracy':0.8,'test_accuracy':0.95,'test_macro_f1':0.95}},
        ]
        comparison_id = core.create_comparison(['sample','sample2'])
        with patch.object(core,'get_runs',return_value=rows):
            core.finish_comparison(comparison_id,['sample','sample2'])
        result = core.get_comparison(comparison_id)
        self.assertEqual(result['status'],'completed')
        self.assertIn('**MLP**',result['report'])
        self.assertIn('Self-labeled drawing evaluation',result['report'])
        self.assertTrue((Path(self.temp.name)/'reports'/(comparison_id+'.md')).exists())


if __name__ == '__main__':
    unittest.main()
