import json
import tempfile
import unittest
from pathlib import Path
from fabric_models import discover_models, model_record

class ModelTests(unittest.TestCase):
    def test_discovery_preserves_checkpoint_choice(self):
        with tempfile.TemporaryDirectory() as folder:
            experiment=Path(folder)/'custom'; experiment.mkdir(); (experiment/'train.py').touch()
            model=experiment/'nnUNet_results/Dataset/trainer__plans__2d'; fold=model/'fold_0';fold.mkdir(parents=True)
            (model/'plans.json').write_text('{}')
            (model/'dataset.json').write_text(json.dumps({'channel_names':{'0':'R','1':'G','2':'B','3':'Depth_m'},'regions_class_order':[1,2,4]}))
            for name in ('checkpoint_best.pth','checkpoint_final.pth'): (fold/name).touch()
            records=discover_models(folder)
            self.assertEqual(len(records),2)
            self.assertEqual({Path(r['checkpoint']).name for r in records},{'checkpoint_best.pth','checkpoint_final.pth'})
            self.assertEqual(model_record(fold/'checkpoint_best.pth')['experiment'],str(experiment))
            (model/'dataset.json').write_text(json.dumps({'channel_names':{'0':'R','1':'G','2':'B'},'regions_class_order':[1,2,4]}))
            self.assertEqual(discover_models(folder),[])

if __name__=='__main__':unittest.main()
