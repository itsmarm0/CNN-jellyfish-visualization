import io
import tempfile
import unittest
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import torch

from jellyvision.data import CLASSES, Record, load_records, split_records, source_family, JellyDataset, tensor_image
from jellyvision.model import JellyfishCNN
from jellyvision.explain import inspect, load_model, top_maps
from jellyvision.train import epoch, seed_all


def fixtures():
    records=[]
    for i,cls in enumerate(CLASSES):
        for j in range(10):
            family=f"{cls}/{j:02}"
            pixels=np.full((32,32,3),i*20+j,np.uint8)
            records.append(Record(f"{family}.jpg",i,family,False,f"{i}/{j}/orig",pixels))
            records.append(Record(f"{cls}/aug-{j}-{j:02}.jpg",i,family,True,f"{i}/{j}/aug",pixels))
    return records


class DataTests(unittest.TestCase):
    def test_filename_families(self):
        self.assertEqual(source_family("aug-100-03.JPG"),("03",True))
        self.assertEqual(source_family("03.jpeg"),("03",False))

    def test_family_split_disjoint(self):
        splits=split_records(fixtures())
        groups={k:{r.family for r in v} for k,v in splits.items()}
        self.assertFalse(groups["train"]&groups["test"])
        self.assertFalse(groups["train"]&groups["val"])
        self.assertFalse(groups["val"]&groups["test"])
        self.assertTrue(all(not r.augmented for s in ("val","test") for r in splits[s]))
        self.assertTrue(any(r.augmented for r in splits["train"]))

    def test_split_seed_reproducible(self):
        a=split_records(fixtures(),42);b=split_records(fixtures(),42)
        self.assertEqual({k:[r.key for r in v] for k,v in a.items()},
                         {k:[r.key for r in v] for k,v in b.items()})

    def test_duplicate_original_families_excluded(self):
        records=fixtures()
        old=records[2]
        records[2]=Record(old.key,old.label,old.family,False,records[0].digest,old.pixels)
        result=split_records(records)
        self.assertFalse({records[0].family,old.family}&{r.family for v in result.values() for r in v})

    def test_orphan_augmentation_excluded(self):
        records=fixtures()
        records.append(Record("orphan.jpg",0,"missing",True,"orphan",records[0].pixels))
        self.assertFalse(any(r.family=="missing" for v in split_records(records).values() for r in v))

    def test_evaluation_transform_is_deterministic(self):
        r=fixtures()[0]
        ds=JellyDataset([r],False)
        self.assertTrue(torch.equal(ds[0][0],ds[0][0]))
        self.assertEqual(ds[0][0].shape,(3,32,32))

    def test_archive_loader_case_insensitive_suffix(self):
        with tempfile.TemporaryDirectory() as td:
            for i,cls in enumerate(CLASSES):
                with zipfile.ZipFile(Path(td)/(cls+".zip"),"w") as z:
                    b=io.BytesIO();Image.new("RGB",(40,32),(i,0,0)).save(b,format="PNG")
                    z.writestr("01.PNG",b.getvalue())
            records=load_records(td,32)
            self.assertEqual(len(records),6)
            self.assertEqual(records[0].pixels.shape,(32,32,3))
            self.assertEqual({r.label for r in records},set(range(6)))


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_output_shape_and_gradients(self):
        model=JellyfishCNN()
        x=torch.randn(2,3,48,48);y=model(x)
        self.assertEqual(y.shape,(2,6));y.sum().backward()
        self.assertIsNotNone(model.blocks[0][0].weight.grad)

    def test_arbitrary_image_sizes(self):
        model=JellyfishCNN().eval()
        with torch.no_grad():
            for size in (64,96,128):self.assertEqual(model(torch.zeros(1,3,size,size)).shape,(1,6))

    def test_feature_maps_and_gradcam(self):
        model=JellyfishCNN();result=inspect(model,torch.randn(1,3,48,48))
        self.assertEqual(list(result["maps"]),["conv1","conv2","conv3","conv4"])
        self.assertEqual(result["heatmap"].shape,(48,48))
        self.assertTrue(np.isfinite(result["heatmap"]).all())
        self.assertGreaterEqual(result["heatmap"].min(),0);self.assertLessEqual(result["heatmap"].max(),1)
        self.assertAlmostEqual(float(result["scores"].sum()),1,places=5)
        self.assertTrue(all(len(layer._forward_hooks)==0 for layer in model.feature_layers.values()))

    def test_explicit_gradcam_target(self):
        result=inspect(JellyfishCNN(),torch.randn(1,3,48,48),target=2)
        self.assertEqual(result["target"],2)

    def test_hooks_removed_on_invalid_target(self):
        model=JellyfishCNN()
        with self.assertRaises(ValueError):inspect(model,torch.zeros(1,3,32,32),target=9)
        self.assertTrue(all(not layer._forward_hooks for layer in model.feature_layers.values()))

    def test_top_channels(self):
        a=np.array([[[0,0],[0,0]],[[0,1],[2,3]],[[0,2],[4,6]]])
        self.assertEqual(top_maps(a,2).tolist(),[2,1])

    def test_checkpoint_roundtrip(self):
        model=JellyfishCNN().eval()
        x=torch.randn(1,3,48,48)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"model.pt"
            torch.save({"model_state":model.state_dict(),"classes":list(CLASSES),"image_size":48},p)
            new,_=load_model(p)
            with torch.no_grad():torch.testing.assert_close(model(x),new(x))

    def test_training_eval_smoke(self):
        seed_all(42)
        model=JellyfishCNN();loader=torch.utils.data.DataLoader(JellyDataset(fixtures()[:12]),batch_size=4)
        opt=torch.optim.Adam(model.parameters(),lr=.001)
        stats,_,_=epoch(model,loader,"cpu",torch.nn.CrossEntropyLoss(),opt)
        self.assertTrue(np.isfinite(stats["loss"]))
        sums,y,p=epoch(model,loader,"cpu",torch.nn.CrossEntropyLoss())
        self.assertEqual(len(y),12);self.assertEqual(len(p),12)


if __name__=="__main__":unittest.main()
