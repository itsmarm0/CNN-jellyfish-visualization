"""Read the six original class archives without extracting arbitrary ZIP paths."""
from dataclasses import dataclass, asdict
from pathlib import Path, PurePosixPath
from collections import defaultdict, Counter
import csv
import hashlib
import io
import re
import random
import zipfile

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset

CLASSES = ("barrel_jellyfish", "blue_jellyfish", "compass_jellyfish",
           "lions_mane_jellyfish", "mauve_stinger_jellyfish", "Moon_jellyfish")
DISPLAY = ("Barrel", "Blue", "Compass", "Lion's mane", "Mauve stinger", "Moon")
MEAN = torch.tensor([.485,.456,.406]).view(3,1,1)
STD = torch.tensor([.229,.224,.225]).view(3,1,1)
EXTENSIONS = {".jpg",".jpeg",".png",".webp"}
AUGMENTED = re.compile(r"^aug-\d+-(.+)$",re.IGNORECASE)


@dataclass(frozen=True)
class Record:
    key: str
    label: int
    family: str
    augmented: bool
    digest: str
    pixels: np.ndarray


def source_family(name):
    stem = PurePosixPath(name).stem.lower()
    match = AUGMENTED.fullmatch(stem)
    return (match.group(1), True) if match else (stem, False)


def load_records(root, size=96):
    """Decode files from archives or extracted class folders; fail on corruption.

    An archive per class is expected anywhere under root, or one named class
    directory per class containing images. No ZIP members are written to disk.
    """
    root=Path(root)
    records=[]
    for label,name in enumerate(CLASSES):
        archives=sorted(p for p in root.rglob("*.zip") if p.stem.casefold()==name.casefold())
        if len(archives)>1: raise ValueError(f"Ambiguous archives for {name}")
        if archives:
            with zipfile.ZipFile(archives[0]) as z:
                members=sorted(n for n in z.namelist() if PurePosixPath(n).suffix.lower() in EXTENSIONS
                               and not n.startswith("__MACOSX/"))
                items=[(PurePosixPath(n).name,z.read(n)) for n in members]
        else:
            folders=[p for p in root.rglob("*") if p.is_dir() and p.name.casefold()==name.casefold()]
            if len(folders)!=1: raise ValueError(f"Expected one archive or folder for {name}")
            items=[(p.name,p.read_bytes()) for p in sorted(folders[0].rglob("*"))
                   if p.is_file() and p.suffix.lower() in EXTENSIONS]
        if not items: raise ValueError(f"No images in {name}")
        if len({n.casefold() for n,_ in items})!=len(items): raise ValueError(f"Duplicate filenames in {name}")
        for filename,content in items:
            family,aug=source_family(filename)
            with Image.open(io.BytesIO(content)) as image:
                image=ImageOps.exif_transpose(image).convert("RGB")
                # Hash decoded source pixels, including dimensions, before resizing.
                digest=hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
                pixels=np.array(image.resize((size,size),Image.Resampling.BILINEAR))
            records.append(Record(f"{name}/{filename}",label,f"{name}/{family}",aug,digest,pixels))
    return records


def split_records(records, seed=42):
    """Split original source families per class; training-only offline variants.

    Exclude exact duplicate originals globally (and all their variants), plus
    augmented files without a matching original. Any duplicate pixels that
    cross partitions are removed rather than allowed to leak.
    """
    by_family=defaultdict(list)
    for r in records: by_family[r.family].append(r)
    originals={}
    for family, items in by_family.items():
        orig=[r for r in items if not r.augmented]
        if len(orig)>1: raise ValueError(f"Ambiguous original family: {family}")
        if orig: originals[family]=orig[0]
    digest_groups=defaultdict(list)
    for family,r in originals.items(): digest_groups[r.digest].append(family)
    excluded=set()
    for families in digest_groups.values():
        if len(families)>1:
            # Entire duplicate group excluded, including potential label conflicts.
            excluded.update(families)
    rng=random.Random(seed)
    splits={"train":[],"val":[],"test":[]}
    for label in range(len(CLASSES)):
        families=sorted(f for f,r in originals.items() if r.label==label and f not in excluded)
        if len(families)<5: raise ValueError(f"Need at least 5 unique originals in {CLASSES[label]}")
        rng.shuffle(families)
        n=max(1,round(len(families)*.15))
        for split, fs in (("val",families[:n]),("test",families[n:2*n]),("train",families[2*n:])):
            for family in fs:
                splits[split].extend(by_family[family] if split=="train" else [originals[family]])
    # Keep one image per decoded-pixel hash across all splits. Prioritize held-out originals.
    seen=set()
    for split in ("test","val","train"):
        unique=[]
        for r in sorted(splits[split],key=lambda r:(r.augmented,r.key)):
            if r.digest not in seen:
                unique.append(r); seen.add(r.digest)
        splits[split]=unique
    if any(not any(r.label==i for r in split) for split in splits.values() for i in range(len(CLASSES))):
        raise ValueError("A split is missing a species")
    return splits


def tensor_image(pixels, augment=False):
    if augment:
        im=Image.fromarray(pixels)
        if random.random()<.5: im=ImageOps.mirror(im)
        im=im.rotate(random.uniform(-12,12),resample=Image.Resampling.BILINEAR,fillcolor=(65,65,65))
        pixels=np.array(im)
    x=torch.from_numpy(np.array(pixels,copy=True)).permute(2,0,1).float()/255
    return (x-MEAN)/STD


class JellyDataset(Dataset):
    def __init__(self,records,augment=False):
        self.records=records; self.augment=augment
        self.cached=None if augment else [tensor_image(r.pixels) for r in records]
    def __len__(self): return len(self.records)
    def __getitem__(self,i):
        r=self.records[i]
        return (tensor_image(r.pixels,True) if self.augment else self.cached[i]),r.label


def manifest(splits, path):
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["split","image","species","source_family","offline_augmented","pixel_sha256"])
        for split,records in splits.items():
            for r in records: w.writerow([split,r.key,CLASSES[r.label],r.family,int(r.augmented),r.digest])
