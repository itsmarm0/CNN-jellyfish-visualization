"""Exploratory frozen ResNet-18 feature baseline with a logistic regression head."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, balanced_accuracy_score
from torchvision.models import resnet18, ResNet18_Weights
from .data import CLASSES,load_records,split_records,JellyDataset,tensor_image,manifest
from .train import json_save

SIZE=224
WEIGHTS="IMAGENET1K_V1"


def backbone(device):
    model=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc=nn.Identity()
    model.requires_grad_(False)
    return model.to(device).eval()


def embeddings(model,loader,device):
    xs,ys=[],[]
    with torch.inference_mode():
        for x,y in loader:
            z=nn.functional.normalize(model(x.to(device)),dim=1)
            xs.append(z.cpu().numpy());ys.extend(y.tolist())
    return np.concatenate(xs),np.array(ys)


def evaluate(data,output,seed=42,threads=4):
    torch.set_num_threads(threads)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits=split_records(load_records(data,SIZE),seed)
    manifest(splits,output/"split_manifest.csv")
    model=backbone(device)
    features={}
    for s,recs in splits.items():
        print(f"Extracting frozen ResNet-18 {s} features: {len(recs)} images",flush=True)
        features[s]=embeddings(model,DataLoader(JellyDataset(recs),batch_size=24),device)
    x,y=features["train"]
    clf=LogisticRegression(C=10,max_iter=1000,random_state=seed)
    clf.fit(x,y)
    np.savez_compressed(output/"linear_head.npz",coef=clf.coef_,intercept=clf.intercept_,classes=clf.classes_)
    results={"model":"Frozen ImageNet ResNet-18 + logistic regression (C=10)","image_size":SIZE,
             "weights":WEIGHTS,"seed":seed,"test_count":len(features["test"][1]),
             "note":"Exploratory comparison added after the custom CNN experiment; not independent confirmation."}
    for s in ("val","test"):
        x,y=features[s];p=clf.predict(x)
        results[s]={"accuracy":accuracy_score(y,p),"macro_f1":f1_score(y,p,average="macro",zero_division=0),
                    "balanced_accuracy":balanced_accuracy_score(y,p)}
        if s=="test":
            results["confusion_matrix"]=confusion_matrix(y,p,labels=range(6)).tolist()
            results["per_class"]=classification_report(y,p,labels=range(6),target_names=CLASSES,output_dict=True,zero_division=0)
            with (output/"test_predictions.csv").open("w",newline="",encoding="utf-8") as f:
                w=csv.writer(f); w.writerow(["image","actual","predicted"])
                for r,a,b in zip(splits["test"],y,p):w.writerow([r.key,CLASSES[a],CLASSES[b]])
    json_save(output/"metrics.json",results)
    print(json.dumps(results,indent=2),flush=True)
    return results


def predict(image,head):
    """Scores from a saved linear head plus the public pretrained backbone."""
    with Image.open(image) as im:
        pixels=np.array(ImageOps.exif_transpose(im).convert("RGB").resize((SIZE,SIZE),Image.Resampling.BILINEAR))
    model=backbone("cpu")
    with torch.inference_mode():
        f=nn.functional.normalize(model(tensor_image(pixels).unsqueeze(0)),dim=1).numpy()[0]
    with np.load(head,allow_pickle=False) as h:
        logits=h["coef"]@f+h["intercept"]
        scores=np.exp(logits-logits.max());scores/=scores.sum()
        return {CLASSES[int(i)]:float(s) for i,s in zip(h["classes"],scores)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("evaluate");p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,default=Path("runs/transfer"));p.add_argument("--seed",type=int,default=42)
    p.add_argument("--threads",type=int,default=4)
    p=sub.add_parser("predict");p.add_argument("--image",type=Path,required=True);p.add_argument("--head",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="evaluate":evaluate(args.data,args.output,args.seed,args.threads)
    else:
        torch.set_num_threads(2)
        print(json.dumps(predict(args.image,args.head),indent=2))


if __name__=="__main__":main()
