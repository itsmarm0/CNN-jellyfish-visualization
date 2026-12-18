"""Seeded training, validation checkpoint selection and final held-out testing."""
import argparse
from collections import Counter
from pathlib import Path
import csv
import json
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, balanced_accuracy_score
from .data import CLASSES, load_records, split_records, JellyDataset, manifest
from .model import JellyfishCNN


def json_save(path,value):
    Path(path).write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def epoch(model,loader,device,criterion,optimizer=None):
    model.train(optimizer is not None)
    loss_sum=0; correct=0; n=0; labels=[]; preds=[]
    with torch.set_grad_enabled(optimizer is not None):
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            if optimizer is not None: optimizer.zero_grad(set_to_none=True)
            logits=model(x);loss=criterion(logits,y)
            if optimizer is not None: loss.backward();optimizer.step()
            p=logits.argmax(1)
            loss_sum+=loss.item()*len(y); correct+=(p==y).sum().item();n+=len(y)
            labels.extend(y.cpu().tolist());preds.extend(p.cpu().tolist())
    return {"loss":loss_sum/n,"accuracy":correct/n,"macro_f1":f1_score(labels,preds,labels=list(range(6)),average="macro",zero_division=0)},labels,preds


def train(data,output,epochs=15,seed=42,size=96,batch=32,threads=4,device="auto"):
    if epochs<1 or size<32 or batch<1 or threads<1: raise ValueError("Invalid training parameters")
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(threads);seed_all(seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else torch.device(device)
    records=load_records(data,size);splits=split_records(records,seed)
    manifest(splits,output/"split_manifest.csv")
    counts={s:dict(Counter(CLASSES[r.label] for r in items)) for s,items in splits.items()}
    summary={"raw_images":len(records),"raw_originals":sum(not r.augmented for r in records),
             "raw_offline_augmented":sum(r.augmented for r in records),
             "used_counts":{s:len(items) for s,items in splits.items()},"class_counts":counts,
             "seed":seed,"image_size":size,"batch_size":batch,"epochs":epochs,"device":str(device),
             "learning_rate":.001,"weight_decay":.0005,
             "torch_version":str(torch.__version__)}
    json_save(output/"dataset_summary.json",summary)
    loaders={s:DataLoader(JellyDataset(items,augment=s=="train"),batch_size=batch,shuffle=s=="train",
                          generator=torch.Generator().manual_seed(seed),num_workers=0)
             for s,items in splits.items()}
    model=JellyfishCNN().to(device)
    criterion=nn.CrossEntropyLoss()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0005)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)
    best=-1;history=[];start=time.perf_counter()
    print(summary,flush=True)
    for i in range(1,epochs+1):
        tr,_,_=epoch(model,loaders["train"],device,criterion,optimizer)
        val,_,_=epoch(model,loaders["val"],device,criterion)
        row={"epoch":i,**{"train_"+k:v for k,v in tr.items()},**{"val_"+k:v for k,v in val.items()}}
        history.append(row);scheduler.step()
        if val["macro_f1"]>best:
            best=val["macro_f1"]
            torch.save({"model_state":model.state_dict(),"classes":list(CLASSES),"image_size":size,
                        "epoch":i,"seed":seed,"val_macro_f1":best},output/"best_model.pt")
        print(f"Epoch {i:02d}/{epochs}: train acc {tr['accuracy']:.3f} val acc {val['accuracy']:.3f} val F1 {val['macro_f1']:.3f}",flush=True)
        json_save(output/"history.json",history)
    checkpoint=torch.load(output/"best_model.pt",map_location=device,weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    test,y,p=epoch(model,loaders["test"],device,criterion)
    majority=Counter(r.label for r in splits["train"]).most_common(1)[0][0]
    report={"test":test,"balanced_accuracy":balanced_accuracy_score(y,p),
            "majority_baseline_accuracy":accuracy_score(y,[majority]*len(y)),
            "test_count":len(y),"best_epoch":checkpoint["epoch"],"best_val_macro_f1":best,
            "per_class":classification_report(y,p,labels=list(range(6)),target_names=CLASSES,output_dict=True,zero_division=0),
            "confusion_matrix":confusion_matrix(y,p,labels=list(range(6))).tolist(),
            "parameters":sum(p.numel() for p in model.parameters()),"duration_seconds":round(time.perf_counter()-start,2)}
    json_save(output/"metrics.json",report)
    with (output/"test_predictions.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["image","actual","predicted"])
        for r,a,b in zip(splits["test"],y,p): w.writerow([r.key,CLASSES[a],CLASSES[b]])
    print(json.dumps(report,indent=2),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True);p.add_argument("--output",type=Path,default=Path("runs/experiment"))
    p.add_argument("--epochs",type=int,default=15);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--size",type=int,default=96);p.add_argument("--batch",type=int,default=32)
    p.add_argument("--threads",type=int,default=4);p.add_argument("--device",default="auto")
    a=p.parse_args();train(a.data,a.output,a.epochs,a.seed,a.size,a.batch,a.threads,a.device)


if __name__=="__main__": main()
