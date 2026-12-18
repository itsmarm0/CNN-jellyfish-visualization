"""Generate metrics plots and an example from the exact held-out manifest."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import load_records, split_records, DISPLAY
from .explain import load_model, explain_image


def report(data,run,output):
    run,output=Path(run),Path(output);output.mkdir(parents=True,exist_ok=True)
    metrics=json.loads((run/"metrics.json").read_text())
    history=json.loads((run/"history.json").read_text())
    summary=json.loads((run/"dataset_summary.json").read_text())
    plt.style.use("dark_background")
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),facecolor="#101c29")
    epochs=[r["epoch"] for r in history]
    for ax,key,title in [(axes[0],"loss","Cross-entropy loss"),(axes[1],"accuracy","Classification accuracy")]:
        ax.set_facecolor("#162637")
        ax.plot(epochs,[r["train_"+key] for r in history],label="Train",color="#63d9c6",linewidth=2)
        ax.plot(epochs,[r["val_"+key] for r in history],label="Validation",color="#f1bc76",linewidth=2)
        ax.axvline(metrics["best_epoch"],ls="--",color="#9ab7ce",alpha=.75)
        ax.set_title(title);ax.set_xlabel("Epoch");ax.grid(alpha=.12);ax.legend(frameon=False)
        if key=="accuracy":ax.set_ylim(0,1)
    fig.tight_layout();fig.savefig(output/"training_curves.png",dpi=160,facecolor=fig.get_facecolor());plt.close(fig)
    cm=np.array(metrics["confusion_matrix"])
    fig,ax=plt.subplots(figsize=(7,5.5),facecolor="#101c29")
    im=ax.imshow(cm,cmap="Blues",vmin=0,vmax=max(1,cm.max()))
    for i in range(6):
        for j in range(6):ax.text(j,i,int(cm[i,j]),ha="center",va="center",
                                     color="white" if cm[i,j]>cm.max()*.5 else "#173044",fontsize=12)
    ax.set_xticks(range(6),DISPLAY,rotation=30,ha="right");ax.set_yticks(range(6),DISPLAY)
    ax.set_xlabel("Predicted class");ax.set_ylabel("Actual class");ax.set_title(f"Held-out confusion matrix · {cm.sum()} original images")
    fig.colorbar(im,ax=ax,shrink=.8,label="Images");fig.tight_layout()
    fig.savefig(output/"confusion_matrix.png",dpi=160,facecolor=fig.get_facecolor());plt.close(fig)
    model,checkpoint=load_model(run/"best_model.pt")
    records=load_records(data,checkpoint["image_size"]);splits=split_records(records,checkpoint["seed"])
    # Deterministic first held-out sample by manifest order, not hand-picked for correctness.
    sample=splits["test"][0]
    from .data import CLASSES
    result=explain_image(model,sample.pixels,output,actual=CLASSES[sample.label])
    (output/"example_source.json").write_text(json.dumps({"image":sample.key,"source_family":sample.family,
        "selection":"first test record in deterministic split ordering","result":result},indent=2)+"\n")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path);p.add_argument("--run",required=True,type=Path)
    p.add_argument("--output",default=Path("examples"),type=Path)
    a=p.parse_args();torch.set_num_threads(2);print(report(a.data,a.run,a.output))


if __name__=="__main__":main()
