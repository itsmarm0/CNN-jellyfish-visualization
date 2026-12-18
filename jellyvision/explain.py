"""Inference, feature maps and class-specific Grad-CAM visual explanations."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image,ImageOps
import torch
import torch.nn.functional as F

from .data import CLASSES, DISPLAY, tensor_image
from .model import JellyfishCNN


def load_model(checkpoint,device="cpu"):
    ckpt=torch.load(checkpoint,map_location=device,weights_only=True)
    if tuple(ckpt["classes"])!=CLASSES: raise ValueError("Checkpoint class order does not match this pipeline")
    model=JellyfishCNN().to(device)
    model.load_state_dict(ckpt["model_state"]);model.eval()
    return model,ckpt


def inspect(model,x,target=None):
    """Report top scores, per-layer activations and Grad-CAM for a single image.

    Hook post-ReLU tensors, remove hooks even on error, and differentiate only
    the requested class score. No persistent activations inside model state.
    """
    if x.ndim!=4 or x.shape[0]!=1: raise ValueError("Explain exactly one image at a time")
    model.eval();maps={};handles=[]
    def capture(name):
        def hook(_, __, output): maps[name]=output
        return hook
    try:
        for name,layer in model.feature_layers.items(): handles.append(layer.register_forward_hook(capture(name)))
        with torch.enable_grad():
            logits=model(x.detach().requires_grad_(True))
            probabilities=logits.softmax(dim=1)[0]
            predicted=int(probabilities.argmax())
            target=predicted if target is None else int(target)
            if not 0<=target<len(CLASSES): raise ValueError("Invalid Grad-CAM class index")
            activation=maps["conv4"]
            gradients=torch.autograd.grad(logits[0,target],activation)[0]
            weighted=(gradients.mean((2,3),keepdim=True)*activation).sum(1,keepdim=True).relu()
            heat=F.interpolate(weighted,size=x.shape[-2:],mode="bilinear",align_corners=False)[0,0]
            heat=heat-heat.min();heat=heat/heat.max().clamp_min(1e-8)
        return {"predicted":predicted,"target":target,"scores":probabilities.detach().cpu().numpy(),
                "maps":{k:v[0].detach().cpu().numpy() for k,v in maps.items()},
                "heatmap":heat.detach().cpu().numpy()}
    finally:
        for h in handles:h.remove()


def top_maps(maps,count=4):
    """Rank channels by spatial standard deviation for an illustrative subset."""
    return np.argsort(maps.reshape(maps.shape[0],-1).std(1))[::-1][:count]


def explain_image(model,pixels,output,actual=None,target=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    x=tensor_image(pixels).unsqueeze(0).to(next(model.parameters()).device)
    result=inspect(model,x,target)
    pred=result["predicted"];scores=result["scores"]
    info={"predicted":CLASSES[pred],"gradcam_target":CLASSES[result["target"]],
          "actual":actual,"softmax_scores":{k:float(v) for k,v in zip(CLASSES,scores)},
          "note":"Softmax scores are not calibrated probabilities; Grad-CAM is a coarse attribution, not segmentation."}
    (output/"prediction.json").write_text(json.dumps(info,indent=2)+"\n")
    fig,axs=plt.subplots(1,3,figsize=(11,3.8),facecolor="#101c29",gridspec_kw={"width_ratios":[1,1,1.2]})
    for ax in axs[:2]:ax.axis("off")
    axs[0].imshow(pixels);axs[0].set_title("Input"+(f" • {actual}" if actual else ""),color="white",fontsize=10)
    axs[1].imshow(pixels);axs[1].imshow(result["heatmap"],cmap="magma",alpha=.45,vmin=0,vmax=1)
    axs[1].set_title("Grad-CAM • "+DISPLAY[result["target"]],color="white",fontsize=10)
    order=np.argsort(scores)
    axs[2].set_facecolor("#101c29");axs[2].barh([DISPLAY[i] for i in order],scores[order],
        color=["#61dac9" if i==pred else "#456579" for i in order])
    axs[2].set_xlim(0,1);axs[2].set_title("Model scores",color="white",fontsize=11)
    axs[2].tick_params(colors="#c5d5df",labelsize=8)
    for spine in axs[2].spines.values(): spine.set_visible(False)
    fig.tight_layout(pad=1.5);fig.savefig(output/"prediction.png",dpi=160,facecolor=fig.get_facecolor());plt.close(fig)
    fig,axs=plt.subplots(4,4,figsize=(7.1,7.3),facecolor="#101c29")
    for j,(name,maps) in enumerate(result["maps"].items()):
        for i,ch in enumerate(top_maps(maps)):
            ax=axs[j,i];ax.imshow(maps[ch],cmap="viridis");ax.axis("off")
            ax.set_title(f"{name} · channel {ch}",color="#d5e8ed",fontsize=8)
    fig.suptitle("CNN feature maps • post-ReLU activations",color="white",fontsize=15)
    fig.tight_layout(rect=[0,0,1,.95],pad=.75);fig.savefig(output/"feature_maps.png",dpi=160,facecolor=fig.get_facecolor());plt.close(fig)
    return info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--image",type=Path,required=True)
    p.add_argument("--output",type=Path,default=Path("runs/prediction"));p.add_argument("--target",choices=CLASSES)
    a=p.parse_args();torch.set_num_threads(2)
    model,ckpt=load_model(a.checkpoint)
    with Image.open(a.image) as image:
        pixels=np.array(ImageOps.exif_transpose(image).convert("RGB").resize((ckpt["image_size"],)*2,Image.Resampling.BILINEAR))
    print(json.dumps(explain_image(model,pixels,a.output,target=CLASSES.index(a.target) if a.target else None),indent=2))


if __name__=="__main__":main()
