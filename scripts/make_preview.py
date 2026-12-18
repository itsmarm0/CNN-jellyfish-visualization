"""Build a README image using the actual saved outputs and measured metrics."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
ex=ROOT/"examples"
cnn=json.loads((ex/"cnn/metrics.json").read_text())
transfer=json.loads((ex/"transfer/metrics.json").read_text())
summary=json.loads((ex/"cnn/dataset_summary.json").read_text())
source=json.loads((ex/"example_source.json").read_text())
canvas=Image.new("RGB",(1600,1080),"#101c29");d=ImageDraw.Draw(canvas)
def font(s,b=False):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf",s)
def text(x,y,s,size=20,color="#e6f1f4",bold=False):
    d.text((x,y),s,font=font(size,bold),fill=color)
def panel(x0,y0,x1,y1):
    d.rounded_rectangle((x0,y0,x1,y1),radius=16,fill="#172838",outline="#365065")
def paste(name,x,y,w,h):
    im=Image.open(ex/name).convert("RGB");im.thumbnail((w,h),Image.Resampling.LANCZOS)
    canvas.paste(im,(x+(w-im.width)//2,y+(h-im.height)//2))
text(44,32,"JELLYVISION",50,bold=True);text(47,95,"Jellyfish species classification & CNN interpretability",25,"#a7c0d2")
text(1240,43,"REAL DATA RUN",19,"#65ddc6",True);text(1240,72,"48 held-out originals",19,"#a7c0d2")
# metrics cards
for x,value,label,sub in [(45,str(summary["raw_images"]),"Dataset images",f"{summary['raw_originals']} original filenames"),(428,f"{cnn['test']['accuracy']:.2%}","Custom CNN accuracy",f"{round(cnn['test']['accuracy']*cnn['test_count'])} / {cnn['test_count']} correct"),
                          (811,f"{transfer['test']['accuracy']:.2%}","Transfer accuracy",f"{round(transfer['test']['accuracy']*transfer['test_count'])} / {transfer['test_count']} correct"),(1194,f"{transfer['test']['macro_f1']:.3f}","Transfer macro-F1","6 species")]:
    panel(x,148,x+360,255);text(x+19,163,value,33,"#65ddc6",True);text(x+19,205,label,20);text(x+19,231,sub,14,"#9cb7c8")
panel(45,277,840,644);panel(858,277,1554,1000);panel(45,663,840,1000)
text(65,292,"Model comparison",25,bold=True);text(65,328,"Accuracy on the same test images",16,"#a7c0d2")
for y,label,value,col in [(380,"Majority class",cnn["majority_baseline_accuracy"],"#708b9f"),
                          (460,"Custom CNN",cnn["test"]["accuracy"],"#e4b577"),
                          (540,"Frozen ResNet-18",transfer["test"]["accuracy"],"#65ddc6")]:
    text(66,y,label,19);d.rounded_rectangle((287,y+2,771,y+28),radius=8,fill="#233b50")
    d.rounded_rectangle((287,y+2,287+round(value*484),y+28),radius=8,fill=col)
    text(290,y+33,f"{value:.2%}",17,col,True)
text(878,292,"Custom CNN feature maps",25,bold=True)
text(878,328,"4 layers · 4 illustrative activation channels per layer",17,"#a7c0d2")
paste("feature_maps.png",882,359,648,622)
text(65,678,"Grad-CAM · first held-out sample",25,bold=True)
text(65,714,"Misclassification analysis: Moon → Compass",17,"#e4b577")
paste("prediction.png",65,750,755,235)
d.line((45,1021,1554,1021),fill="#365065",width=2)
text(46,1037,"Exploratory comparison on a small source-family split. External validation required.",20,"#a7c0d2")
canvas.save(ex/"portfolio_preview.png")
