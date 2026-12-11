"""Render the training-size comparison as a shareable English PNG."""
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/sssp-mpl-config')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'checkpoints/compare-training-sizes_12776'
d=json.loads((folder/'ood_it16.json').read_text())
old=next(r for k,r in d['results'].items() if 'head_comparison_baseline' in k)
new=next(r for k,r in d['results'].items() if 'train8-48' in k)
keys=['test','n20-24','n25-32','n33-40','n41-48','n49-56','n57-64','n65-80','n81-100']
labels=['8–16','20–24','25–32','33–40','41–48','49–56','57–64','65–80','81–100']
ood=keys[5:]
means=[sum(r[k]['graph_acc'] for k in ood)/4*100 for r in [old,new]]
assert abs(means[0]-55.275)<1e-9 and abs(means[1]-78.3)<1e-9
ink='#14283F';muted='#546A80';teal='#00897B';purple='#7854B3'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'text.color':ink,
 'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':muted,
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
 'axes.edgecolor':'#D9E3EC','legend.frameon':False})
fig,ax=plt.subplots(figsize=(12,4.5),layout='constrained')
ax.axvspan(4.5,8.3,color='#EDF6F4',zorder=0)
for r,label,c in [(old,'Trained on 8–24 nodes',purple),(new,'Trained on 8–48 nodes',teal)]:
 ax.plot(range(9),[r[k]['graph_acc']*100 for k in keys],label=label,color=c,linewidth=3.5,marker='o',markersize=6)
ax.set_xticks(range(9),labels)
ax.set_ylim(0,104);ax.set_xlim(-.3,8.3)
ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
ax.grid(axis='y',color='#DCE6ED');ax.set_axisbelow(True)
ax.tick_params(length=0,pad=8)
ax.set_ylabel('Whole-graph accuracy',labelpad=10)
ax.set_xlabel('Nodes per graph',labelpad=10)
ax.legend(loc='lower left',fontsize=13)
ax.text(6.4,7,'Unseen sizes for BOTH models',ha='center',fontsize=12,color=muted)
chart=folder/'training_size_chart.png';fig.savefig(chart,dpi=180);plt.close(fig)
im=Image.new('RGB',(1600,1100),'white');draw=ImageDraw.Draw(im)
fontroot=Path('/System/Library/Fonts/Supplemental')
def text(x,y,t,size=28,color=ink,bold=False):
 f=ImageFont.truetype(str(fontroot/('Arial Bold.ttf' if bold else 'Arial.ttf')),size)
 assert x+f.getlength(t)<=1550, t
 draw.text((x,y),t,font=f,fill=color)
text(60,30,'SSSP EXPERIMENT · TRAINING GRAPH SIZE',22,muted,True)
text(60,76,'Training on larger graphs pays off',54,bold=True)
text(60,150,'Same model: 4 heads · 2 layers · ReLU · widths 32/8 · seed 2',28,muted)
draw.rounded_rectangle((60,211,1540,347),radius=16,fill='#EDF6F4')
text(87,228,f'{means[0]:.1f}% → {means[1]:.1f}%',57,teal,True)
text(87,297,'OOD graph accuracy · 49–100 nodes · 16 inference steps',26,muted)
text(1130,237,f'+{means[1]-means[0]:.1f} pp',46,teal,True)
im.paste(Image.open(chart).convert('RGB').resize((1480,555),Image.Resampling.LANCZOS),(60,370))
draw.line((60,944,1540,944),fill='#DCE6ED',width=2)
text(60,961,'81–100 nodes: 32.0% → 66.5%   |   Small-graph test: 99.5% for both',30,bold=True)
text(60,1017,'Training also changed: 16 ± 6 → 24 ± 6 steps. One seed; effects are not isolated.',25,muted)
text(60,1060,'Same 2,000 graphs per size range (test: 1,000). OOD mean equally weights the four ranges above 48.',21,muted)
out=folder/'training_size_whatsapp_summary.png';im.save(out)
print(out)
