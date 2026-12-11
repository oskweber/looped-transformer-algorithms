"""Build three head slides, optionally extended with activation/precision results.

Dependencies: python-pptx, matplotlib, reportlab, Pillow.
Run: PYTHONPATH=/tmp/sssp-slide-deps .venv/bin/python scripts/make_head_slides.py
Add --extended for the seven-slide deck (original three + four new slides).
Add --with-depth for eight slides, including the 2-versus-4-layer comparison.
"""
import argparse
import json
import os
import statistics
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/sssp-mpl-config')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--extended', action='store_true')
parser.add_argument('--with-depth', action='store_true')
parser.add_argument('--multi-seed', action='store_true', help='update depth comparison using seeds 0, 1, 2')
args = parser.parse_args()
if args.multi_seed:
    args.with_depth = True
if args.with_depth:
    args.extended = True
SOURCE = ROOT / 'checkpoints/compare-heads_10152/comparison.json'
OUT = SOURCE.parent / ('slides_with_depth' if args.with_depth else 'slides_extended' if args.extended else 'slides')
OUT.mkdir(exist_ok=True)
if args.multi_seed:
    OUT = SOURCE.parent / 'slides_depth_multiseed'
    OUT.mkdir(exist_ok=True)
DECK_NAME = ('sssp_ablation_results_8slides' if args.with_depth else
             'sssp_ablation_results_7slides' if args.extended else 'attention_heads_results')
if args.multi_seed:
    DECK_NAME = 'sssp_ablation_results_8slides_multiseed'
data = json.loads(SOURCE.read_text())
rows = data['results']
HEADS = [1, 2, 4, 8]
COLORS = {1:'#738196', 2:'#D58325', 4:'#00897B', 8:'#7854B3'}
INK, MUTED, BG = '#15283E', '#596B80', '#FFFFFF'
sizes = ['test_8-16', 'n20-24', 'n25-32', 'n33-40', 'n41-48', 'n49-56', 'n57-64', 'n65-80', 'n81-100']
labels = ['8–16', '20–24', '25–32', '33–40', '41–48', '49–56', '57–64', '65–80', '81–100']

def row(h, t, s):
    return next(r for r in rows if r['heads']==h and r['max_iter']==t and r['split']==s)

def avg(h, t, metric):
    return sum(row(h,t,s)[metric] for s in sizes[2:])/7

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelcolor':INK,
    'text.color':INK,'xtick.color':MUTED,'ytick.color':MUTED,'axes.edgecolor':'#D5DEE8',
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'legend.frameon':False,'savefig.facecolor':'white'})

def style(ax, ymax=104):
    ax.set_ylim(0,ymax)
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.grid(axis='y',color='#E5EBF1',linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both',length=0,pad=9)

def lines(ax,metric,t=16):
    for h in HEADS:
        ax.plot(range(len(sizes)),[row(h,t,s)[metric]*100 for s in sizes],
            color=COLORS[h],marker='o',markersize=5,linewidth=3 if h==4 else 2,
            label=f'{h} head'+('s' if h>1 else ''),zorder=5 if h==4 else 3)
    ax.set_xticks(range(len(sizes)),labels)
    ax.set_xlabel('Nodes per graph',labelpad=12)

fig,ax=plt.subplots(figsize=(10.6,4.9),layout='constrained')
style(ax)
ax.axvspan(-.3,1.5,color='#F0F4F8',zorder=0)
lines(ax,'graph_acc')
ax.set_ylabel('Whole-graph accuracy')
ax.text(.5,5,'Training sizes',ha='center',fontsize=10,color=MUTED)
ax.legend(loc='lower left',bbox_to_anchor=(.23,.02),ncol=2)
fig.savefig(OUT/'01_graph_accuracy.png',dpi=240)
plt.close(fig)

fig,ax=plt.subplots(figsize=(10.6,4.9),layout='constrained')
style(ax,15.5)
steps=[8,16,24,32,48]
for h in HEADS:
    values=[avg(h,t,'converged')*100 for t in steps]
    ax.plot(steps,values,color=COLORS[h],marker='o',linewidth=3 if h==4 else 2,label=f'{h} head'+('s' if h>1 else ''))
ax.set_xticks(steps)
ax.set_xlabel('Maximum inference steps',labelpad=12)
ax.set_ylabel('Graphs reaching the latent fixed-point threshold')
ax.legend(loc='upper left',ncol=2)
fig.savefig(OUT/'02_convergence.png',dpi=240)
plt.close(fig)

fig,axs=plt.subplots(1,2,figsize=(10.6,4.9),layout='constrained',sharey=True)
for ax,metric,title in zip(axs,['valid_path_rate','optimal_path_rate'],['Valid reconstructed paths','Optimal reconstructed paths']):
    style(ax,101)
    ax.set_ylim(65,101)
    for h in HEADS:
        ax.plot(range(7),[row(h,16,s)[metric]*100 for s in sizes[2:]],
            color=COLORS[h],marker='o',markersize=4,linewidth=3 if h==4 else 2,label=f'{h} head'+('s' if h>1 else ''))
    ax.set_xticks(range(7),labels[2:],rotation=45,ha='right')
    ax.set_xlabel('Nodes per graph',labelpad=10)
    ax.set_title(title,fontsize=14,pad=15,weight='bold')
axs[0].set_ylabel('Share of reachable non-source targets (zoomed axis)')
axs[0].legend(loc='lower left',ncol=2,fontsize=10)
fig.savefig(OUT/'03_path_quality.png',dpi=240)
plt.close(fig)

# Shared layout drives the PowerPoint, PDF and PNG previews.
FONT='/System/Library/Fonts/Supplemental/Arial.ttf'
BOLD='/System/Library/Fonts/Supplemental/Arial Bold.ttf'
pdfmetrics.registerFont(TTFont('Arial',FONT))
pdfmetrics.registerFont(TTFont('ArialBold',BOLD))
prs=Presentation()
prs.slide_width=Inches(13.333333)
prs.slide_height=Inches(7.5)
pdf=canvas.Canvas(str(OUT/f'{DECK_NAME}.pdf'),pagesize=(960,540))
pdf.setTitle('SSSP ablations: heads, activations and inference precision' if args.extended
             else 'Attention heads: graph accuracy, convergence and path validity')
SCALE=960/1600

def slide(number,title,subtitle,chart,stat,statlabel,bullets,takeaway,footnotes,notes,
          section='ATTENTION HEAD ABLATION', diagram=None):
    s=prs.slides.add_slide(prs.slide_layouts[6])
    im=Image.new('RGB',(1600,900),'white')
    draw=ImageDraw.Draw(im)
    def box(x,y,w,h,color):
        shape=s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x/120), Inches(y/120), Inches(w/120), Inches(h/120))
        shape.fill.solid(); shape.fill.fore_color.rgb=RGBColor.from_string(color[1:]); shape.line.fill.background()
        draw.rectangle((x,y,x+w,y+h),fill=color)
        pdf.setFillColor(color); pdf.rect(x*SCALE,(900-y-h)*SCALE,w*SCALE,h*SCALE,fill=1,stroke=0)
    def text(x,y,content,size=22,color=INK,bold=False,width=1460):
        font=ImageFont.truetype(BOLD if bold else FONT,size)
        lines=[]
        for paragraph in content.split('\n'):
            current=''
            for word in paragraph.split():
                candidate=(current+' '+word).strip()
                if font.getlength(candidate)>width and current:
                    lines.append(current); current=word
                else: current=candidate
            lines.append(current)
        height=len(lines)*size*1.28+8
        shape=s.shapes.add_textbox(Inches(x/120), Inches(y/120), Inches(width/120), Inches(height/120))
        frame=shape.text_frame; frame.clear()
        frame.margin_left=frame.margin_right=frame.margin_top=frame.margin_bottom=0
        for i,line in enumerate(lines):
            p=frame.paragraphs[0] if i==0 else frame.add_paragraph()
            p.text=line; p.font.name='Arial'; p.font.size=Pt(size*.6); p.font.bold=bold
            p.font.color.rgb=RGBColor.from_string(color[1:]); p.line_spacing=1.28; p.space_after=Pt(0)
            yy=y+i*size*1.28
            draw.text((x,yy),line,font=font,fill=color)
            pdf.setFont('ArialBold' if bold else 'Arial',size*SCALE); pdf.setFillColor(color)
            pdf.drawString(x*SCALE,(900-yy-size*.94)*SCALE,line)
        return height
    box(60,42,42,6,COLORS[4])
    text(119,29,f'ETH DEEP LEARNING 2026  /  {section}',18,MUTED,bold=True)
    text(60,82,title,48,bold=True)
    text(60,153,subtitle,23,MUTED)
    if chart is not None:
        s.shapes.add_picture(str(OUT/chart),Inches(40/120),Inches(218/120),width=Inches(1110/120),height=Inches(515/120))
        pic=Image.open(OUT/chart).convert('RGB').resize((1110,515),Image.Resampling.LANCZOS)
        im.paste(pic,(40,218))
        pdf.drawImage(str(OUT/chart),40*SCALE,(900-218-515)*SCALE,width=1110*SCALE,height=515*SCALE)
    if diagram is not None:
        diagram(text,box)
    box(1185,233,355,488,'#F1F6F8')
    text(1210,258,stat,62,COLORS[4],bold=True,width=305)
    text(1210,344,statlabel,25,bold=True,width=305)
    y=425
    for item in bullets:
        y += text(1210,y,item,22,MUTED,width=305)+21
    box(60,765,1480,2,'#DCE5EC')
    text(60,784,takeaway,26,bold=True,width=1480)
    text(60,838,footnotes,16,MUTED,width=1420)
    text(1493,839,f'{number:02}',18,MUTED,width=60)
    s.notes_slide.notes_text_frame.text=notes
    im.save(OUT/f'slide_{number:02}.png')
    pdf.showPage()

slide(1,'Four heads generalize best to larger graphs',
    'Fixed architecture: 2 RT layers · node / pair widths 32 / 8 · 24,529 parameters · training seed 2',
    '01_graph_accuracy.png','68.2%','OOD graph accuracy\n4 heads · 16 steps',
    ['OOD mean at 16 steps:\n1 head: 39.2%\n2 heads: 60.1%\n8 heads: 61.3%',
     'At 81–100 nodes:\n4 heads: 32.0%\n8 heads: 15.7%'],
    'Small-graph accuracy is similar; the four-head advantage appears on unseen graph sizes.',
    '16-step limit. 1,000 held-out test graphs (8–16); 2,000 fresh ER graphs per other range. OOD mean: seven ranges, 25–100.',
    'Graph accuracy requires all eligible predecessor pointers in a graph to match the reference. Models trained on 8–24 nodes. All four checkpoints are validation-selected best.pt. New models were trained on the ETH cluster; the original 4-head baseline was trained on an RTX 2060. One training seed only: this is not a multi-seed architecture conclusion. Evaluation graph seed 2026. Baseline epoch 19; 1-head epoch 13; 2- and 8-head epoch 17. Source: comparison.json, job 10152.')

slide(2,'Latent convergence does not predict solution accuracy',
    'Convergence on unseen sizes (25–100 nodes), averaged equally across the seven size ranges',
    '02_convergence.png','13.6%','Converged at 48 steps\n2 heads',
    ['At 48 steps:\n2 heads: 13.6%\n1 head: 2.8%\n8 heads: 0.9%\n4 heads: 0.5%',
     'Yet four heads retain the highest OOD graph accuracy.'],
    'More stable internal states do not necessarily produce more correct predecessor trees.',
    'Converged: final latent relative residual < 0.001. Same graphs at every budget; existing early stopping remains enabled.',
    'These are maximum inference budgets, not guaranteed exact step counts. The convergence flag measures only latent-state stability. Solver damping and early stopping are unchanged. OOD percentages are macro averages across seven graph-size ranges, with 2,000 graphs each. At 48 steps OOD graph accuracy is 63.5% for 2 heads and 67.9% for 4 heads. Source: comparison.json, job 10152.')

slide(3,'Four heads preserve valid paths on the largest graphs',
    'Path validity and shortest-path optimality at 16 steps · unseen graph sizes only',
    '03_path_quality.png','100%','Valid paths\n4 heads · all OOD ranges',
    ['At 81–100 nodes:\nValid / optimal paths\n1 head: 90.9 / 70.3%\n2 heads: 81.3 / 76.4%\n4 heads: 100 / 97.5%\n8 heads: 98.7 / 93.9%'],
    'A valid path can still be suboptimal; path-level success is less strict than whole-graph accuracy.',
    'Valid: predicted parent chain follows real directed edges to the source. Denominator: reachable non-source targets. Y-axis: 65–101%.',
    'Both path metrics use all reachable non-source targets as denominator; optimal_path_rate is not conditional on validity. A valid path must reach the source through actual directed edges without a cycle. Optimal paths additionally match the reference shortest-path cost within numerical tolerance (rtol=1e-5, atol=1e-5). These figures are path-level rates, not the fraction of entire graphs with valid solutions. Four heads have 100% valid paths on every OOD range in this evaluation, but only 32% graph accuracy at 81–100 nodes. Source: comparison.json and sssp_model/path_metrics.py.')

if args.extended:
    activation_source=ROOT/'checkpoints/ood-sweep_10905/ood_sweep.json'
    precision_source=ROOT/'checkpoints/compare-precision_10775/comparison.json'
    activation=json.loads(activation_source.read_text())
    precision=json.loads(precision_source.read_text())
    relu_key=next(k for k in activation['results'] if 'head_comparison_baseline' in k)
    swiglu_key=next(k for k in activation['results'] if 'deep_swiglu' in k)
    relu=activation['results'][relu_key]
    swiglu=activation['results'][swiglu_key]
    assert activation['settings']['max_iter']==16
    assert precision['settings']['max_iter']==16 and not precision['settings']['early_stop']
    assert activation['settings']['graphs']==precision['settings']['graphs']==2000
    assert activation['settings']['seed']==precision['settings']['seed']==2026
    assert len(precision['results'])==9
    graph_count=sum(r['paired']['graphs'] for r in precision['results'])
    node_count=sum(r['paired']['eligible_nodes'] for r in precision['results'])
    changed=sum(r['paired']['changed_nodes'] for r in precision['results'])
    corrected=sum(r['paired']['corrected_nodes'] for r in precision['results'])
    regressed=sum(r['paired']['regressed_nodes'] for r in precision['results'])
    assert graph_count==17000 and node_count==814474 and changed==corrected==regressed==0
    assert precision['ood_mean']['fp32']==precision['ood_mean']['fp64']==relu['ood_mean']
    baseline_color=COLORS[4]
    swiglu_color=COLORS[2]

    def activation_diagram(text,box):
        text(70,244,'Only two feedforward blocks change in each RT layer',28,bold=True,width=1060)
        for x,heading,color,content in [
            (70,'ReLU baseline',baseline_color,'Node FF: 32 → 64 → 32\nPair FF: 8 → 16 → 8\n\nout(ReLU(value(x)))'),
            (610,'SwiGLU variant',swiglu_color,'Node FF: two 32 → 64 projections\nPair FF: two 8 → 16 projections\n\nout(SiLU(gate(x)) × value(x))')]:
            box(x,309,510,270,'#F1F6F8')
            box(x,309,510,5,color)
            text(x+22,331,heading,30,color,bold=True,width=465)
            text(x+22,388,content,23,width=465)
        text(70,607,'Hidden widths stay 64 / 16; outputs stay 32 / 8.',25,bold=True,width=1060)
        text(70,654,'Unchanged: attention, encoders, pair-message MLP, decoder,\nRMS pre-norm, residual scaling and solver.',24,MUTED,width=1060)

    slide(4,'SwiGLU replaces only the node and pair feedforwards',
        '4 heads · 2 RT layers · node / pair states 32 / 8 · same training recipe and seed 2',
        None,'29,041','SwiGLU parameters\nReLU: 24,529',
        ['+18.4% parameters\nfrom the new gates.',
         'Pair-message MLP and decoder retain ReLU.',
         'Fixed hidden widths; not a matched parameter budget.'],
        'The intervention adds SiLU-gated branches; all other architecture and training settings stay fixed.',
        '20 epochs · 5,000 fresh 8–24-node graphs / epoch · cosine LR + warmup · EMA 0.999 · 16 ± 6 training steps.',
        'SwiGLU is implemented in sssp_model/fprm.py as out(F.silu(gate(x)) * value(x)). It replaces node_ff and pair_ff in each of the two FixedPointRTLayer instances. Node projections: two Linear(32,64) branches, elementwise product, Linear(64,32). Pair projections: two Linear(8,16) branches, product, Linear(16,8). All Linear layers keep biases. Pair-message MLP and decoder still use ReLU. Parameter increase: 4,512 / 24,529 = 18.4%. Training recipe: seed 2, batch 8, 20 epochs, 5,000 fresh directed ER graphs per epoch, 8–24 nodes, AdamW, stablemax loss, clipping 1.0, cosine LR 1e-3 to 1e-5, warmup 0.1, EMA 0.999, 16±6 iterations, truncation 2. Same seed does not imply identical random draws or initial weights after changing the architecture. Baseline trained on RTX 2060; SwiGLU trained on ETH RTX 5060 Ti. Sources: fprm.py and deep_swiglu_seed2_20261209_090859/run.json.',
        section='RELU vs. SWIGLU',diagram=activation_diagram)

    fig,ax=plt.subplots(figsize=(10.6,4.9),layout='constrained')
    style(ax)
    ax.axvspan(-.3,1.5,color='#F0F4F8',zorder=0)
    for name,result,color in [('ReLU',relu,baseline_color),('SwiGLU',swiglu,swiglu_color)]:
        vals=[result['test' if s=='test_8-16' else s]['graph_acc']*100 for s in sizes]
        ax.plot(range(9),vals,color=color,marker='o',linewidth=3,label=name)
    ax.set_xticks(range(9),labels)
    ax.set_xlabel('Nodes per graph',labelpad=12)
    ax.set_ylabel('Whole-graph accuracy')
    ax.text(.5,5,'Training sizes',ha='center',fontsize=10,color=MUTED)
    ax.legend(loc='lower left',bbox_to_anchor=(.24,.02))
    fig.savefig(OUT/'05_activation_accuracy.png',dpi=240)
    plt.close(fig)
    delta=(swiglu['ood_mean']-relu['ood_mean'])*100
    slide(5,'ReLU generalizes better than SwiGLU in this run',
        'Validation-selected checkpoints · training seed 2 · identical evaluation graphs · 16-step limit',
        '05_activation_accuracy.png',f'−{abs(delta):.1f} pp','SwiGLU OOD change\n57.6% vs. 68.2%',
        ['Test accuracy (8–16):\nReLU: 99.5%\nSwiGLU: 99.3%',
         'At 81–100 nodes:\nReLU: 32.0%\nSwiGLU: 19.3%'],
        'SwiGLU fits familiar sizes well, but its extra parameters do not improve size generalization here.',
        'Job 10905 · 2,000 ER graphs per range · OOD mean: seven ranges, 25–100 nodes · one training seed.',
        f'Source: {activation_source.relative_to(ROOT)}. ReLU checkpoint epoch {relu["epoch"]}; SwiGLU epoch {swiglu["epoch"]}, selected on validation, not OOD. OOD means: ReLU {relu["ood_mean"]:.9f}; SwiGLU {swiglu["ood_mean"]:.9f}; difference {delta:.6f} percentage points. Largest range: ReLU 0.3200; SwiGLU 0.1925. At 81–100 nodes valid path rate is 1.0 versus 0.984104, and optimal path rate is 0.975361 versus 0.931030. Fixed hidden widths mean unequal parameter counts, and the training hardware differs. Do not generalize this single-seed result to all SwiGLU architectures. Evaluation uses the original early-stopping rule with a maximum of 16 iterations.',
        section='RELU vs. SWIGLU')

    def precision_diagram(text,box):
        box(70,242,1050,100,'#F1F6F8')
        text(94,258,'One trained ReLU checkpoint',31,bold=True,width=1000)
        text(94,305,'4 heads · 2 layers · 32 / 8 states · identical stored weights',24,MUTED,width=1000)
        for x,heading,color,content in [
            (70,'FP32 inference',baseline_color,'Original FP32 weights\nModel arithmetic in FP32'),
            (610,'FP64 inference',swiglu_color,'Same weights widened to FP64\nModel arithmetic in FP64')]:
            box(x,386,510,175,'#F1F6F8')
            box(x,386,510,5,color)
            text(x+22,408,heading,30,color,bold=True,width=465)
            text(x+22,467,content,23,width=465)
        text(70,602,'TF32 OFF · autocast OFF · exactly 16 inference steps',25,bold=True,width=1060)
        text(70,650,'Same inputs, labels and batches; early stopping OFF.\nExisting adaptive solver damping remains active.',24,MUTED,width=1060)

    slide(6,'Does higher inference precision fix OOD errors?',
        'Paired FP32 / FP64 evaluation of the best ReLU model · no retraining',
        None,'17,000','Identical test graphs\nfor both precisions',
        ['814,474 eligible\nnode predictions.',
         'Graph sizes: 8–100\nEvaluation seed: 2026',
         'Same stored FP32 data; FP64 cannot restore lost input precision.'],
        'This isolates inference arithmetic; it does not test the effect of training a model in FP64.',
        'Job 10775 · 1,000 held-out test graphs + 2,000 per other range · model weights and solver floats use the selected dtype.',
        f'Source: {precision_source.relative_to(ROOT)}. Original Deep ReLU seed-2 epoch-19 checkpoint, SHA256 {precision["checkpoint"]["sha256"]}. TF32 settings: {precision["precision"]["tf32"]}. Autocast disabled. Both runs use exactly 16 iterations, no early stopping, with unchanged adaptive solver damping. All floating-point model inputs, model parameters, latent states and solver control tensors use FP32 or FP64, respectively; discrete masks/indices stay bool/integer. FP64 weights are verified as exact widenings of the same FP32 weights. This cannot undo quantization in stored FP32 inputs or weights, or investigate numerical effects during training. Hardware: NVIDIA GeForce RTX 5060 Ti; PyTorch 2.14.1+cu130.',
        section='FP32 vs. FP64',diagram=precision_diagram)

    fig,ax=plt.subplots(figsize=(10.6,4.9),layout='constrained')
    style(ax)
    by_size={r['split']:r for r in precision['results']}
    ax.axvspan(-.3,1.5,color='#F0F4F8',zorder=0)
    for name,color,linestyle,marker in [('fp32',baseline_color,'-','o'),('fp64',swiglu_color,'--','s')]:
        vals=[by_size[s][name]['graph_acc']*100 for s in sizes]
        ax.plot(range(9),vals,color=color,linestyle=linestyle,marker=marker,
                markerfacecolor='white' if name=='fp64' else color,markersize=6,
                linewidth=2.3 if name=='fp64' else 3.5,label=name.upper())
    ax.set_xticks(range(9),labels)
    ax.set_xlabel('Nodes per graph',labelpad=12)
    ax.set_ylabel('Whole-graph accuracy')
    ax.text(.5,5,'Training sizes',ha='center',fontsize=10,color=MUTED)
    ax.legend(loc='lower left',bbox_to_anchor=(.24,.02))
    ax.text(3,36,'FP32 and FP64 curves overlap exactly',fontsize=13,color=MUTED)
    fig.savefig(OUT/'07_precision_accuracy.png',dpi=240)
    plt.close(fig)
    slide(7,'FP64 leaves every predecessor prediction unchanged',
        '17,000 paired graphs · 814,474 eligible node predictions · the plotted accuracy curves overlap exactly',
        '07_precision_accuracy.png','0','Changed predecessors\nFP32 → FP64',
        ['OOD graph accuracy:\nFP32: 68.2%\nFP64: 68.2%',
         'At 81–100 nodes:\n32.0% for both.',
         'No corrected or\nregressed predictions.'],
        'Inference rounding is unlikely to explain the observed OOD failures on these test graphs.',
        'Internal scores differ; predicted parents and path metrics match. This result does not rule out precision effects during training.',
        f'Source: {precision_source.relative_to(ROOT)}. Across all size ranges: {graph_count} paired graphs, {node_count} eligible nodes, {changed} changed nodes, {corrected} corrected nodes, {regressed} regressed nodes. Changed/corrected/regressed graph counts are also zero. Graph-accuracy OOD mean is 0.6821428571428572 for FP32 and FP64. Both achieve 0.32 graph accuracy on 81–100 nodes. Internal logits are not numerically identical; equality of argmax decisions is the finding. This evidence concerns inference on one trained checkpoint and the evaluated graph distribution; it does not establish stability for every graph or rule out training-precision effects.',
        section='FP32 vs. FP64')

if args.with_depth and not args.multi_seed:
    depth_source=ROOT/'checkpoints/ood-sweep_12460/ood_sweep.json'
    depth=json.loads(depth_source.read_text())
    baseline=next(r for k,r in depth['results'].items() if 'head_comparison_baseline' in k)
    four=next(r for k,r in depth['results'].items() if 'deep_4layers' in k)
    assert depth['settings']['max_iter']==16 and depth['settings']['graphs']==2000
    assert depth['settings']['seed']==2026
    assert baseline['ood_mean']==relu['ood_mean']
    delta=(four['ood_mean']-baseline['ood_mean'])*100
    fig,ax=plt.subplots(figsize=(10.6,4.9),layout='constrained')
    style(ax)
    ax.axvspan(-.3,1.5,color='#F0F4F8',zorder=0)
    for name,result,color in [('2 layers',baseline,COLORS[4]),('4 layers',four,COLORS[8])]:
        vals=[result['test' if s=='test_8-16' else s]['graph_acc']*100 for s in sizes]
        ax.plot(range(9),vals,color=color,marker='o',linewidth=3,label=name)
    ax.set_xticks(range(9),labels)
    ax.set_xlabel('Nodes per graph',labelpad=12)
    ax.set_ylabel('Whole-graph accuracy')
    ax.text(.5,5,'Training sizes',ha='center',fontsize=10,color=MUTED)
    ax.legend(loc='lower left',bbox_to_anchor=(.24,.02))
    fig.savefig(OUT/'08_depth_accuracy.png',dpi=240)
    plt.close(fig)
    slide(8,'Four layers give a small OOD gain over two layers',
        '4 heads · ReLU · node / pair states 32 / 8 · same training recipe and seed 2 · 16-step limit',
        '08_depth_accuracy.png',f'+{delta:.1f} pp','OOD graph accuracy\n69.5% vs. 68.2%',
        ['Test accuracy (8–16):\n4 layers: 99.8%\n2 layers: 99.5%',
         'At 81–100 nodes:\n4 layers: 31.8%\n2 layers: 32.0%',
         'Parameters:\n46,513 vs. 24,529'],
        'The gain is concentrated at 25–56 nodes; the largest graphs do not improve despite extra compute.',
        'Job 12460 · 2,000 identical ER graphs per range · OOD mean: 25–100 · one training seed; gain needs multi-seed confirmation.',
        f'Source: {depth_source.relative_to(ROOT)}. Both checkpoints selected at epoch 19 on validation. Four-layer configuration differs from the original Deep model only in num_layers (2 to 4). Same ReLU activation, widths 32/8, 4 heads, seed 2, 20 epochs, batch 8, 5,000 fresh training graphs of 8–24 nodes per epoch, cosine LR and warmup, EMA 0.999, training loops 16±6, truncation 2. Parameter counts: 24,529 and 46,513 (+89.6%). Four layers per iteration doubles the number of RT-layer applications relative to two at the same iteration budget; this is not an equal-compute comparison. Original baseline trained on RTX 2060; four-layer run on ETH RTX 5060 Ti. OOD means: {baseline["ood_mean"]:.9f} and {four["ood_mean"]:.9f}; gain {delta:.6f} percentage points. Four layers improve graph accuracy for 25–56 nodes and are slightly worse in all ranges from 57–100 nodes. Four-layer test accuracy: 0.998 versus 0.995. Original slide 1 refers to the head-only ablation at fixed depth, not this later depth experiment. One seed does not establish a robust architecture ranking.',
        section='2 vs. 4 RT LAYERS')

if args.multi_seed:
    old_source=ROOT/'checkpoints/depth_seed_comparison/two_layers_reference.json'
    old=json.loads(old_source.read_text())
    new=json.loads((ROOT/'checkpoints/ood-sweep_12562/ood_sweep.json').read_text())
    seed2=json.loads((ROOT/'checkpoints/ood-sweep_12460/ood_sweep.json').read_text())
    for key in ('sizes','graphs','seed','max_iter'):
        assert old['settings'][key]==new['settings'][key]==seed2['settings'][key]
    two=[next(v for k,v in old['results'].items() if f'\\deep\\seed{s}\\best.pt' in k) for s in range(3)]
    four=[next(v for k,v in (new if s<2 else seed2)['results'].items()
               if f'4layers_relu_seed{s}_' in k) for s in range(3)]
    means=[statistics.mean(r['ood_mean']*100 for r in group) for group in (two,four)]
    deviations=[statistics.stdev(r['ood_mean']*100 for r in group) for group in (two,four)]
    gains=[(four[s]['ood_mean']-two[s]['ood_mean'])*100 for s in range(3)]
    fig,ax=plt.subplots(figsize=(10.6,4.9),layout='constrained')
    style(ax)
    ax.axvspan(-.3,1.5,color='#F0F4F8',zorder=0)
    for name,group,color in [('2 layers',two,COLORS[4]),('4 layers',four,COLORS[8])]:
        values=[[r['test' if s=='test_8-16' else s]['graph_acc']*100 for r in group] for s in sizes]
        avg_values=[statistics.mean(v) for v in values]
        sd=[statistics.stdev(v) for v in values]
        ax.fill_between(range(9),[max(0,m-d) for m,d in zip(avg_values,sd)],
                        [min(100,m+d) for m,d in zip(avg_values,sd)],color=color,alpha=.13,linewidth=0)
        ax.plot(range(9),avg_values,color=color,marker='o',linewidth=3,label=name)
    ax.set_xticks(range(9),labels)
    ax.set_xlabel('Nodes per graph',labelpad=12)
    ax.set_ylabel('Graph accuracy (mean across seeds)')
    ax.text(.5,5,'Training sizes',ha='center',fontsize=10,color=MUTED)
    ax.legend(loc='lower left',bbox_to_anchor=(.24,.02))
    fig.savefig(OUT/'08_depth_multiseed.png',dpi=240)
    plt.close(fig)
    slide(8,'Four layers improve the mean, but gains depend on seed',
        'Seeds 0, 1, 2 · 4 heads · ReLU · widths 32 / 8 · same training recipe · 16-step limit',
        '08_depth_multiseed.png',f'+{means[1]-means[0]:.1f} pp','Mean OOD gain\n67.5% vs. 61.1%',
        [f'OOD mean ± seed SD:\n2 layers: {means[0]:.1f} ± {deviations[0]:.1f}%\n4 layers: {means[1]:.1f} ± {deviations[1]:.1f}%',
         f'Per-seed OOD change:\nSeed 0: +{gains[0]:.1f} pp\nSeed 1: −{abs(gains[1]):.1f} pp\nSeed 2: +{gains[2]:.1f} pp'],
        'Four layers win in 2 of 3 seeds; the mean gain is driven by seed 0. More seeds are needed.',
        'Bands: ±1 sample SD, not confidence intervals. Same 2,000 graphs / range. Parameters: 24,529 → 46,513. Training hardware differs.',
        'Sources: checkpoints/depth_seed_comparison/two_layers_reference.json (original committed two-layer sweep, revision '+old['source_revision']+'), ood-sweep_12562 (4-layer seeds 0/1), ood-sweep_12460 (4-layer seed 2). Evaluation settings match: 2,000 graphs per range, seed 2026, 16 maximum steps. OOD means equally weight seven ranges 25–100. Two-layer per-seed OOD accuracies: '+str([r['ood_mean'] for r in two])+'. Four-layer accuracies: '+str([r['ood_mean'] for r in four])+'. Sample standard deviation across the three independent training seeds uses ddof=1. Shaded bands show per-size seed SD, not confidence intervals. Same numerical training-seed labels do not imply identical initialization after changing depth. Two layers trained on RTX 2060; four layers on ETH RTX 5060 Ti, so hardware/software are not fully controlled. All models are validation-selected best.pt. The model applies twice as many RT layers per iteration and has 89.6% more parameters. A statistically reliable architecture benefit is not established by these three seeds. The previous single-seed claim of no gain at the largest sizes should not be applied to this multi-seed mean comparison.',
        section='2 vs. 4 RT LAYERS / THREE SEEDS')

prs.save(OUT/f'{DECK_NAME}.pptx')
pdf.save()
print(OUT)
print(f'Created {len(prs.slides)}-slide PowerPoint, PDF, chart PNGs and slide previews.')
