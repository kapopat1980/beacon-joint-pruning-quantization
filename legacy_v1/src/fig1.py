import os
import matplotlib; matplotlib.use('Agg')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams['font.family']='DejaVu Sans'
fig,ax=plt.subplots(figsize=(10,3.4)); ax.set_xlim(0,100); ax.set_ylim(0,34); ax.axis('off')
def box(x,y,w,h,t,fc='#eef4fc',ec='#257de0',fs=7.0,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.4,rounding_size=1.2',fc=fc,ec=ec,lw=1.2))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,color='#191919',fontweight='bold' if bold else 'normal')
def arr(x1,y1,x2,y2): ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',color='#555',lw=1.1))
box(1,20,13,9,'Pre-trained\nFP32 model\n+ a few thousand\ntraining samples',fc='#f4f4f4',ec='#888')
box(17.5,24,17.5,7.5,'① BN folding,\nper-channel MSE steps,\n8-bit activation scales')
box(17.5,12.5,17.5,7.5,'② Taylor channel\nsaliency ranking\n(Eq. 4)')
box(38,16.5,20,12,'③ Joint sensitivity table\nΔₗ(r, b) = increase in\nprediction flips + λ·KL\nfor every layer l, keep\nratio r, bit-width b')
box(61,16.5,20,12,'④ Coupled DP over (layer,\nprev. keep ratio, budget)\n→ true size ≤ M;  context\nrefinement + measured\nselection on held-out set',fc='#e7f0fb')
box(84,16.5,15.5,12,'⑤ Distillation-aware\nQAT recovery\n(CE + T²·KL, T=4)',fc='#e9f8f4',ec='#00b894')
box(61,1,38.5,9,'Deployed compact model:\nfewer channels (lower MACs and latency on INT8 kernels)\n+ per-layer 2–8-bit weights, 8-bit activations',fc='#fff6ec',ec='#f47230',fs=6.8)
box(17.5,1,38,9,'Memory budget M = Σ Sₗ(0,0,B)\nlayer cost Sₗ = κₗ·κₗ₋₁·kₗ·bₗ + 64·κₗ  (Eq. 1)',fc='#f4f4f4',ec='#888',fs=6.8)
arr(14.5,25,17.5,27); arr(14.5,24,17.5,16.5); arr(35.5,27,38,24); arr(35.5,16.5,38,20); arr(58.5,22.5,61,22.5); arr(81.5,22.5,84,22.5)
arr(91.5,16.3,91.5,10.5); arr(50,10.5,66,16.3)
fig.savefig(os.path.join(ROOT, 'figures', 'fig1_pipeline.png'),dpi=300,bbox_inches='tight'); print('ok')
