"""Generate original vector figures from aggregate development and training counts."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

root = Path(__file__).resolve().parent.parent
log = json.loads((root/'analysis/replay.json').read_text(encoding='utf-8'))
via = log['by_policy']['viamed_v3']
tr = log['training']['all']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42})
ink,teal,rust,muted,grid = '#142E42','#006F66','#A3401B','#455E70','#C7D3DB'
light,green,orange = '#EBF0F5','#DCF2EC','#FCEDE4'
out = root/'figures'
out.mkdir(exist_ok=True)
def canvas(w,h):
    fig=plt.figure(figsize=(w/72,h/72))
    a=fig.add_axes((0,0,1,1),xlim=(0,w),ylim=(h,0))
    a.axis('off')
    return fig,a
def label(x,y,s,z=8,col=ink,bold=False,align='left'):
    t=a.text(x,y,s,ha=align,va='center',fontsize=z,color=col,weight='bold' if bold else 'normal')
    return t
def panel(x,y,w,h,fc,edge='none',radius=3):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={radius}',fc=fc,ec=edge,lw=.65))
def rule(x,y,x1,y1,c=grid,width=.7):
    a.plot([x,x1],[y,y1],c=c,lw=width,solid_capstyle='butt')
def arrow(x,y,x1,y1,c=muted):
    a.add_patch(FancyArrowPatch((x,y),(x1,y1),lw=.95,color=c,arrowstyle='-|>',mutation_scale=8,shrinkA=.2,shrinkB=.2))
def save(name):
    fig.canvas.draw()
    for t in a.texts:
        b=t.get_window_extent()
        assert b.x0>=0 and b.x1<=fig.bbox.xmax and b.y0>=0 and b.y1<=fig.bbox.ymax,t.get_text()
    fig.savefig(out/(name+'.pdf'),metadata={'CreationDate':None})
    plt.close(fig)

fig,a=canvas(513,174)
label(1,7,'A   Training',9,ink,True)
label(75,7,'One patient and one starting history per update',8,muted)
rule(0,16,513,16)
panel(.5,24,109,86,light)
label(8,36,'Starting policy',8.6,ink,True)
label(8,52,'Qwen3-4B after SFT')
label(8,71,'8 sampled paths')
label(8,84,'Up to 24 actions')
label(8,98,'Recorded evidence')
for i,(head,body,fc,col) in enumerate([
    ('Outcome','Compare endings within the group',light,ink),
    ('Boundary','Penalize premature closure',orange,rust),
    ('Local pairs','Rank actions at one shared history',green,teal)]):
    y=24+31*i
    panel(128,y,232,24,fc)
    label(135,y+12,head,8.2,col,True)
    label(197,y+12,body,8)
    arrow(110,67,126,y+12,col)
    arrow(361,y+12,378,67,col)
panel(380,24,132,86,'white',ink)
label(388,37,'Policy update',8.8,ink,True)
label(388,54,'Combine the three losses')
label(388,67,'with the SFT reference KL.')
rule(388,77,503,77)
label(388,91,f"{tr['roots']} updates",8.2,teal,True)
label(388,102,f"{tr['pairs']:,} action pairs",8,teal)
label(128,121,'Pair sources',8,teal,True)
label(188,121,'A valid continuation and sampled errors',8,muted)
rule(0,132,513,132)
label(1,144,'B   Evaluation',9,ink,True)
label(86,144,'No witness, action mask or safety controller',8,muted)
for x,w,s in [(0,119,'Visible case + history'),(139,114,'Trained policy'),(273,109,'Score all 22 actions'),(402,110,'Take the top action')]:
    panel(x+.6,153,w-1,20,green if x==139 else light)
    label(x+w/2,163,s,8,teal if x==139 else ink,x==139,'center')
    if x: arrow(x-18,163,x-2,163)
save('training')

