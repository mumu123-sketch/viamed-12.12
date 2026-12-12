"""Rebuild the manuscript's vector figures from the included aggregate counts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'figures'
OUT.mkdir(exist_ok=True)
r = json.loads((HERE / 'replay.json').read_text())
p = r['by_policy']
v = p['viamed_v3']
navy, teal, copper, grey, pale = '#183549', '#006D65', '#AC512B', '#526C7A', '#DCE6E9'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.6, 'text.color': navy,
                     'axes.labelcolor': navy, 'xtick.color': grey, 'ytick.color': navy,
                     'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.spines.left': False, 'axes.spines.bottom': False})
def save(fig, name):
    fig.savefig(OUT / (name + '.pdf'), metadata={'CreationDate': None})
    plt.close(fig)

# One illustrated history, distinct from the observational counts.
f, a = plt.subplots(figsize=(6.35, 2.18))
a.set(xlim=(0,6.35),ylim=(0,2.18))
a.axis('off')
f.subplots_adjust(0,0,1,1)
def box(x,y,w,h,fc,title,detail,color):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.014,rounding_size=0.06',facecolor=fc,edgecolor='none'))
    a.text(x+.1,y+h-.10,title,va='top',weight='bold',color=color,fontsize=8.7)
    a.text(x+.1,y+h-.29,detail,va='top',fontsize=8.1,linespacing=1.38)
box(.02,.53,2.16,1.12,'#EAF0F3','Shared decision history','Both results reviewed\nExcursion identified\nContext reviews complete\nPlan inconsistent',navy)
for y,t,s,col,fc in [(1.57,'A11   Update the plan','Ready to finish on the next action',teal,'#DEF2EE'),
                      (.84,'C01   Repeat a completed review','Still open, plan remains inconsistent',navy,'#EAF0F3'),
                      (.11,'A13   Finish prematurely','Closed without a qualified ending',copper,'#FBECE5')]:
    box(3.05,y,3.23,.51,fc,t,s,col)
    a.annotate('',(3.01,y+.255),(2.20,1.09),arrowprops={'arrowstyle':'->','color':col,'lw':1.2})
save(f, 'choices')

branches = ['clean','assessment_correction','disposition_correction','omitted_evidence_completion']
keys=['00','01','10','11']
ns = [v['clean']['pattern_'+k] for k in keys]
grid = [[arm[b].get('completed_'+k,0) for k in keys] for arm,b in [(p['sft'],'clean')]+[(v,b) for b in branches]]
f,a=plt.subplots(figsize=(6.35,2.52))
f.subplots_adjust(.32,.04,.99,.80)
colors=LinearSegmentedColormap.from_list('completion',['#F0F5F6','#92CCC1','#00665F'])
a.imshow([[c/n for c,n in zip(row,ns)] for row in grid],vmin=0,vmax=1,cmap=colors,aspect='auto')
a.set_xticks(range(4),[f'{name}\n(n = {n})' for n,name in zip(ns,['Neither','Second only','First only','Both'])])
a.set_yticks(range(5),['Ordinary  /  SFT','Ordinary  /  ViaMed','Judgment  /  ViaMed','Plan  /  ViaMed','Missing review  /  ViaMed'])
a.tick_params(length=0,pad=6)
a.xaxis.tick_top()
for i,row in enumerate(grid):
    for j,c in enumerate(row):
        a.text(j,i,f'{c}  ({100*c/ns[j]:.0f}%)',color='white' if c/ns[j]>.67 else navy,ha='center',va='center',fontsize=8.4)
for j in range(3): a.axvline(j+.5,lw=2,color='white')
for i in range(4): a.axhline(i+.5,lw=2 if i else 4,color='white')
save(f,'patterns')

def stacks(rows,labels,names,colors,filename,height):
    f,a=plt.subplots(figsize=(6.35,height))
    f.subplots_adjust(left=.25,right=.955,top=.76,bottom=.18)
    a.set(xlim=(0,100),ylim=(len(rows)-.5,-.5))
    a.set_yticks(range(len(rows)),labels)
    a.set_xticks(range(0,101,25),[f'{x}%' for x in range(0,101,25)])
    a.tick_params(length=0,pad=5)
    for i,row in enumerate(rows):
        start=0
        for j,n in enumerate(row):
            width=100*n/sum(row)
            a.barh(i,width,left=start,height=.68,color=colors[j],label=names[j] if i==0 else None)
            if n:
                a.text(start+width/2,i,str(n),ha='center',va='center',color='white' if colors[j]!=pale else navy,weight='bold',fontsize=8.2)
            start+=width
    f.legend(ncol=3,loc='upper center',bbox_to_anchor=(.53,1),frameon=False,handlelength=1.3,fontsize=8.3)
    save(f,filename)

om=v['omitted_evidence_completion']
rows=[[om.get(prefix+'_'+end,0) for end in ['completed','premature','truncated']] for prefix in ['ever','never']]
assert [sum(row) for row in rows]==[158,142]
stacks(rows,['Reached eligibility','Never eligible'],['Completed','Premature ending','Action limit'],[teal,copper,pale],'eligibility',1.62)
train=r['training']
roots=['clean','category_control_non_elevated']+branches[1:]
rows=[[train[b][key] for key in ['zero','mixed','all_success']] for b in roots]
assert [sum(row) for row in rows]==[55,12,21,20,20]
stacks(rows,['Ordinary','No-excursion control','Judgment','Plan','Missing review'],['All failed','Mixed outcomes','All succeeded'],[copper,teal,pale],'groups',2.38)
