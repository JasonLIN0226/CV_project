"""Held-out task success and paired fixture differences for the G2 study."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
scores = json.loads((root/'results.json').read_text())
rival = next(k for k in scores['primary'] if k!='fixed_regret')
assert rival=='warm_imitation'
rate = {k:v['success'] for k,v in scores['fits'].items()} | scores['controls']
main='future_regret'
ink, soft, green, blue, gray = '#142A40','#516174','#007A66','#38659E','#7A8490'
rows = [
 (main,'Fitted future regret',green),
 ('fixed_regret','Same estimator, fixed pair',blue),
 (rival,'Neural full-history imitation',blue),
 ('warm_exact_regret','Neural exact regret',blue),
 ('warm_sample40','Neural sampled regret (40)',blue),
 ('warm_exact_brier','Neural forecast error',blue),
 ('dp','Model-based planner',gray),
 ('peak','Peak rule',gray),
 ('coverage','Coverage rule',gray)]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':soft,
                     'xtick.color':soft,'ytick.color':ink})
fig=plt.figure(figsize=(12,6.55),dpi=160,facecolor='white')
fig.text(.044,.928,'Does accounting for future evictions help the robot?',size=19,weight='bold')
fig.text(.044,.873,'Modified FetchSlide    /    Two retained bytes    /    64 new physical setups    /    One irreversible loading choice',color=soft,size=11)
a=fig.add_axes((.29,.212,.286,.545))
b=fig.add_axes((.656,.212,.205,.545))
fig.text(.044,.793,'Memory policy',weight='bold',size=11)
fig.text(.29,.793,'Task success',weight='bold',size=11)
fig.text(.656,.793,'Fitted future regret minus row, in points',weight='bold',size=11)
for ax in [a,b]:
    ax.set_ylim(8.6,-.6)
    ax.set_yticks([])
    ax.tick_params(length=0,pad=5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis='x',color='#E2E9EE',lw=.85)
    ax.set_axisbelow(True)
    ax.axhline(5.5,color='#D3DAE1',lw=1)
a.set_xlim(0,90)
a.set_xticks([0,20,40,60,80],[f'{i}%' for i in [0,20,40,60,80]])
b.set_xlim(-12,30)
b.set_xticks([-10,0,10,20,30],['−10','0','+10','+20','+30'])
b.axvline(0,color=ink,lw=1)
for i,(k,label,color) in enumerate(rows):
    val=rate[k]*100
    fig.text(.044,.212+.545*(8.6-i)/9.2,label,va='center',size=10.5,weight='bold' if not i else 'normal',color=ink if i else green)
    a.barh(i,val,height=.46,color=color)
    a.text(val+1.5,i,f'{val:.1f}%',va='center',size=10,color=ink)
    if i==0:
        b.text(0,i,'  Reference',color=green,va='center',weight='bold')
        continue
    lo,mu,hi=[100*scores['paired'][k][v] for v in ('low','delta','high')]
    b.plot([lo,hi],[i,i],lw=2,color=color)
    b.scatter(mu,i,color=color,s=26,zorder=5)
    b.text(31.6,i,f'{mu:+.1f}  [{lo:+.1f}, {hi:+.1f}]',va='center',size=9.1,clip_on=False)
fig.text(.044,.093,'Each setup contributes 128 inventories. Paired 95% intervals resample the 64 setups across methods and fixed neural seeds.',color=soft,size=10)
fig.text(.044,.047,'Positive differences favor fitted future regret. The bottom three rows are planning and rule controls. Full results include all trained policies.',color=soft,size=9.5)
fig.savefig(root/'comparison.png',bbox_inches='tight',pad_inches=.2,facecolor='white')
