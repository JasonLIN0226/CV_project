"""Plot paired forecast differences and retention at matched physical delays."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scripts.aggregate_results import sparse_targets_report as R

G,OUT = R.G,R.OUT


def main():
    data = G.read(OUT/"interactions.json")
    assert data["script"]==G.sha(Path(__file__).with_name("sparse_targets_interaction.py"))
    blue,green,gray,ink,grid = "#335EA3","#007E68","#53677B","#14273E","#D9E2E9"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":ink,
                         "axes.labelcolor":ink,"xtick.color":gray,"ytick.color":ink})
    fig = plt.figure(figsize=(13.5,6.5),dpi=145)
    def label(x,y,text,size=11,c=ink,bold=False,align="left"):
        fig.text(x,y,text,fontsize=size,color=c,fontweight="bold" if bold else "normal",va="center",ha=align)
    def divider(y):
        fig.add_artist(Line2D([.042,.955],[y,y],transform=fig.transFigure,c=grid,lw=1))
    label(.042,.941,"The better training target depends on how the selector starts",20,ink,True)
    label(.042,.873,"PushT with visual distractors     /     16 sampled paths     /     Two memory slots     /     Same frozen world model",12,gray)
    divider(.829)
    label(.042,.767,"Forecast error at the final query",14,ink,True)
    label(.042,.708,"Observed-future MSE minus imitation MSE, paired 95% intervals",10,gray)
    label(.624,.767,"Does the cue survive the wait?",14,ink,True)
    label(.624,.708,"Fraction of histories retaining the early display",10,gray)
    ax = fig.add_axes([.174,.218,.393,.406])
    plot = fig.add_axes([.668,.218,.277,.406])
    for axes in (ax,plot):
        axes.tick_params(length=0,pad=7)
        for s in axes.spines.values():
            s.set_visible(False)
        axes.set_axisbelow(True)
    ax.set(xlim=(-.048,.048),ylim=(-.7,6.7),xticks=[-.04,-.02,0,.02,.04],yticks=[6,5,4,2,1,0],
           yticklabels=["Native","Static +192","Changing +192"]*2)
    ax.axvline(0,c=gray,lw=1)
    ax.grid(axis="x",color=grid,lw=.6)
    ax.axhline(3,c=grid,lw=1)
    label(.042,.652,"SUPERVISED START",9,gray,True)
    label(.042,.425,"RANDOM START",9,gray,True)
    label(.174,.14,"←  Observed better",10,green,True)
    label(.567,.14,"Imitation better  →",10,blue,True,"right")
    for a,(arm,title) in enumerate([("mixed16","Supervised"),("cold16","Random")]):
        for j,t in enumerate(("native","static","changing")):
            stat = data["summary"][arm]["loss"][t]
            pos = 6-4*a-j
            v = stat["mean"]
            c = gray if np.prod(stat["ci"])<0 else (blue if v>0 else green)
            ax.plot(stat["ci"],[pos,pos],lw=2,c=c)
            ax.scatter([v],[pos],s=62,c=c,edgecolors="white",lw=.7,zorder=4)
        for k,(method,color) in enumerate(zip(["observed","imitation"],[green,blue])):
            rates = [100*np.mean([r[t][method]["hit"] for r in data["raw"][arm]]) for t in ("static","changing")]
            xx = np.array([0,1])+a*2.2
            plot.plot(xx,rates,lw=2.3,marker="o",color=color,markersize=6)
            for i,v in enumerate(rates):
                top = (i==0 and k==1) or (i==1 and k==0)
                y = v+1.8 if top else v-2.0
                dx = -.17 if a==1 and k==0 and i==0 else 0
                plot.text(xx[i]+dx,y,f"{v:.1f}%",ha="center",va="center",color=color,fontsize=9,fontweight="bold")
    plot.set(ylim=(74,103),yticks=[80,90,100],xlim=(-.42,3.64),xticks=[0,1,2.2,3.2],
             xticklabels=["Static","Changing","Static","Changing"])
    plot.yaxis.set_major_formatter(lambda x,pos:f"{x:.0f}%")
    plot.grid(axis="y",c=grid,lw=.75)
    plot.axvline(1.60,c=grid,lw=.8)
    label(.731,.14,"Supervised start",10,ink,True,"center")
    label(.882,.14,"Random start",10,ink,True,"center")
    label(.68,.653,"●   Observed",10,green,True)
    label(.822,.653,"●   Imitation",10,blue,True)
    divider(.096)
    label(.042,.049,"32 development families and three fixed seed pairs. The four-path CPU comparison was inconclusive. The 192 extra steps hold the robot still.",10,gray)
    fig.savefig(OUT/"targets.png",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
