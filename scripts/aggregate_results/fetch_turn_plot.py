"""Summarize robot calibration, optimal late information and matched deployment."""
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scripts.aggregate_results.fetch_turn import OUT,WORK


def load(key):
    return json.loads((OUT/(key+".json")).read_text())


def figure():
    data = load("camera_scores")
    scores = data["stats"]
    native = load("scores_30_10")["stats"]
    inputs = load("camera")
    angles = {w:d for i,w,t,_,d,_ in inputs["measurements"] if i==0 and t==4}
    blue,green,grey,orange = "#315BA5","#00826B","#617389","#BC541B"
    ink,rule = "#14273E","#D9E2E9"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":ink,
                         "axes.labelcolor":ink,"xtick.color":grey,"ytick.color":ink})
    fig = plt.figure(figsize=(14,8),dpi=160)
    def put(x,y,text,size=11,color=ink,bold=False,ha="left"):
        fig.text(x,y,text,fontsize=size,color=color,fontweight="bold" if bold else "normal",ha=ha,va="center")
    def line(x1,x2,y):
        fig.add_artist(Line2D([x1,x2],[y,y],transform=fig.transFigure,c=rule,lw=1))
    put(.04,.947,"What the robot can learn before delivery",23,ink,True)
    put(.04,.894,"FetchPush-v4  /  modified two-stage delivery     •     48 development fixtures     •     18 hidden configurations per fixture",12,grey)
    line(.04,.96,.855)
    put(.04,.811,"1     Same command, different loads",14,blue,True)
    put(.56,.811,"2     Choose what to keep before seeing the goal",14,blue,True)
    for j,(w,label) in enumerate(zip([0,4,8],["Corner A","Center","Opposite corner"])):
        x = .04+j*.161
        ax = fig.add_axes([x,.59,.15,.184])
        ax.imshow(plt.imread(WORK/f"rgb_{w}_4.png"))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():sp.set_color(rule)
        put(x+.075,.563,label,10,grey,ha="center")
        put(x+.075,.531,f"{angles[w]:+.1f}°",13,ink,True,"center")
    for j,(a,b) in enumerate([("Calibrate","Observe eight earlier pushes from two sides."),
                                ("Remember","Store two records or update two bytes of state."),
                                ("Deliver","See the target pose and choose the initial push."),
                                ("Feedback","Reactive policies can revise the plan at tick six.")]):
        put(.56,.736-.060*j,a,11,ink,True)
        put(.652,.736-.060*j,b,10.5)
    put(.56,.514,"One simulated probe. The load labels are for the viewer.",9.5,grey)
    line(.04,.96,.478)
    put(.04,.431,"3     Delivery success on development fixtures",14,blue,True)
    labels = ["Recent geometry","Live correction","Perfect information after six ticks","Two camera records","Two-byte recurrent state","All eight camera records","Perfect information at the start"]
    records = [native[k] for k in ("recent","react","late_state")]+[scores[k] for k in ("project","gru","full")]+[native["state"]]
    ax = fig.add_axes([.274,.109,.35,.28])
    for j,(v,c) in enumerate(zip(records,[grey,grey,orange,green,green,blue,orange])):
        mean = v["mean"]*100
        a,b = np.array(v["ci"])*100
        ax.plot([a,b],[j,j],c=c,lw=2)
        ax.scatter(mean,j,c=c,s=44,edgecolor="white",lw=.7,zorder=3)
        ax.text(b+1,j,f"{mean:.1f}%",va="center",color=c,fontweight="bold",fontsize=10)
    ax.set(yticks=np.arange(7),yticklabels=labels,ylim=(6.6,-.6),xticks=[40,50,60,70,80],xlim=(40,81))
    ax.xaxis.set_major_formatter(lambda x,pos:f"{x:.0f}%")
    ax.grid(axis="x",c=rule);ax.set_axisbelow(True);ax.tick_params(length=0,labelsize=10,pad=7)
    for sp in ax.spines.values():sp.set_visible(False)
    lift = scores["project_vs_late"]
    put(.662,.361,f"+{100*lift['mean']:.2f} points",20,green,True)
    put(.662,.311,"Two records beat even perfect information",11)
    put(.662,.279,"that arrives after the first stroke.",11)
    put(.662,.223,"A compact recurrent state performs similarly.",11)
    put(.662,.19,"The gain establishes the value of early",11)
    put(.662,.157,"evidence under this timing and action menu.",11)
    put(.04,.033,"Bars show paired-family bootstrap intervals for each rate. The orange points grant privileged knowledge. All calibration trials start from reset fixtures.",9.5,grey)
    fig.savefig(OUT/"camera.png",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    figure()
