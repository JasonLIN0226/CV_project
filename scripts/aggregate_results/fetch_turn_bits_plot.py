"""Compare delivery success and the size of lossless message sets."""
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from scripts.aggregate_results.fetch_turn import OUT


def file(name):
    return json.loads((OUT/(name+".json")).read_text())


def main():
    blue,green,gray,orange = "#335EA3","#007E68","#53677B","#A34819"
    ink,grid = "#14273E","#D9E2E9"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":ink,
                         "axes.labelcolor":ink,"xtick.color":gray,"ytick.color":ink})
    fig = plt.figure(figsize=(13.4,6.7),dpi=140)
    def label(x,y,text,size=11,c=ink,bold=False):
        fig.text(x,y,text,fontsize=size,color=c,fontweight="bold" if bold else "normal",va="center")
    def divider(y):
        fig.add_artist(Line2D([.04,.96],[y,y],transform=fig.transFigure,c=grid,lw=1))
    label(.04,.94,"What does a robot need to remember about eight packages?",20,ink,True)
    label(.04,.875,"64 calibration pushes     /     24 persistent bits     /     Package and target pose revealed after the final write",12,gray)
    divider(.83)
    label(.04,.774,"One correction reduces the memory needed",13,blue,True)
    label(.535,.774,"Success with the same correction opportunity",13,blue,True)
    label(.04,.718,"Minimum codes for lossless decisions with a known fixture",10.5,gray)
    label(.535,.718,"Three bits per package give eight possible codes.",10.5,gray)
    ax = fig.add_axes([.083,.295,.38,.355])
    ax.axvspan(3.5,8.5,color="#EDFAF5",zorder=0)
    ax.axvline(8.5,color=green,lw=1,ls="--")
    hist = file("capacity")["stats"]
    x = np.arange(4,16)
    for j,(name,style,title) in enumerate([("committed",blue,"Commit to both strokes"),("corrected",green,"Correct at tick six")]):
        vals = [hist[name]["messages"].get(str(i),0) for i in x]
        ax.bar(x+(j-.5)*.4,vals,width=.36,color=style,label=title)
    ax.set(xticks=x,yticks=[0,4,8,12,16],ylim=(0,17),xlim=(3.5,15.5),xlabel="Codes needed per package",ylabel="Fixtures")
    ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,-.42),ncol=2,fontsize=9.5)
    ax.grid(axis="y",color=grid,linewidth=.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    measurements = file("decision")["stats"]
    ideal = file("three_bits")["stats"]
    records = [
        ("No memory",measurements["empty"]["rate"],gray),
        ("GRU",measurements["gru"]["rate"],blue),
        ("Response filter",measurements["filter"]["rate"],blue),
        ("Ideal three-bit code",ideal["total"],orange),
        ("Perfect state",ideal["perfect"],orange)]
    dots = fig.add_axes([.675,.295,.28,.355])
    for i,(name,m,c) in enumerate(records):
        lo,hi = 100*np.array(m["ci"])
        u = m["mean"]*100
        dots.plot([lo,hi],[i,i],color=c,linewidth=2)
        dots.scatter(u,i,s=54,color=c,edgecolor="white",lw=1,zorder=3)
        dots.text(hi+.65,i,f"{u:.2f}%",va="center",color=c,fontweight="bold")
    dots.set(yticks=np.arange(5),yticklabels=[k[0] for k in records],xlim=(48,81),ylim=(4.5,-.5),xticks=[50,55,60,65,70,75,80],xlabel="Delivery success")
    dots.xaxis.set_major_formatter(lambda z,p:f"{z:.0f}%")
    dots.grid(axis="x",color=grid,linewidth=.7)
    dots.set_axisbelow(True)
    dots.tick_params(length=0,pad=6)
    for sp in dots.spines.values():
        sp.set_visible(False)
    label(.542,.178,"Orange estimates grant privileged knowledge of the fixture.",9.7,orange)
    divider(.139)
    label(.04,.096,"With one correction, eight codes suffice for 38 of 48 fixtures. The best three-bit code loses only 14 of 6,315 attainable successes.",11,ink,True)
    label(.04,.046,"Modified FetchPush-v4. Separate three-bit states, one per package. Intervals resample development fixtures. Controllers use measured turn angles.",9.5,gray)
    fig.savefig(OUT/"capacity.png",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
