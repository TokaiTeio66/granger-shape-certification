"""Budget exponents and finite-pool divergences for the three-lag example."""
import csv, os
from pathlib import Path
from fractions import Fraction as F
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from panel_export import export_plate
import numpy as np

BASE=Path(__file__).resolve().parent
STEM="paircost"
with (BASE/"divergence.csv").open(encoding="utf-8") as f:
    data=list(csv.DictReader(f))

def curve(p,null):
    r=[v for v in data if v["p"]==p and v["null"]==null]
    x=np.array([int(v["log2_N"]) for v in r])
    y=np.array([float((F(v["lower"])+F(v["upper"]))/2) for v in r])
    if np.any(y<=0) or np.any(np.diff(x)<=0):
        raise ValueError("log scale requires positive divergences on an ordered grid")
    return x,y

mpl.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["DejaVu Sans"],
    "font.size":8,"axes.labelsize":8.2,"axes.titlesize":8.5,
    "mathtext.fontset":"dejavusans","pdf.fonttype":42,
    "svg.fonttype":"none","svg.hashsalt":STEM,
    "axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#7c8792","axes.linewidth":.54,
    "xtick.major.width":.53,"ytick.major.width":.53,
    "xtick.major.size":2.4,"ytick.major.size":2.4,
    "xtick.labelsize":7.5,"ytick.labelsize":7.5,
    "xtick.major.pad":2.8,"ytick.major.pad":2.8,
    "text.color":"#162839","axes.labelcolor":"#162839",
    "xtick.color":"#283B4A","ytick.color":"#283B4A"})
blue,red,green,ink,grid="#175B94","#AC421A","#00766C","#263D50","#D8E2E7"

fig,axes=plt.subplots(1,3,figsize=(7.04,2.14))
fig.subplots_adjust(left=.068,right=.982,bottom=.226,top=.818,wspace=.48)
titles=("",r"$u = 1/7$",r"$u = 2/15$")
for ax,tag,title in zip(axes,"abc",titles,strict=True):
    ax.set_title(f"({tag})  {title}".strip(),loc="center",pad=8.7,weight="bold",fontsize=8.22)
    ax.grid(axis="y",linewidth=.56,color=grid,zorder=0)
    ax.set_axisbelow(True)
ax=axes[0]
x=np.array([0,1,3],float)
labels=2+2*x
average=np.maximum(5,3+2*x)
conditional=np.maximum(average,2.5*(1+x))
ax.set_xlim(-.07,3.08)
ax.set_ylim(1.65,10.45)
ax.set_yticks([2,4,6,8,10])
ax.set_xticks([0,1,2,3])
ax.set_xlabel(r"Noise exponent $s$ in $\delta=\rho^s$")
ax.set_ylabel(r"Cost exponent $c$ in $\rho^{-c}$")
ax.vlines(1,1.65,5,color="#96A6AE",lw=.65,ls=(0,(2.3,2.5)),zorder=1)
ax.plot(x,average,lw=1.55,color=blue)
ax.plot(x,conditional,lw=1.55,ls=(0,(3,2.25)),color=red)
ax.plot(x,labels,lw=1.6,ls=(0,(1.15,1.55)),color=green)
ax.plot([1],[5],marker="o",color=ink,mfc="white",ms=3.4,mew=.93)
ax.text(.11,8.47,"Conditional",fontsize=7.65,color=red)
ax.plot([1.54,2.28],[8.76,8.34],color=red,lw=.64)
ax.grid(False,axis="y")
for tick in (2,4,8,10):
    ax.axhline(tick,lw=.56,color=grid,zorder=0)
ax.text(.055,5.46,"Average",fontsize=7.65,color=blue)
ax.text(2.08,4.58,"Labels",color=green,fontsize=7.65)
for ax,p in zip(axes[1:],("1/7","2/15"),strict=True):
    for null,color,marker,style in [("ramp",blue,"o","-"),
                                     ("isolated",red,"s",(0,(3,2.25)))]:
        x,y=curve(p,null)
        ax.plot(x,y,color=color,marker=marker,lw=1.41,ms=3.3,mew=.72,
                mfc="white" if null=="isolated" else color,ls=style)
    ax.set_yscale("log")
    ax.set_ylim(1.e-5,1.2)
    ax.set_xlim(5.8,58.2)
    ax.set_xticks([8,20,32,44,56])
    ax.set_yticks([1.e-5,1.e-4,1.e-3,1.e-2,1.e-1,1])
    ax.minorticks_off()
    ax.set_xlabel(r"History count, $\log_2 N$")
    ax.set_ylabel("Expected divergence")
    ax.text(9,.149 if p=="1/7" else .315,"Fixed",fontsize=7.75,color=blue)
    ax.text(8.6,1.43e-4 if p=="1/7" else .00265,"Pool-specific",fontsize=7.75,color=red)
# If requested, also run an external alignment audit before the vector export.
fig.canvas.draw()
for a,b in zip(axes,axes[1:]):
    if abs(a.bbox.y0-b.bbox.y0)+abs(a.bbox.y1-b.bbox.y1)>0.1 or a.bbox.x1>=b.bbox.x0:
        raise ValueError("misaligned or overlapping axes")
if os.environ.get("PANEL_AUDIT"):
    from audit_panel_alignment import require_matplotlib_panel_alignment
    out=Path(os.environ["PANEL_AUDIT"])/STEM
    require_matplotlib_panel_alignment(fig,json_out=str(out)+".alignment.json",
        overlay_svg=str(out)+".alignment.svg",tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,strict=True)
with export_plate(fig,BASE,STEM):
    fig.savefig(BASE/(STEM+"-paths.pdf"),metadata={"Creator":"Matplotlib","CreationDate":None,"ModDate":None})
fig.savefig(BASE/(STEM+".svg"),metadata={"Date":None})
fig.savefig(BASE/(STEM+".png"),dpi=600)
plt.close(fig)
