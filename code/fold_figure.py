"""Exact folded-score paths and crossings for the saturated U in Appendix B.7."""
import os
from pathlib import Path
from fractions import Fraction as F
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from panel_export import export_plate

from refine import folded_example,fold_activity

BASE=Path(__file__).resolve().parent
STEM="folds"
sites,graphs,family=folded_example()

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

fig,axes=plt.subplots(1,2,figsize=(7.04,1.82),sharey=True)
fig.subplots_adjust(left=.081,right=.984,bottom=.263,top=.797,wspace=.118)
for ax,tag,graph,title,n in zip(axes,"ab",graphs,(r"$H_A$",r"$H_B$"),(1,3),strict=True):
    x,y=zip(*[(a,b) for a,b in graph if 0<=a<=F(1,2)],strict=True)
    result=fold_activity(sites,graph,family,1)
    if result.shifts[0].active!=(n==1):
        raise ArithmeticError("active gap disagrees with the illustration")
    intersections=[((a+b)/2,u<v) for a,b,u,v in zip(x,x[1:],y,y[1:]) if min(u,v)==0]
    if (len(intersections)!=n or any(max(u,v)!=F(1,2)
            for u,v in zip(y,y[1:]) if min(u,v)==0)):
        raise ArithmeticError("incorrect crossing at score 1/4")
    ax.set_title(f"({tag})  {title}",pad=7.4,loc="center",fontsize=8.2,weight="bold")
    ax.set_xlim(-.009,.509)
    ax.set_ylim(-.06,1.053)
    ax.axhline(.25,color="#647889",ls=(0,(3,2.6)),lw=.72,zorder=0)
    for value in (.5,1):
        ax.axhline(value,color=grid,lw=.54,zorder=0)
    ax.plot(list(map(float,x)),list(map(float,y)),color=ink,lw=1.48,solid_joinstyle="round")
    for point,up in intersections:
        ax.plot([float(point)],[.25],ls="none",marker="^" if up else "v",
                ms=5.8,color=blue if up else red,mfc=blue if up else "white",mew=1.12)
    ax.set_xticks([j/12 for j in range(7)],["0","1/12","1/6","1/4","1/3","5/12","1/2"])
    ax.set_yticks([0,.25,.5,1],["0","1/4","1/2","1"])
    ax.set_xlabel("Sustained input on the right arm")
axes[0].set_ylabel("Proxy score")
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
