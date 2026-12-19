"""Five sustained queries compared with zero. No fitted curves."""
import os
from pathlib import Path
from fractions import Fraction as F
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from panel_export import export_plate

from comparison_graph import contractions,capacity,metrics

BASE=Path(__file__).resolve().parent
STEM="orders"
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

fig,axes=plt.subplots(1,3,figsize=(3.37,1.17),sharey=True)
fig.subplots_adjust(left=.138,right=.984,bottom=.336,top=.748,wspace=.175)
r,R=F(1,4),F(1,2)
sites=(-R,-r,0,r,R)
levels=tuple(map(abs,sites))
d,_=metrics([(x,)*3 for x in sites],1,F(1,16))
cases=(("All alike",(1,1,0,1,1),7),
       ("By radius",(-1,1,0,1,-1),6),
       ("Split pair",(-1,-1,0,1,1),5))
for ax,tag,(title,signs,expected) in zip(axes,"abc",cases,strict=True):
    O=[(2,i) if z>0 else (i,2) for i,z in enumerate(signs) if z]
    checks=contractions(levels,[O])
    exponent=7 if checks.zero_positive else 6 if checks.equal_scores else 5
    if (exponent!=expected or checks.crossed!=((0,r),(r,R)) or capacity(d,[O]).value<=0
            or any(abs(a-b)*F(1,16)>d[i][j] for i,a in enumerate(signs)
                   for j,b in enumerate(signs))):
        raise ArithmeticError("invalid radial sign example")
    ax.set_title(f"({tag})",loc="center",pad=5.5,fontsize=7.42,weight="bold")
    ax.set_xlim(-2.35,2.35)
    ax.set_ylim(-1.30,1.30)
    ax.set_xticks(range(-2,3),[r"$-R$",r"$-r$","0",r"$r$",r"$R$"])
    ax.set_yticks([-1,0,1],[r"$-\rho$","0",r"$+\rho$"])
    ax.tick_params(axis="both",length=0,pad=3.2,labelsize=7.15)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axhline(0,color="#778997",lw=.72,zorder=0)
    for i,z in enumerate(signs,-2):
        color=blue if z>0 else red if z<0 else ink
        ax.plot((i,i),(0,z),color=color,lw=1.1)
        marker="o" if z>=0 else "s"
        ax.plot([i],[z],ls="none",marker=marker,ms=4 if z>0 else 3.7,
                mew=.96,color=color,mfc=color if z>0 else "white",zorder=3)
axes[0].set_ylabel("Change",labelpad=2.5,fontsize=7.7)
fig.text(.565,.056,"Sustained level",fontsize=7.7,ha="center")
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
