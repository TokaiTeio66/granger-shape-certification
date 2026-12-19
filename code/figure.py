"""Render the finite-pool figure from the enclosed intervals. No external TeX needed."""
import csv, os
from pathlib import Path
from fractions import Fraction as F
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from panel_export import export_plate
import numpy as np

BASE = Path(__file__).resolve().parent
STEM="contrasts"
with (BASE/"enclosures.csv").open(encoding="utf-8") as f:
    data = list(csv.DictReader(f))
def read(name, width, tau, axis):
    rows = [r for r in data if r["name"]==name and float(r["width"])==width and int(r["tau"])==tau]
    x = [float(r[axis]) for r in rows]
    y = [float((F(r['lower'])+F(r['upper']))/2) for r in rows]
    return np.array(x),np.array(y)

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
fig, axes = plt.subplots(1,3,figsize=(7.04,2.14))
fig.subplots_adjust(left=.068,right=.982,bottom=.226,top=.818,wspace=.48)
for ax,tag in zip(axes,"abc",strict=True):
    ax.set_title(f"({tag})",loc="center",pad=8.7,weight="bold")
    ax.grid(axis="y",linewidth=.56,color=grid,zorder=0)
    ax.set_axisbelow(True)
kw = dict(lw=1.41,ms=3.45,mew=.78,mfc="white",clip_on=False)
ax = axes[0]
for name,tau,color,mark,sty in [("arm",1,blue,"o","-"),("arm",0,red,"s","--"),("endpoint",1,green,"^",":")]:
    b,y=read(name,.125,tau,"b")
    if np.any(b<=0):
        raise ValueError("positive purchase caps required")
    ax.plot(b,100*y,ls=sty,marker=mark,color=color,**kw)
ax.set_xscale('log',base=2)
ax.set_xlim(1.78,184)
ax.set_xticks([2,8,32,128],labels=["2","8","32","128"])
ax.set_ylim(3.04,4.55)
ax.set_yticks([3.2,3.6,4.0,4.4])
ax.set_ylabel(r"$100\,\omega_b$")
ax.set_xlabel(r"Purchase cap $b$")
ax.text(28,4.04,"Radial",color=blue,fontsize=7.6)
ax.text(3.8,3.45,"Return",color=red,fontsize=7.6)
ax.text(4.65,3.242,"Endpoints",color=green,fontsize=7.6)
for i in (1,2):
    ax = axes[i]
    ax.set_xlim(-.045,1.045)
    ax.set_xticks([0,.5,1],labels=["0","0.5","1"])
    ax.set_xlabel(r"Imbalance $\lambda$")
    ax.set_ylabel(r"$100\,\omega_{16}$")
ax=axes[1]
for width,tau,color,mark,sty in [(.125,1,blue,"o","-"),(.125,0,red,"s","--")]:
    lam,y=read("partial",width,tau,"lam")
    ax.plot(lam,100*y,ls=sty,marker=mark,color=color,markevery=2,**kw)
ax.set_ylim(2.9,6.15)
ax.set_yticks([3,4,5,6])
ax.text(.084,4.65,"Radial",color=blue,fontsize=7.6)
ax.text(.661,4.165,"Return",color=red,fontsize=7.6)
ax = axes[2]
for width,tau,color,mark,sty in [(0,1,ink,"D","-"),(.125,1,blue,"o","-")]:
    lam,y=read("partial",width,tau,"lam")
    ax.plot(lam,100*y,ls=sty,marker=mark,color=color,markevery=2,**kw)
ax.set_ylim(0,30)
ax.set_yticks([0,10,20,30])
ax.text(.045,21.12,"Exact radius",color=ink,fontsize=7.6)
ax.text(.35,7.45,"Noisy radius",color=blue,fontsize=7.6)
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
