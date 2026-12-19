"""Export vector paths and labels for Type 1 typesetting with the paper fonts.

Run the four plot scripts, then compile the four short TeX files in the same
folder. The paper source includes the resulting PDFs. The SVG and PNG are
Matplotlib previews. All label strings are constants in the plot scripts.
"""
from contextlib import contextmanager
from math import cos,radians,sin
from unittest.mock import patch
from matplotlib.backends.backend_pdf import RendererPdf
from matplotlib.colors import to_hex


@contextmanager
def export_plate(fig,base,stem):
    """Take label positions from Matplotlib's PDF backend, in physical points."""
    labels=[]
    def capture(renderer,gc,x,y,s,prop,angle,ismath=False,mtext=None):
        if not s.strip():
            return
        if angle not in (0,90):
            raise ValueError("unexpected text direction")
        width=renderer.get_text_width_height_descent(s,prop,ismath)[0]
        align=mtext.get_horizontalalignment() if mtext is not None else "center"
        if angle or align=="center":
            anchor="c"
            x+=width*cos(radians(angle))/2
            y+=width*sin(radians(angle))/2
        elif align=="right":
            anchor="r"
            x+=width
        else:
            anchor="l"
        col=to_hex(gc.get_rgb()).removeprefix("#").upper()
        tag=prop.get_weight() in ("bold",700)
        size=prop.get_size_in_points()
        # Recalibrate for the Times text metrics. Subscripts use the ordinary
        # TeX optical sizes, including on log ticks.
        size=9.4 if tag else 9.15 if size>=8 else 8.6 if size>=7.55 else 8.2
        text=s.replace(r"\mathdefault",r"\mathrm").replace("\u2212","-")
        if stem=="orders" and text in (r"$-R$",r"$-r$"):
            text=text.replace("-",r"\mathord{-}\!")
        if text.count("$")%2 or any(k in text for k in ("#","%","&","\n")):
            raise ValueError("unexpected TeX label")
        weight=r"\bfseries " if tag else ""
        label=(rf"\fontsize{{{size}}}{{11}}\selectfont"
               rf"\color[HTML]{{{col}}}{weight}{text}")
        body=rf"\makebox[0pt][{anchor}]{{{label}}}"
        if angle:
            # rotatebox shifts the horizontal origin by the box height.
            x-=size*.96
            body=rf"\rotatebox{{90}}{{{body}}}"
        labels.append(rf"\put({x:.4f},{y:.4f}){{{body}}}%")
    name=stem+"-paths.pdf"
    with patch.object(RendererPdf,"draw_text",capture):
        yield
    w,h=(f"{x*72:.5f}" for x in fig.get_size_inches())
    source=rf"""\documentclass{{article}}
\usepackage[T1]{{fontenc}}
\usepackage{{times,graphicx,xcolor}}
\pagestyle{{empty}}
\setlength{{\paperwidth}}{{{w}bp}}
\setlength{{\paperheight}}{{{h}bp}}
\setlength{{\textwidth}}{{\paperwidth}}
\setlength{{\textheight}}{{\paperheight}}
\setlength{{\topmargin}}{{-1in}}
\setlength{{\oddsidemargin}}{{-1in}}
\setlength{{\headheight}}{{0pt}}
\setlength{{\headsep}}{{0pt}}
\setlength{{\parindent}}{{0pt}}
\setlength{{\unitlength}}{{1bp}}
\begin{{document}}%
\special{{papersize={w}bp,{h}bp}}%
\noindent\begin{{picture}}({w},{h})%
\put(0,0){{\includegraphics[width={w}bp]{{{name}}}}}%
"""+'\n'.join(labels)+r"""
\end{picture}%
\end{document}
"""
    (base/(stem+".tex")).write_text(source,encoding="utf8",newline="\n")
