"""Reproduce the computations in isolated working copies. See README.md for options."""
import argparse
import csv
from fractions import Fraction
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit("Assertions are required. Do not use python -O.")

def read(p):
    return p.read_text(encoding="utf-8-sig")

def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def manifest():
    seen=set()
    for line in read(ROOT/"MANIFEST.sha256").splitlines():
        tag, name = line.split("  ",1)
        path=ROOT/name
        assert path.resolve().is_relative_to(ROOT) and name not in seen, name
        assert path.is_file() and digest(path)==tag, "Missing or altered file: "+name
        seen.add(name)
    assert {"code/power.csv","results/lattice-vectors.jsonl","reproduce.py"} <= seen
    print("Verified",len(seen),"file digests",flush=True)
    return len(seen)

def validate_intervals(original, regenerated, keys, count):
    x,y=rows(original),rows(regenerated)
    assert len(x)==len(y)==count
    def entry(r):
        lo,hi=Fraction(r["lower"]),Fraction(r["upper"])
        assert lo<=hi
        assert math.isclose(float(r["value"]),float((lo+hi)/2),rel_tol=1e-13,abs_tol=1e-16)
        return lo,hi
    widths=[]
    for a,b in zip(x,y,strict=True):
        assert all(a[k]==b[k] for k in keys)
        l,u=entry(a)
        r,v=entry(b)
        assert max(l,r)<=min(u,v), (a,b)
        widths.append(float(v-r))
    return {"rows":count,"all_intersect":True,"widest_recomputed":max(widths),
            "same_bytes":digest(original)==digest(regenerated)}

def validate_power(p):
    a,b=rows(ROOT/"code/power.csv"),rows(p)
    assert len(a)==len(b)==18
    err=0.0
    for u,v in zip(a,b,strict=True):
        for k in ["N","b","design","counts"]:
            assert u[k]==v[k]
        for k in ["false_at_tie","power","abstain","wrong_sign"]:
            err=max(err,abs(float(u[k])-float(v[k])))
    assert err<2e-10
    return {"rows":len(a),"max_absolute_error":err,"same_csv":a==b}

def validate_flags(folder):
    import numpy as np
    flags=np.load(folder/"trial_flags.npy",allow_pickle=False)
    assert flags.shape==(18,200000) and flags.dtype==np.uint8
    for f,r in zip(flags,rows(folder/"simulation.csv"),strict=True):
        assert not np.any((f>31)|((f&6)==6)|((f&24)==24)|(((f&1)!=0)&(f!=1)))
        assert len(f)==int(r["n_draws"])
        for event,key in [((f&1)!=0,"missing"),((f&6)!=0,"false_at_tie"),
                          ((f&8)!=0,"power"),((f&24)==0,"abstain")]:
            assert float(event.mean())==float(r[key]),key
    return int(flags.size)

def validate_diagnostics(out):
    tab=rows(ROOT/"code/power.csv")
    cs=rows(out/"correlation.csv")
    assert len(cs)==len(tab)==18
    error=0.0
    for x,y in zip(cs,tab,strict=True):
        assert all(x[k]==y[k] for k in ["N","b","design"])
        for k in ["false_at_tie","power","abstain","wrong_sign"]:
            error=max(error,abs(float(x[k])-float(y[k])))
    assert error<2e-10
    z=rows(out/"bridge-means.csv")
    assert len(z)==32768 and all(Fraction(t["U_minus_tied"])==0 for t in z)
    q=rows(out/"direct-lp.csv")
    assert len(q)==219 and all(round(abs(float(t["computed"])-float(t["direct"])),int(t["places"]))==0 for t in q)
    assert len(rows(out/"face-weights.csv"))==60
    assert sum(int(t["calls"]) for t in rows(out/"target-root-trace.csv"))==1121
    return {"alternate_quadrature_max_difference":error,"archive_rows":len(z),"lp_checks":len(q)}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Standard library only: hashes and archived rational lattice certificates.")
    parser.add_argument("--out",type=Path,help="A new directory. A fresh replay-* directory is created by default.")
    parser.add_argument("--tex",action="store_true",help="Compile the four regenerated figures with Tectonic.")
    parser.add_argument("--only-cached",action="store_true",help="Ask Tectonic to use its local cache only.")
    parser.add_argument("--pdf",type=Path,help="Also check the four figures in the submitted PDF. Requires PyMuPDF.")
    args=parser.parse_args()
    if args.only_cached and not args.tex:
        parser.error("--only-cached requires --tex")
    if args.check and (args.tex or args.pdf):
        parser.error("Use --check on its own or with --out only.")
    if args.pdf:
        args.pdf=args.pdf.resolve(strict=True)
    if args.tex and not shutil.which("tectonic"):
        parser.error("Tectonic is required for --tex. Omit this switch for a numerical rerun.")
    total=manifest()
    if args.out:
        dest=args.out.resolve()
        if dest.exists():
            parser.error("Output path already exists. Supply a fresh --out directory.")
        dest.mkdir(parents=True)
    else:
        dest=Path(tempfile.mkdtemp(prefix="replay-",dir=Path.cwd())).resolve()
    print("Output directory:",dest,flush=True)
    env=os.environ.copy()
    for k in ["PANEL_AUDIT","PYTHONOPTIMIZE","PYTHONPATH"]:
        env.pop(k,None)
    env.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
               MPLBACKEND="Agg",MPLCONFIGDIR=str(dest/"mpl"),PYTHONDONTWRITEBYTECODE="1",
               SOURCE_DATE_EPOCH="1797696000",PYTHONUTF8="1")
    logs=dest/"logs"
    logs.mkdir()
    out=dest/"results"
    out.mkdir()
    report={"python":sys.version.split()[0],"verified_files":total,"completed_commands":[]}
    def run(command,cwd,name,tex=False):
        print("Running",name,flush=True)
        cmd=command if tex else [sys.executable,"-B","-X","utf8",*command]
        p=subprocess.run(cmd,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        stdout=p.stdout.decode("utf-8",errors="replace").replace("\r\n","\n")
        stderr=p.stderr.decode("utf-8",errors="replace").replace("\r\n","\n")
        (logs/(name+".txt")).write_text(stdout,encoding="utf8",newline="\n")
        if stderr:
            (logs/(name+".stderr.txt")).write_text(stderr,encoding="utf8",newline="\n")
        if p.returncode:
            raise RuntimeError(name+" failed. "+(stderr or stdout)[-1800:])
        report["completed_commands"].append(name)
        return stdout,stderr
    def check(name):
        return run([str(ROOT/"checks"/(name+".py")),str(out)],ROOT,name)
    def finish():
        manifest()
        (dest/"summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
        print("Checks completed. See",dest/"summary.json")
    check("lattice")
    lattice=json.loads(read(out/"lattice-check.json"))
    assert lattice==json.loads(read(ROOT/"results/lattice-check.json"))
    report["archived_lattice_intervals"]=lattice["intervals"]
    if args.check:
        finish()
        return
    report["dependencies"]={n:version(n) for n in ["numpy","scipy","matplotlib","clarabel"]}
    work=dest/"code"
    shutil.copytree(ROOT/"code",work)
    first,second=run(["-m","unittest","discover","-v"],work,"unit-tests")
    assert re.search(r"Ran 198 tests in [\d.]+s\s+OK\s*$",first+"\n"+second)
    report["unit_tests"]=198
    assert all(digest(p)==digest(work/p.name) for p in (ROOT/"code").iterdir() if p.is_file())
    examples=["isolation","experiment","comparison_graph","demo","allocation","power",
              "population","sites","shapes","shape_margin","activity","boundary","faces",
              "target","refine","prediction","local_step","calibration","rates",
              "lag_paths","bridge","bridge_example","feedback"]
    different=[]
    for name in examples:
        txt,_=run([name+".py"],work,name)
        if txt.strip()!=read(ROOT/"results/console"/(name+".txt")).strip():
            different.append(name)
    report["console_text_differences"]=different
    report["power"]=validate_power(logs/"power.txt")
    for stem,keys,n in [("divergence",["N","log2_N","p","null"],78),
                        ("enclosures",["width","tau","b","name","lam"],171)]:
        src=stem+".csv"
        report[stem]=validate_intervals(ROOT/"code"/src,work/src,keys,n)
    # Numerical cross-checks use the untouched reference tables, so that their
    # meaning is independent of platform-specific solver iterates above.
    for name in ["diagnostics","test_traces","exact_traces","verify_numbers"]:
        check(name)
    run([str(ROOT/"checks/export_inputs.py"),str(dest)],ROOT,"export_inputs")
    report["simulation_trials"]=validate_flags(out)
    report["auxiliary"]=validate_diagnostics(out)
    report["reference_checks_differ"]=[]
    for p in sorted(out.iterdir()):
        ref=ROOT/"results"/p.name
        if p.suffix==".json":
            same=json.loads(read(p))==json.loads(read(ref))
        elif p.suffix==".csv":
            same=rows(p)==rows(ref)
        else:
            same=digest(p)==digest(ref)
        if not same:
            report["reference_checks_differ"].append(p.name)
    for name in ("tables","inputs"):
        names=sorted(p.name for p in (ROOT/name).glob("*.csv"))
        assert names==sorted(p.name for p in (dest/name).glob("*.csv"))
        for nm in names:
            assert rows(dest/name/nm)==rows(ROOT/name/nm),nm
        report[name+"_verified"]=len(names)
    extra=dest/"checks/extra"
    shutil.copytree(ROOT/"checks/extra",extra)
    paper=dest/"paper"
    paper.mkdir()
    for name in ("proof_sustained.tex","proof_direction.tex"):
        shutil.copyfile(ROOT/"paper"/name,paper/name)
    for name in ["cycle_bounds","sign_check","moving_check","sustained_integer",
                 "transport_check","offset_check","step_check-4","step_check-8"]:
        module,_,control=name.partition("-")
        cmd=[str(extra/(module+".py"))]
        if module in ("transport_check","offset_check","step_check"):
            cmd.append(str(work))
        if control:
            cmd.append(control)
        text,_=run(cmd,dest,name)
        expected=ROOT/"results/extra"
        if (expected/(name+".json")).exists():
            assert json.loads(read(extra/(name+".json")))==json.loads(read(expected/(name+".json")))
        elif text.strip()!=read(expected/(name+".txt")).strip():
            report["console_text_differences"].append(name)
    report["figures"]={}
    for source,stem in [("order_figure","orders"),("pair_figure","paircost"),
                        ("fold_figure","folds"),("figure","contrasts")]:
        run([source+".py"],work,source)
        entries={}
        for suffix in [".tex","-paths.pdf",".png",".svg"]:
            p=work/(stem+suffix)
            assert p.is_file() and p.stat().st_size>0
            entries[suffix]=digest(p)==digest(ROOT/"figures"/p.name)
        if args.tex:
            cmd=["tectonic","--untrusted",stem+".tex"]
            if args.only_cached:
                cmd.append("--only-cached")
            run(cmd,work,stem+"-tex",tex=True)
            entries["compiled_pdf_same_bytes_as_reference_build"]=digest(work/(stem+".pdf"))==digest(ROOT/"figures"/(stem+".pdf"))
            if args.pdf:
                import pymupdf
                with pymupdf.open(work/(stem+".pdf"))as x, pymupdf.open(ROOT/"paper"/(stem+".pdf"))as y:
                    assert len(x)==len(y)==1
                    entries["same_text"]=x[0].get_text()==y[0].get_text()
                    entries["same_180dpi_pixels"]=x[0].get_pixmap(dpi=180).samples==y[0].get_pixmap(dpi=180).samples
        report["figures"][stem]=entries
    if args.pdf:
        run([str(ROOT/"checks/plot.py"),str(args.pdf),str(out)],ROOT,"plot")
        geom=json.loads(read(out/"plot-check.json"))
        report["pdf_path_points"]=geom["plot_coordinates_compared"]
        assert report["pdf_path_points"]==201
        report["same_manuscript_sha256"]=geom["pdf_sha256"]==json.loads(read(ROOT/"results/plot-check.json"))["pdf_sha256"]
    for key in ("console_text_differences","reference_checks_differ"):
        if report[key]:
            print("Please inspect",key,report[key])
    finish()

if __name__=="__main__":
    main()
