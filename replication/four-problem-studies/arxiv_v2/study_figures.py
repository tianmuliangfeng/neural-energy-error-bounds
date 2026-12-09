"""Vector figures drawn from the A/B/C receipts. Requires XeLaTeX, TikZ and fontspec."""
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "studyBlue", "studyOrange", "studyGreen"
NAMES = ("assessment-prefix", "checkpoint-orders", "scaling-relations")


def figure(name, caption):
    return (r"\begin{figure}[!htb]\centering" + "\n"
            + r"\includegraphics[width=\linewidth]{figures/" + name + ".pdf}\n"
            + r"\caption{" + caption + r"}\label{fig:" + name + "}\n" + r"\end{figure}")


def scaling_figure(mixed=False):
    measurements = ("Left, median time per panel node and per derivative-bound box from the Kaggle "
                    "diagnostics, grouped by architecture. Right, active panels in the Google Colab "
                    "width runs against the largest Euclidean norm of a first-layer weight row. "
                    if mixed else
                    "Left, median time per node of a panel sum and per derivative-bound box "
                    "by architecture. Right, active panels against the largest Euclidean norm of a first-layer weight row. ")
    return figure(NAMES[2], "Scaling measurements. " + measurements +
                  "Filled points reached width $10^{-4}$. Open triangles show the active mesh at a budget stop "
                  "without establishing that width. The dashed segment illustrates slope two on logarithmic axes.")


FIGURES = (figure(NAMES[0],
        "Cumulative time to assess the first $N$ predictors of each PDE. "
        "Within each round we summed the measured prefixes over the PDEs, then took the round median. "
        "The shared route includes any additional witness refinement."), figure(NAMES[1],
        "Strict ordering of successive Adam checkpoints by their physical functional enclosures at "
        "requested width $10^{-4}$. Each column compares the iterate at the stated step with the one "
        "at the preceding recorded step, starting at step 1. A dash denotes overlapping intervals. No flux or PDE solve "
        "enters these comparisons."), scaling_figure())


def read(path):
    return json.loads(path.read_bytes())


def xy(x,y):
    return f"({x:.3f},{y:.3f})"


def line(x1,y1,x2,y2,style="black"):
    return r"\draw[" + style + "]" + xy(x1,y1) + "--" + xy(x2,y2) + ";"


def label(x,y,msg,options=""):
    return r"\node[" + options + "] at " + xy(x,y) + "{" + msg + "};"


def dot(x,y,style,r=2):
    return r"\filldraw[" + style + "] " + xy(x,y) + f" circle[radius={r}pt];"


def triangle(x,y,r=3):
    return (r"\draw[" + ORANGE + ",line width=.8pt] " + xy(x,y+r) + "--" +
            xy(x-r,y-r*.7) + "--" + xy(x+r,y-r*.7) + "--cycle;")


def chart(x_ticks,xscale,y_ticks,yscale,x0,y0,w,h,x_title,y_title):
    lines = []
    last_right=-math.inf
    for value, txt in x_ticks:
        x = xscale(value)
        lines.append(line(x,y0,x,y0-2))
        half_width=2.15*len(txt)
        if x-half_width >= last_right+3:
            lines.append(label(x,y0-5,txt,"anchor=north"))
            last_right=x+half_width
    for value, txt in y_ticks:
        y = yscale(value)
        lines += [line(x0,y,x0+w,y,"black!16"),label(x0-4,y,txt,"anchor=east")]
    lines += [line(x0,y0,x0+w,y0),line(x0,y0,x0,y0+h),
              label(x0+w/2,y0-20,x_title),label(x0-32,y0+h/2,y_title,"rotate=90")]
    return lines


def log_axis(values, start, span):
    if not values or min(values) <= 0 or not all(map(math.isfinite,values)):
        raise ValueError("Logarithmic chart needs positive finite observations")
    low, high = math.log10(min(values)), math.log10(max(values))
    pad = max(.06, .065 * (high-low))
    if high-low < .15:
        pad = .12
    low,high = low-pad,high+pad
    def coordinate(z):
        return start + span*(math.log10(z)-low)/(high-low)
    ticks = [v*10.**i for i in range(math.floor(low),math.ceil(high)+1) for v in (1,2,5)
             if low <= math.log10(v)+i <= high]
    decade = [v for v in ticks if math.isclose(math.log10(v),round(math.log10(v)),abs_tol=1e-8)]
    if len(decade) >= 3:
        ticks = decade
    if len(ticks)<2:
        ticks = sorted(set([min(values),max(values)]))
    def fmt(v):
        if 1000 <= v < 1e6:
            return f"{v/1000:g}k"
        return f"{v:.2g}" if v < 1 else f"{v:g}"
    return coordinate, [(v,fmt(v)) for v in ticks], (low,high)


def prefix_lines(path):
    with path.open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    routes = [("adaptive","Adaptive",BLUE,"solid"),("shared","Shared",ORANGE,"densely dashed"),
              ("distance","FE distance",GREEN,"dotted")]
    values = defaultdict(dict)
    for r in rows:
        k = (r["route"],int(r["n"]),int(r["round"]))
        if r["problem"] in values[k]:
            raise ValueError("Repeated time prefix")
        values[k][r["problem"]] = float(r["prefix_seconds"])
    ns=sorted({n for s,n,rnd in values})
    rounds=sorted({rnd for s,n,rnd in values})
    problems={r["problem"] for r in rows}
    curves={}
    for route,_,_,_ in routes:
        curves[route]=[]
        for n in ns:
            times=[values[route,n,round_] for round_ in rounds]
            if not all(set(t)==problems for t in times):
                raise ValueError("Missing prefix measurement")
            curves[route].append(median(math.fsum(t.values()) for t in times))
    x0,y0,w,h=64,53,337,96
    x=lambda n:x0+w*math.log(n/ns[0])/math.log(ns[-1]/ns[0])
    m=max(max(series) for series in curves.values())
    base=10**math.floor(math.log10(m/4))
    gap=next(step*base for step in (1,2,2.5,5,10) if step*base>=m/4)
    upper=gap*math.ceil(m/gap)
    y=lambda t:y0+h*t/upper
    lines=chart([(n,str(n)) for n in ns],x,[(gap*j,f"{gap*j:g}") for j in range(1+round(upper/gap))],
                y,x0,y0,w,h,"Predictors per PDE (log scale)","Cumulative time (s)")
    for index,(route,title,color,pattern) in enumerate(routes):
        points=[xy(x(n),y(t)) for n,t in zip(ns,curves[route],strict=True)]
        lines.append(r"\draw["+color+","+pattern+",line width=1pt]"+"--".join(points)+";")
        lines.extend(dot(x(n),y(t),color,1.6) for n,t in zip(ns,curves[route],strict=True))
        left=118+76*index
        lines.extend([line(left,10,left+13,10,color+","+pattern+",line width=1pt"),
                      label(left+17,10,title,"anchor=west")])
    return lines,161


def order_lines(report):
    trajectories=defaultdict(dict)
    for group in report["groups"]:
        if group["target"]!="1/10000":
            continue
        for r in group["adjacent"]:
            problem,coord,_=r["trajectory"].split("_")
            if coord not in ("physical","resistance") or group["problem"] != problem:
                raise ValueError("Unexpected trajectory")
            pair=r["from_step"],r["to_step"]
            cells=trajectories[problem,coord]
            if pair in cells:
                raise ValueError("Duplicate training interval")
            cells[pair]=r["verdict"]
    steps=sorted(next(iter(trajectories.values())))
    if not all(sorted(row)==steps for row in trajectories.values()):
        raise ValueError("Incomplete set of matched checkpoints")
    w=321/len(steps)
    x=lambda j:95+w*(j+.5)
    design={"decreased":(BLUE,BLUE+"!10",r"$\downarrow$"),
            "increased":(ORANGE,ORANGE+"!10",r"$\uparrow$"),
            "unseparated":("black!55","black!6","--")}
    lines=[]
    h=14
    for i,((pde,coord),outcomes) in enumerate(sorted(trajectories.items(),reverse=True)):
        y=49+h*i
        lines.append(label(91,y,pde+" "+coord,"anchor=east"))
        for j,step in enumerate(steps):
            color,background,mark=design[outcomes[step]]
            lines.extend([r"\fill["+background+"] "+xy(x(j)-w/2+.6,y-h/2+.4)+" rectangle "+
                          xy(x(j)+w/2-.6,y+h/2-.4)+";",label(x(j),y,mark,color)])
    for j,step in enumerate(steps):
        lines.append(label(x(j),35,str(step[1])))
    lines.append(label(254,23,"Adam step at the end of the comparison"))
    lines.append(label(224,8,r"{\color{studyBlue}$\downarrow$ Decrease}\qquad "
                       r"{\color{studyOrange}$\uparrow$ Increase}\qquad -- Unresolved"))
    return lines,52+h*len(trajectories)


def scale_points(records):
    costs=defaultdict(list)
    scatter=[]
    for field,trace,d in records:
        sha=field["sha256"]
        if d["field"]["sha256"]!=sha:
            raise ValueError("Mismatched scale diagnostic and width run")
        unit=d["unit_costs"]
        costs[tuple(field["hidden_widths"])].append((1000*unit["panels_seconds"]/unit["nodes"],
                                                   1000*unit["boxes_seconds"]/unit["rectangles"]))
        cp=trace["checkpoints"][-1]
        if cp["target"]!="1/10000":
            raise ValueError("Wrong scaling checkpoint")
        cells=cp["cells"] if cp["hit"] else trace["work"]["cells"]
        scatter.append((field["max_first_row_l2_diagnostic"],cells,cp["hit"]))
    points=[]
    for dims,records in costs.items():
        w=dims[0]
        params=4*w+1+(len(dims)-1)*(w*w+w)
        points.append((params, *(median(samples) for samples in zip(*records,strict=True))))
    return sorted(points),scatter


def scale_lines(records):
    costs,work=scale_points(records)
    x0,y0,w,h=45,50,144,112
    x,xt,_=log_axis([v[0] for v in costs],x0,w)
    y,yt,_=log_axis([q for _,a,b in costs for q in (a,b)],y0,h)
    lines=chart(xt,x,yt,y,x0,y0,w,h,"Parameters","Time per unit (ms)")
    lines.append(label(x0+w/2,174,r"\textbf{Unit cost}"))
    for p,n,b in costs:
        lines.extend([dot(x(p),y(n),BLUE,2),triangle(x(p),y(b),2.6)])
    x0=264
    sx,st,sl=log_axis([r[0] for r in work],x0,w)
    ny,nt,nl=log_axis([r[1] for r in work],y0,h)
    lines.extend(chart(st,sx,nt,ny,x0,y0,w,h,"First-layer row norm","Active panels"))
    lines.append(label(x0+w/2,174,r"\textbf{Work at target width}"))
    meanx=sl[0]+.6*(sl[1]-sl[0])
    meany=nl[0]+.73*(nl[1]-nl[0])
    dx=min(.18*(sl[1]-sl[0]), .09*(nl[1]-nl[0]))
    lines.append(line(sx(10**(meanx-dx)),ny(10**(meany-2*dx)),
                      sx(10**(meanx+dx)),ny(10**(meany+2*dx)),"black!60,densely dashed"))
    for s,n,hit in sorted(work,key=lambda row:not row[2]):
        lines.append(dot(sx(s),ny(n),BLUE+",fill opacity=.62",1.9) if hit else triangle(sx(s),ny(n),2.6))
    lines.extend([label(116,13,r"{\color{studyBlue}$\bullet$ Node}\quad {\color{studyOrange}$\triangle$ Box}"),
                  label(336,13,r"{\color{studyBlue}$\bullet$ Reached}\quad "
                        r"{\color{studyOrange}$\triangle$ Censored}\quad -- -- Slope 2")])
    return lines,184


def draw(folder,name,graphic):
    lines,height=graphic
    preamble=r"""\documentclass[border=0pt]{standalone}
\usepackage{tikz,fontspec}
\IfFontExistsTF{Times New Roman}{\setmainfont{Times New Roman}}{\setmainfont{TeX Gyre Termes}}
\definecolor{studyBlue}{HTML}{195481}\definecolor{studyOrange}{HTML}{A9461C}
\definecolor{studyGreen}{HTML}{327465}
\begin{document}\begin{tikzpicture}[x=1pt,y=1pt,every node/.style={font=\fontsize{8.7}{10}\selectfont,inner sep=0pt}]
"""
    text=preamble+r"\path[use as bounding box] (0,0) rectangle (448,"+str(height)+");\n"
    text+="\n".join(lines)+"\n"+r"\end{tikzpicture}\end{document}"
    with TemporaryDirectory(dir=folder) as tmp:
        stage=Path(tmp)
        (stage/"plot.tex").write_text(text,encoding="utf-8")
        result=subprocess.run(["xelatex","-no-shell-escape","-halt-on-error","-interaction=nonstopmode","plot.tex"],
            cwd=stage,env={**os.environ,"SOURCE_DATE_EPOCH":"1796688000","FORCE_SOURCE_DATE":"1"},
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(result.stdout.decode(errors="replace")[-1800:])
        (stage/"plot.pdf").replace(folder/(name+".pdf"))


def render(folder, prefix, ranking, records, pilot_notes=()):
    folder.mkdir(parents=True,exist_ok=True)
    graphics = (prefix_lines(prefix),order_lines(ranking),scale_lines(records))
    for i,(name,graphic) in enumerate(zip(NAMES,graphics,strict=True)):
        if pilot_notes:
            lines,height=graphic
            lines.append(label(224,height+4,pilot_notes[i],"black!75"))
            graphic=lines,height+12
        draw(folder,name,graphic)


def from_full(run,out,ranking):
    records=[]
    units=defaultdict(list)
    for job in sorted(read(run/"assessment-inputs.json")["C"]):
        r=read(run/"scaling"/job/"widths.json")
        d=read(run/"scaling-analysis/per_weight"/(job+".json"))
        records.append((r["field"],r["trace"],d))
        u=d["unit_costs"]
        units["x".join(map(str,r["field"]["hidden_widths"]))].append(
            (u["panels_seconds"]/u["nodes"],u["boxes_seconds"]/u["rectangles"]))
    groups=read(run/"scaling-analysis/full_report.json")["unit_costs_and_directional_ratios"]
    if set(units)!=set(groups):
        raise ValueError("Missing full scaling plot group")
    for shape,samples in units.items():
        point,box=map(median,zip(*samples,strict=True))
        g=groups[shape]
        if (len(samples),point,box)!=(g["inputs"],g["median_panel_seconds_per_node"],g["median_seconds_per_box"]):
            raise ValueError(f"Plot cost and verified summary disagree: {shape}")
    render(out,run/"assessment/prefix_costs.csv",ranking,records)


def from_pilot(out):
    exp=HERE/"experiments"
    diag=read(exp/"scaling/pilot/diagnostics.json")["records"]
    diagnostic={d["field"]["sha256"]:d for d in diag}
    entries=read(exp/"scaling/pilot/probe_grid.json")["runs"]
    records=[(diagnostic[row["sha256"]]["field"],row["trace"],diagnostic[row["sha256"]]) for row in entries]
    render(out,exp/"assessment/formal_smoke/prefix_costs.csv",
           read(exp/"ranking/trajectory_pilot/results.json"),records,
           ("Development data: P1, three candidate fields, one round",
            "Development data: P1, one resistance-coordinate training trajectory",
            "Development data: P1, nine network architectures, one seed"))


if __name__=="__main__":
    from argparse import ArgumentParser
    parser=ArgumentParser(description="Render three stand-alone vector plots of the short development runs.")
    parser.add_argument("--pilot-out",type=Path,required=True)
    from_pilot(parser.parse_args().pilot_out)
