"""Build a self-contained offline website using the trained Decision Tree."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parent
DF = pd.read_csv(ROOT / 'dataset' / 'air_quality_dataset.csv')
BUNDLE = joblib.load(ROOT / 'models' / 'air_quality_model.joblib')
REPORT = json.loads((ROOT / 'models' / 'training_report.json').read_text())
PIPE = BUNDLE['model']
TREE = PIPE.named_steps['model'].tree_
FEATURES = BUNDLE['features']
CLASSES = list(PIPE.named_steps['model'].classes_)

# sklearn DecisionTree tree arrays: a leaf has children_left == children_right.
tree_data = {
    'children_left': TREE.children_left.tolist(),
    'children_right': TREE.children_right.tolist(),
    'feature': TREE.feature.tolist(),
    'threshold': TREE.threshold.tolist(),
    'values': TREE.value.reshape(TREE.node_count, -1).tolist(),
    'classes': CLASSES,
}
stats = {}
for c in FEATURES:
    s=DF[c].describe()
    stats[c]={'mean':float(s['mean']),'std':float(s['std']),'min':float(s['min']),'max':float(s['max']),'median':float(s['50%'])}

payload = {
    'features': FEATURES,
    'data': DF.round(6).to_dict(orient='records'),
    'stats': stats,
    'correlation': DF.corr(numeric_only=True).round(3).values.tolist(),
    'report': REPORT,
    'tree': tree_data,
    'class_counts': REPORT['class_counts'],
    'thresholds': BUNDLE['thresholds'],
}
json_payload = json.dumps(payload, separators=(',',':')).replace('</','<\\/')

html = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Air Quality Classification System</title>
<style>
:root{--ink:#12303B;--teal:#1F7A8C;--mist:#F3F6F5;--line:#dbe5e4;--mut:#5b717a;--green:#2E8B57;--gold:#D9A400;--orange:#D9631E;--red:#A3243B}
*{box-sizing:border-box}body{margin:0;font:15px/1.55 system-ui,'Segoe UI',sans-serif;background:var(--mist);color:var(--ink)}
.side{position:fixed;top:0;bottom:0;width:238px;background:var(--ink);color:#E6EFF0;padding:22px 14px;overflow:auto}.side h2{font-size:1.05rem;margin:0 0 4px}.side p{font-size:.75rem;color:#9fb5bb;margin:0 0 18px}.side button{display:block;width:100%;text-align:left;background:none;border:0;color:#E6EFF0;padding:10px 12px;border-radius:8px;font:inherit;cursor:pointer;margin-bottom:3px}.side button:hover{background:#1d4452}.side button.on{background:var(--teal)}
main{margin-left:238px;padding:28px 34px;max-width:1500px}section{display:none}section.on{display:block}h1{font-size:1.8rem;margin:0 0 12px}h2{font-size:1.15rem;margin:24px 0 8px}p{margin:8px 0 12px}
.g{display:grid;gap:12px}.g4{grid-template-columns:repeat(4,1fr)}.g2{grid-template-columns:repeat(2,1fr)}.card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px 16px}.k{font-size:.8rem;color:var(--mut)}.v{font-size:1.5rem;font-weight:650}.n{background:#FFF6DD;border-left:4px solid var(--gold);padding:11px 15px;border-radius:6px;margin:12px 0}.e{background:#FDECEE;border-left:4px solid var(--red);padding:11px 15px;border-radius:6px;margin:10px 0}.ok{background:#E6F4EC;border-left:4px solid var(--green);padding:11px 15px;border-radius:6px;margin:10px 0}.pill{display:inline-block;padding:2px 11px;border-radius:99px;color:#fff;font-size:.8rem;margin-right:6px}
.sc{overflow-x:auto;background:#fff;border:1px solid var(--line);border-radius:10px}table{border-collapse:collapse;width:100%;font-size:.84rem}td,th{padding:7px 11px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#eaf1f0}.ch{background:#fff;border:1px solid var(--line);border-radius:10px;padding:8px;overflow:hidden}svg{width:100%;height:auto;display:block}
label{display:block;font-size:.85rem;font-weight:600;margin-bottom:3px}input,select{font:inherit;padding:8px 10px;border:1px solid #b7c8c9;border-radius:8px;width:100%;background:#fff;color:var(--ink)}.f{display:grid;grid-template-columns:repeat(2,1fr);gap:12px 16px}.btn{background:var(--teal);color:#fff;border:0;padding:10px 24px;border-radius:8px;font:inherit;font-weight:600;cursor:pointer;margin-top:14px}.btn:hover{filter:brightness(.92)}.res{border-radius:12px;padding:20px 24px;color:#fff}.res .c{font-size:2.2rem;font-weight:700;line-height:1.2}.s{font-size:.82rem;color:var(--mut)}.hero{background:linear-gradient(110deg,#12303B,#1F7A8C);color:white;padding:22px;border-radius:12px;margin-bottom:16px}.hero h1{color:white}.hero p{color:#e4eff0;margin-bottom:0}
@media(max-width:850px){.side{position:static;width:100%;padding:12px}.side button{display:inline-block;width:auto;margin:2px}.side h2 br{display:none}main{margin:0;padding:18px 14px}.g4{grid-template-columns:1fr 1fr}.g2,.f{grid-template-columns:1fr}}
</style></head><body>
<div class="side"><h2>AIR QUALITY<br>CLASSIFICATION SYSTEM</h2><p>Experimental WHO 2021 labels</p><div id="nav"></div></div>
<main><div class="hero"><h1>Air Quality Classification System</h1><p>Explore pollutant data, compare trained models and estimate an experimental air-quality category.</p></div>
<div class="n"><b>Important:</b> Dataset units and averaging periods are not verified. Categories use documented assumptions and are not an official WHO AQI. Educational use only.</div>
<section id="home"></section><section id="data"></section><section id="viz"></section><section id="perf"></section><section id="pred"></section><section id="meth"></section>
</main>
<script>
const D=__PAYLOAD__;
const CAT=["Good","Moderate","Poor","Very Poor"],COL=["#2E8B57","#D9A400","#D9631E","#A3243B"],INK="#12303B",TEAL="#1F7A8C";
const $=id=>document.getElementById(id),fmt=(v,n=2)=>Number(v).toFixed(n);
const pages=[["home","Home Dashboard"],["data","Dataset Overview"],["viz","Data Visualization"],["perf","Model Performance"],["pred","Air Quality Prediction"],["meth","Methodology & Limitations"]];
$("nav").innerHTML=pages.map(p=>`<button data-p="${p[0]}">${p[1]}</button>`).join("");
function show(p){pages.forEach(x=>{$(x[0]).className=x[0]===p?"on":""});document.querySelectorAll("#nav button").forEach(b=>b.className=b.dataset.p===p?"on":"");window.scrollTo(0,0)}
$("nav").onclick=e=>{if(e.target.dataset.p)show(e.target.dataset.p)};
const card=(k,v,s="")=>`<div class="card"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${s}</div></div>`;
const tbl=(h,rows)=>`<div class="sc"><table><thead><tr>${h.map(x=>`<th>${x}</th>`).join("")}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(x=>`<td>${x}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
function bars(labels,vals,colors){const W=680,H=270,m=38,bw=(W-2*m)/labels.length,mx=Math.max(...vals,1);return `<svg viewBox="0 0 ${W} ${H}">`+vals.map((v,i)=>{const h=(H-2*m)*v/mx,x=m+i*bw;return `<rect x="${x+4}" y="${H-m-h}" width="${bw-8}" height="${h}" rx="4" fill="${colors[i%colors.length]}"/><text x="${x+bw/2}" y="${H-m-h-7}" font-size="12" text-anchor="middle" fill="${INK}">${fmt(v,0)}</text><text x="${x+bw/2}" y="${H-12}" font-size="11" text-anchor="middle" fill="${INK}">${labels[i]}</text>`}).join("")+"</svg>"}
function histSvg(feature){const vals=D.data.map(r=>r[feature]),lo=Math.min(...vals),hi=Math.max(...vals),bins=12,w=(hi-lo)/bins,counts=Array(bins).fill(0);vals.forEach(v=>counts[Math.min(bins-1,Math.floor((v-lo)/(w||1)))]++);const labels=counts.map((_,i)=>(lo+i*w).toFixed(1));return bars(labels,counts,[TEAL]);}
function heatmap(){const M=D.correlation,L=D.features,n=L.length,c=45,o=85;let s=`<svg viewBox="0 0 ${o+n*c} ${o+n*c}">`;L.forEach((l,i)=>{s+=`<text x="${o-7}" y="${o+i*c+c/2+4}" font-size="10" text-anchor="end">${l}</text><text x="${o+i*c+c/2}" y="${o-7}" font-size="9" text-anchor="middle">${l}</text>`;M[i].forEach((v,j)=>{const a=Math.abs(v);s+=`<rect x="${o+j*c}" y="${o+i*c}" width="${c-1}" height="${c-1}" fill="rgba(31,122,140,${a})"/><text x="${o+j*c+c/2}" y="${o+i*c+c/2+4}" font-size="10" text-anchor="middle" fill="${a>.55?"#fff":INK}">${v.toFixed(2)}</text>`})});return s+"</svg>"}
const counts=D.class_counts,models=D.report.models,best=D.report.best_model;
$("home").innerHTML=`<h1>Home Dashboard</h1><div class="g g4">${card("Dataset records",D.data.length,"uploaded CSV")}${card("Input features",D.features.length,"pollutants, gases and temperature")}${card("Selected model",best,"chosen using training CV macro-F1")}${card("Test macro-F1",fmt(models[best].f1_macro,3),"accuracy "+fmt(models[best].accuracy,3)+" on "+D.report.test_rows+" test rows")}</div><p class="s">Metrics describe how well the model reproduces the generated labels, not real-world prediction accuracy.</p><h2>Experimental categories</h2>${CAT.map((c,i)=>`<p><span class="pill" style="background:${COL[i]}">${c}</span>${counts[c]} of ${D.data.length} rows</p>`).join("")}${counts.Good===0?'<div class="n">No Good examples exist in the labelled dataset. The trained model cannot predict Good, although the direct rule can return it for a new input.</div>':''}<h2>How it works</h2><p>The uploaded CSV has ten numeric features. Five pollutants determine experimental labels through a limiting-pollutant rule. Four Scikit-learn models were trained and evaluated; the selected Decision Tree is embedded in this offline website for browser-based prediction.</p>`;
const statsRows=D.features.map(f=>[f,"float",f==="CO"?"mg/m³ assumed":(["PM2.5","PM10","NO2","SO2"].includes(f)?"µg/m³ assumed":"not verified"),fmt(D.stats[f].mean),fmt(D.stats[f].std),fmt(D.stats[f].min),fmt(D.stats[f].max)]);
$("data").innerHTML=`<h1>Dataset Overview</h1><div class="g g4">${card("Rows",D.data.length)}${card("Columns",D.features.length)}${card("Missing values",D.report.missing_values)}${card("Duplicate rows",D.report.duplicate_rows)}</div><h2>Preview (first 10 rows)</h2>${tbl(D.features,D.data.slice(0,10).map(r=>D.features.map(f=>fmt(r[f],3))))}<h2>Descriptive statistics</h2>${tbl(["Feature","Type","Unit status","Mean","Std","Min","Max"],statsRows)}<h2>Data quality flags</h2><ul><li>Negative readings: ${D.report.negative_readings}</li><li>PM10 below PM2.5: ${D.report.pm10_below_pm25_rows} rows (inconsistent if same units and measurement basis).</li><li>NO2 above NOx: ${D.report.no2_above_nox_rows} rows (requires checking how NOx is defined).</li><li>Missing values: ${D.report.missing_values}; duplicate rows: ${D.report.duplicate_rows}.</li></ul>`;
$("viz").innerHTML=`<h1>Data Visualization</h1><h2>Feature distribution</h2><label for="hf">Select feature</label><select id="hf">${D.features.map(f=>`<option>${f}</option>`).join("")}</select><div class="ch" id="hc"></div><h2>Correlation heatmap</h2><div class="ch">${heatmap()}</div><div class="g g2"><div><h2>Category distribution</h2><div class="ch">${bars(CAT,CAT.map(c=>counts[c]),COL)}</div></div><div><h2>Training model test accuracy</h2><div class="ch">${bars(Object.keys(models),Object.values(models).map(m=>m.accuracy),[TEAL,"#5FA8B8",INK,"#9CCBD3"])}</div></div></div>`;
function updateHist(){$("hc").innerHTML=histSvg($("hf").value)}$("hf").onchange=updateHist;updateHist();
$("perf").innerHTML=`<h1>Model Performance</h1><div class="n">Metrics are calculated from an actual stratified 80/20 holdout test split. Since labels are generated from pollutant inputs, these scores mainly measure rule reproduction.</div><p><b>Selected model:</b> ${best}. Train rows: ${D.report.train_rows}; test rows: ${D.report.test_rows}; majority-class baseline accuracy: ${fmt(D.report.baseline_accuracy,3)}.</p>${tbl(["Model","CV F1 mean","CV F1 std","Test accuracy","Precision","Recall","Test F1"],Object.entries(models).map(([k,m])=>[k,fmt(m.cv_f1_macro_mean,3),fmt(m.cv_f1_macro_std,3),fmt(m.accuracy,3),fmt(m.precision_macro,3),fmt(m.recall_macro,3),fmt(m.f1_macro,3)]))}<h2>Confusion matrix</h2><label for="cm">Choose model</label><select id="cm">${Object.keys(models).map(k=>`<option>${k}</option>`).join("")}</select><div id="cmt"></div>${counts.Good===0?'<div class="n">Good has no training examples; the model cannot learn to predict that class.</div>':''}`;
function updateCm(){const m=models[$("cm").value];$("cmt").innerHTML=tbl(["Actual / Predicted",...m.test_labels],m.confusion_matrix.map((r,i)=>[m.test_labels[i],...r]))}$("cm").onchange=updateCm;updateCm();
const med=Object.fromEntries(D.features.map(f=>[f,D.stats[f].median]));
$("pred").innerHTML=`<h1>Air Quality Prediction</h1><p>Enter values for all ten features. Starting values are dataset medians. Assumed units are shown where applicable.</p><div class="f">${D.features.map(f=>`<div><label for="i_${f}">${f} (${D.thresholds[f]?.unit||'unit not verified'})</label><input id="i_${f}" type="number" step="any" value="${med[f]}"></div>`).join("")}</div><button class="btn" id="go">Predict air quality</button><div id="out"></div>`;
function predictTree(x){let node=0,t=D.tree;while(t.children_left[node]!==t.children_right[node]){const fi=t.feature[node];node=x[D.features[fi]]<=t.threshold[node]?t.children_left[node]:t.children_right[node]}const a=t.values[node];let ix=0;for(let i=1;i<a.length;i++)if(a[i]>a[ix])ix=i;return t.classes[ix]}
function rule(x){let levels={},worst="Good";for(const [p,t] of Object.entries(D.thresholds)){const v=Math.max(0,x[p]);let c=v<=t.aqg?"Good":v<=t.it2?"Moderate":v<=t.it1?"Poor":"Very Poor";levels[p]=c;if(CAT.indexOf(c)>CAT.indexOf(worst))worst=c}const limiting=Object.keys(levels).find(p=>levels[p]===worst);return{category:worst,limiting,levels}}
$("go").onclick=()=>{let x={},errors=[],warnings=[];D.features.forEach(f=>{const raw=$("i_"+f).value,v=Number(raw);if(raw.trim()===""||!Number.isFinite(v))errors.push(f+": enter a valid number");else{x[f]=v;if(v<D.stats[f].min||v>D.stats[f].max)warnings.push(f+" is outside the training data range")}});if(errors.length){$("out").innerHTML=`<div class="e">${errors.join("<br>")}</div>`;return}const pred=predictTree(x),r=rule(x),idx=CAT.indexOf(pred),bg=COL[idx];let html=`<div class="res" style="background:${bg};margin-top:18px"><div>Trained Decision Tree prediction</div><div class="c">${pred.toUpperCase()}</div></div><h2>Direct rule-based comparison</h2><p>Rule-based result: <b>${r.category}</b>, determined by <b>${r.limiting}</b>.</p>${tbl(["Pollutant","Input value","Rule category"],Object.entries(r.levels).map(([p,c])=>[p,fmt(x[p],3),c]))}`;if(pred===r.category)html+='<div class="ok">The model agrees with the direct rule.</div>';else html+='<div class="n">The model differs from the direct rule. It approximates the generated labels; review the rule-based comparison.</div>';if(!D.tree.classes.includes("Good"))html+='<div class="n">The trained model has no Good examples and cannot predict Good. The direct rule can still return Good.</div>';warnings.forEach(w=>html+=`<div class="n">${w}; model output is an extrapolation.</div>`);if(x.PM10<x["PM2.5"])html+='<div class="n">PM10 is lower than PM2.5. If units and measurement basis are the same, this is inconsistent.</div>';if(x.NO2>x.NOx)html+='<div class="n">NO2 is higher than NOx. Check the definition and units of NOx.</div>';html+='<p class="s">No confidence score is displayed because probabilities have not been calibrated or validated.</p>';$('out').innerHTML=html};
$("meth").innerHTML=`<h1>Methodology & Limitations</h1><p>The CSV has no target column. Experimental labels are created from five pollutant columns using a WHO 2021 guideline-based limiting-pollutant method. The worst pollutant category becomes the row label.</p><h2>Thresholds used (assumed 24-hour values)</h2>${tbl(["Pollutant","Assumed unit","Good up to AQG","Moderate up to IT2","Poor up to IT1","Very Poor"],Object.entries(D.thresholds).map(([p,t])=>[p,t.unit,t.aqg,t.it2,t.it1,"> "+t.it1]))}<p>Four categories are a project-defined grouping: Good = at/below AQG; Moderate = above AQG up to IT2; Poor = above IT2 up to IT1; Very Poor = above IT1. WHO guidelines do not define this as an official four-category AQI.</p><h2>Assumptions</h2><ul><li>PM2.5, PM10, NO2 and SO2 are assumed µg/m³; CO is assumed mg/m³.</li><li>Each row is treated as a 24-hour mean.</li><li>Negative values are retained in the CSV but treated as zero only during label creation.</li><li>NOx, VOCs, CO2, CH4 and Temperature are model inputs but do not determine labels.</li></ul><h2>Limitations</h2><ul><li>Units, averaging periods, timestamps and location are not documented.</li><li>WHO 24-hour values have statistical conventions that an unverified individual row may not satisfy.</li><li>Labels are derived from input features, so metrics measure reproduction of the rule, not independent real-world accuracy.</li><li>No Good class exists in the supplied data, so the trained model cannot predict it.</li><li>Dataset is small and contains flagged data-quality inconsistencies.</li><li>Educational use only; not for health, regulatory or emergency decisions.</li></ul><h2>References</h2><p><a href="https://www.who.int/publications/b/59593" target="_blank" rel="noopener">WHO Global Air Quality Guidelines (2021)</a><br><a href="https://www.ncbi.nlm.nih.gov/books/NBK574582/table/fm-ch1.tab1/" target="_blank" rel="noopener">WHO 2021 guideline and interim-target summary table</a></p>`;
show("home");
</script></body></html>'''
html = html.replace('__PAYLOAD__', json_payload)
(ROOT / 'index.html').write_text(html, encoding='utf-8')
print('Created', ROOT / 'index.html', 'bytes=', (ROOT / 'index.html').stat().st_size)
