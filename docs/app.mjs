import bundle from './model.mjs';
const $=s=>document.querySelector(s);
const name=k=>k==='logistic'?'Logistic regression':'Random forest';
let scenario='metabolic',caseIndex=1,signals=[],savedSignals=[],mod='logistic',ready=false,modified=false,lastCase=null,lastMetrics=null;
const pct=n=>Number.isFinite(n)?(100*n).toFixed(1)+'%':'—';const dec=n=>Number.isFinite(n)?n.toFixed(3):'—';
const current=()=>bundle.scenarios[scenario];
function el(tag,cls,text,parent){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;if(parent)parent.append(e);return e}
function wasmCall(fn,arg){if(!ready)throw Error('Go engine not ready.');const r=JSON.parse(globalThis[fn](JSON.stringify(arg)));if(r.error)throw Error(r.error);return r.value}
const predict=(model,values)=>wasmCall('healthPredictGo',{model,signals:values});
const evaluate=(ys,ps,t)=>wasmCall('healthMetricsGo',{labels:ys,scores:ps,threshold:t});
function status(text,failed=false){$('#engine-state').textContent=text;$('#engine-state').classList.toggle('failed',failed)}
function safeAction(f){try{f()}catch(e){status('Model check failed: '+e.message,true);console.error(e)}}
function setButtons(){for(const b of ['run','export-case','export-data','export-metrics'])$('#'+b).disabled=!ready||((b==='export-case')&&!lastCase)||((b==='export-data'||b==='export-metrics')&&!lastMetrics)}
let theme='dark';try{if(localStorage.getItem('healthmodel-theme')==='light')theme='light'}catch{}document.documentElement.dataset.theme=theme;
$('#theme').addEventListener('click',()=>{theme=theme==='dark'?'light':'dark';document.documentElement.dataset.theme=theme;try{localStorage.setItem('healthmodel-theme',theme)}catch{}});
function populate(){
 const wrap=$('#scenarios');wrap.replaceChildren();
 for(const [key,s] of Object.entries(bundle.scenarios)){const b=el('button','scenario',s.title,wrap);b.type='button';b.setAttribute('aria-pressed',String(key===scenario));b.addEventListener('click',()=>{scenario=key;caseIndex=1;populate();if(ready)safeAction(refresh)})}
 const sel=$('#case');sel.replaceChildren();current().cases.forEach((c,i)=>{const o=el('option','',c.name,sel);o.value=String(i)});sel.value=String(caseIndex); loadCase();
}
function loadCase(){const c=current().cases[caseIndex];signals=c.signals.slice();savedSignals=signals.slice();modified=false;lastCase=null;renderSignals();setButtons()}
function renderSignals(){const wrap=$('#signals');wrap.replaceChildren();current().features.forEach((feat,i)=>{const row=el('div','signal',undefined,wrap),lab=el('label','',feat+' (fictional 0–100)',row),range=document.createElement('input');range.type='range';range.min='0';range.max='100';range.step='1';range.value=signals[i];lab.append(range);const output=el('output','',String(signals[i]),row);range.addEventListener('input',()=>{signals[i]=Number(range.value);output.textContent=String(signals[i]);modified=signals.some((v,k)=>v!==savedSignals[k]);lastCase=null;$('#reference').textContent='Case changed. Run the model again to evaluate this fictional signal set.';$('#score').textContent='—';$('#meter-fill').style.width='0%';$('#prediction').textContent='Awaiting a new experiment.';$('#explanation').replaceChildren(el('p','muted','Run model to compute the new explanation.'));$('#case-comparison').replaceChildren();setButtons()})})}
$('#case').addEventListener('change',()=>{caseIndex=Number($('#case').value);loadCase();if(ready)safeAction(refresh)});
$('#model').addEventListener('change',()=>{mod=$('#model').value;if(ready)safeAction(refresh)});
$('#reset').addEventListener('click',()=>{loadCase();if(ready)safeAction(refresh)});
$('#run').addEventListener('click',()=>safeAction(runCase));
function addBar(parent,label,v,max,txt){const r=el('div','explanation-row',undefined,parent);el('span','',label,r);const b=el('div','bar',undefined,r);const fill=el('span','',undefined,b);fill.style.width=Math.min(100,Math.abs(v)/Math.max(.00001,max)*100)+'%';el('span','',txt,r)}
function runCase(){
 const sc=current(),m=sc.models[mod],threshold=Number($('#threshold').value)/100,p=predict(m,signals),other=mod==='logistic'?'forest':'logistic',q=predict(sc.models[other],signals);
 const predicted=p>=threshold?1:0,c=sc.cases[caseIndex];
 $('#score').textContent=(100*p).toFixed(3)+'%';$('#meter-fill').style.width=(p*100)+'%';$('#prediction').textContent='Synthetic class '+predicted+' at threshold '+threshold.toFixed(2)+'. Decision uses the unrounded score; this is not a disease risk.';
 $('#reference').textContent=modified?'Modified fictional case. No known reference label for this altered example.':'Generated reference label: '+c.label+' · '+(predicted===c.label?'Model matches reference.':'Model disagrees with reference.');
 $('#model-type').textContent=name(mod)+' · Go';
 const exp=$('#explanation');exp.replaceChildren();
 if(mod==='logistic'){const contributions=m.coef.map((coef,i)=>coef*signals[i]/100), mx=Math.max(...contributions.map(Math.abs),.001);el('p','muted','Signed feature contributions to log-odds (not causal effects). Intercept '+m.intercept.toFixed(3)+'.',exp);contributions.forEach((v,i)=>addBar(exp,sc.features[i],v,mx,(v>=0?'+':'')+v.toFixed(2)))}
 else {el('p','muted','Global training feature importance across the forest, not an individual-case explanation or causal impact.',exp);m.importance.forEach((v,i)=>addBar(exp,sc.features[i],v,Math.max(...m.importance),pct(v)))}
 const comp=$('#case-comparison');comp.replaceChildren();el('span','',name(mod)+': '+pct(p),comp);el('span','',name(other)+': '+pct(q),comp);
 lastCase={warning:'Fictional synthetic experiment. Not a clinical risk, diagnosis or patient report.',creator:'Vaibhav Lande',scenario,model:mod,case:modified?'modified synthetic case':c.name,signals:signals.slice(),reference:modified?null:c.label,classScore:p,classPrediction:predicted,threshold,otherModel:other,otherScore:q};setButtons();
}
function metricsPanel(m){const wrap=$('#metrics');wrap.replaceChildren();const fields=[['Accuracy',pct(m.accuracy)],['Precision',pct(m.precision)],['Recall',pct(m.recall)],['Specificity',pct(m.specificity)],['F1 score',pct(m.f1)],['ROC AUC',m.aucDefined?dec(m.auc):'Undefined'],['Brier loss',dec(m.brier)],['Fictional rows',String(m.n)]];
 for(const [label,v] of fields){const box=el('div','metric',undefined,wrap);el('small','',label,box);el('b','',v,box)}
}
function writeMatrix(m){const wrap=$('#confusion');wrap.replaceChildren();const grid=el('div','cm',undefined,wrap);for(const [v,l,e] of [[m.tn,'True negative',false],[m.fp,'False positive',true],[m.fn,'False negative',true],[m.tp,'True positive',false]]){const card=el('div',e?'error-cell':'',undefined,grid);el('b','',String(v),card);el('small','',l,card)}}
function writeCalibration(m){const wrap=$('#calibration');wrap.replaceChildren();el('p','cal-legend','Score (purple) · Observed label rate (teal) · n',wrap);const rows=el('div','calibration',undefined,wrap);m.bins.forEach((b,i)=>{const r=el('div','cal-row',undefined,rows);el('span','',i*10+'–'+(i+1)*10+'%',r);for(const [value,klass] of [[b.mean,'bar'],[b.observed,'bar actual']]){const track=el('div',klass,undefined,r),fill=el('span','',undefined,track);fill.style.width=(b.count?value*100:0)+'%';track.title=b.count?pct(value):'No samples'}el('span','',String(b.count),r)})}
function writeComparison(a,b){const wrap=$('#compare');wrap.replaceChildren();const holder=el('div','table-wrap',undefined,wrap),table=el('table','',undefined,holder),h=el('thead','',undefined,table),tr=el('tr','',undefined,h);for(const k of ['Algorithm','Accuracy','Recall','F1','ROC AUC','Brier'])el('th','',k,tr);
 const body=el('tbody','',undefined,table);for(const [key,m] of [['logistic',a],['forest',b]]){const row=el('tr','',undefined,body);for(const v of [name(key),pct(m.accuracy),pct(m.recall),pct(m.f1),m.aucDefined?dec(m.auc):'—',dec(m.brier)])el('td','',v,row)}
}
function runEvaluation(){
 const sc=current(),setname=$('#dataset').value,set=sc.sets[setname],threshold=Number($('#threshold').value)/100;
 $('#threshold-value').textContent=threshold.toFixed(2);
 const log=evaluate(set.labels,set.logistic,threshold),forest=evaluate(set.labels,set.forest,threshold),m=mod==='logistic'?log:forest;
 metricsPanel(m);writeMatrix(m);writeCalibration(m);writeComparison(log,forest);
 const base=sc.models[mod].metrics.test,shift=sc.models[mod].metrics.shift;
 $('#shift-note').textContent='At the original 0.50 threshold, '+name(mod)+' scored '+pct(base.accuracy)+' accuracy on the ordinary generated holdout and '+pct(shift.accuracy)+' on the shifted challenge. Brier loss '+dec(base.brier)+' → '+dec(shift.brier)+'. Changes in artificial data distributions can alter performance. No clinical generalization is established.';
 lastMetrics={warning:'Fictional synthetic data only, not clinical validation.',creator:'Vaibhav Lande',scenario,model:mod,dataset:setname,threshold,logistic:log,forest};setButtons();
}
function refresh(){runCase();runEvaluation()}
$('#dataset').addEventListener('change',()=>{if(ready)safeAction(runEvaluation)});
$('#threshold').addEventListener('input',()=>{if(ready)safeAction(refresh)});
$('#reset-threshold').addEventListener('click',()=>{$('#threshold').value='50';if(ready)safeAction(refresh)});
function download(name,content,type){const blob=new Blob([content],{type}),a=document.createElement('a'),u=URL.createObjectURL(blob);a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)}
$('#export-case').addEventListener('click',()=>{if(lastCase)download('Health-AI-Testing-fictional-case.json',JSON.stringify(lastCase,null,2),'application/json')});
$('#export-metrics').addEventListener('click',()=>{if(lastMetrics)download('Health-AI-Testing-synthetic-metrics.json',JSON.stringify(lastMetrics,null,2),'application/json')});
$('#export-data').addEventListener('click',()=>{if(!lastMetrics)return;const s=current().sets[$('#dataset').value],lines=['synthetic_case,signal_a,signal_b,signal_c,signal_d,synthetic_label,logistic_score,forest_score'];for(let i=0;i<s.labels.length;i++)lines.push([i+1,...s.signals[i],s.labels[i],s.logistic[i].toFixed(8),s.forest[i].toFixed(8)].join(','));download('Health-AI-Testing-generated-'+scenario+'-'+$('#dataset').value+'.csv',lines.join('\n')+'\n','text/csv')});
populate();
async function init(){try{if(typeof Go!=='function')throw Error('Go WebAssembly runtime unavailable');const go=new Go();const response=await fetch('engine.wasm.gz');if(!response.ok)throw Error('Could not load engine');let binary=await response.arrayBuffer();const bytes=new Uint8Array(binary);if(bytes[0]===31&&bytes[1]===139){if(typeof DecompressionStream!=='function')throw Error('Browser needs modern gzip support');binary=await new Response(new Blob([binary]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()}const result=await WebAssembly.instantiate(binary,go.importObject);void go.run(result.instance);if(typeof globalThis.healthPredictGo!=='function'||typeof globalThis.healthMetricsGo!=='function')throw Error('Go engine did not initialize');ready=true;status('Go WASM ready');refresh();setButtons()}catch(e){status('Engine unavailable: '+e.message,true);console.error(e)}}
if(document.readyState==='loading')window.addEventListener('DOMContentLoaded',init,{once:true});else init();
