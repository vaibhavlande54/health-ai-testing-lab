"""Train on invented, unitless signals. No real persons, tests, or diagnoses."""
from pathlib import Path
import json, csv
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, brier_score_loss, confusion_matrix, log_loss
ROOT=Path(__file__).resolve().parents[1]
SCENARIOS={
 "metabolic":{"title":"Metabolic pattern","name":"Synthetic blood-sugar research context","features":["Signal A","Signal B","Signal C","Signal D"],"coefs":[3.1,1.6,-1.4,0.9],"interaction":2.3},
 "cardiac":{"title":"Cardiovascular pattern","name":"Synthetic heart-health research context","features":["Signal A","Signal B","Signal C","Signal D"],"coefs":[2.4,2.9,-0.8,0.4],"interaction":-2.1},
 "respiratory":{"title":"Respiratory pattern","name":"Synthetic respiratory research context","features":["Signal A","Signal B","Signal C","Signal D"],"coefs":[1.0,2.7,-1.8,1.9],"interaction":3.0}}
def data(n,seed,sc,shift=False):
 rng=np.random.default_rng(seed)
 x=rng.beta(2.4 if not shift else 3.7,2.4 if not shift else 1.8,(n,4))
 x=np.rint(x*100).astype(int)
 z=x/100-0.5
 w=np.array(sc["coefs"])
 # Fictional annotation mechanism, intentionally noisy. This has no clinical basis.
 logits= z@w+sc["interaction"]*z[:,0]*z[:,1]+(0.5 if shift else 0.0)+rng.normal(0,0.32,n)
 p=1/(1+np.exp(-logits))
 y=(rng.random(n)<p).astype(int)
 return x,y
def model_export(m):
 if isinstance(m,LogisticRegression):
  return {"type":"logistic","coef":m.coef_[0].tolist(),"intercept":float(m.intercept_[0])}
 trees=[]
 for est in m.estimators_:
  t=est.tree_
  vals=t.value[:,0,:]
  probs=vals[:,1]/np.maximum(vals.sum(axis=1),1e-12)
  trees.append({"f":t.feature.tolist(),"t":t.threshold.tolist(),"l":t.children_left.tolist(),"r":t.children_right.tolist(),"p":probs.tolist()})
 return {"type":"forest","trees":trees,"importance":m.feature_importances_.tolist()}
def metrics(y,p):
 pred=(p>=.5).astype(int)
 return {"n":len(y),"accuracy":float(accuracy_score(y,pred)),"balanced":float(balanced_accuracy_score(y,pred)),"auc":float(roc_auc_score(y,p)),"brier":float(brier_score_loss(y,p)),"logLoss":float(log_loss(y,p)),"confusion":confusion_matrix(y,pred,labels=[0,1]).tolist()}
def train():
 bundle={"version":"1.0","sklearn":sklearn.__version__,"seed":4801,"scenarios":{}}
 refs=[]
 for i,(key,sc) in enumerate(SCENARIOS.items()):
  seed=4801+i*100
  train_x,train_y=data(2400,seed,sc)
  test_x,test_y=data(800,seed+1,sc)
  shift_x,shift_y=data(600,seed+2,sc,True)
  models={
   "logistic":LogisticRegression(max_iter=1500,random_state=seed),
   "forest":RandomForestClassifier(n_estimators=32,max_depth=5,min_samples_leaf=24,random_state=seed,n_jobs=1)}
  out={"title":sc["title"],"name":sc["name"],"features":sc["features"],"trainSize":len(train_y),"testSize":len(test_y),"shiftSize":len(shift_y),"models":{},"sets":{},"cases":[]}
  for kind,m in models.items():
   m.fit(train_x/100,train_y)
   p=m.predict_proba(test_x/100)[:,1];sp=m.predict_proba(shift_x/100)[:,1]
   out["models"][kind]={**model_export(m),"metrics":{"test":metrics(test_y,p),"shift":metrics(shift_y,sp)}}
   for setname,x,y,pp in [("test",test_x,test_y,p),("shift",shift_x,shift_y,sp)]:
    if setname not in out["sets"]:out["sets"][setname]={"labels":y.tolist(),"signals":x.tolist()}
    out["sets"][setname][kind]=pp.tolist()
   for row, prob in zip(test_x[:16],p[:16]):
    refs.append({"scenario":key,"model":kind,"signals":row.tolist(),"p":float(prob)})
  p=np.array(out["sets"]["test"]["logistic"])
  for idx, name in [(int(np.argmin(p)),"Case 01"),(int(np.argmin(abs(p-.5))),"Case 02"),(int(np.argmax(p)),"Case 03"),(17,"Case 04")]:
   out["cases"].append({"id":idx,"name":name,"signals":test_x[idx].tolist(),"label":int(test_y[idx])})
  bundle["scenarios"][key]=out
  # Full fictional training set is reproducible and available to the learner.
  with (ROOT/"ml"/f"{key}-train.csv").open("w",newline="") as f:
   wr=csv.writer(f);wr.writerow(["signal_a","signal_b","signal_c","signal_d","synthetic_label"]);wr.writerows(np.column_stack((train_x,train_y)))
 (ROOT/"dist"/"model.mjs").write_text("export default "+json.dumps(bundle,separators=(",",":"))+";\n")
 (ROOT/"tests"/"parity.json").write_text(json.dumps(refs))
 for key,v in bundle["scenarios"].items():
  print(key,[(m,round(x["metrics"]["test"]["auc"],3),round(x["metrics"]["shift"]["auc"],3)) for m,x in v["models"].items()])
if __name__=="__main__":train()
