import warnings; warnings.filterwarnings('ignore')
import json, joblib, pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
cfg = json.load(open(BASE/'cvd_models/model_config.json'))
COLS = cfg['feature_columns']
scaler = joblib.load(BASE/'cvd_models/robust_scaler.pkl')
mlp = joblib.load(BASE/'cvd_models/mlp_cvd_model.pkl')
rf  = joblib.load(BASE/'cvd_models/rf_cvd_model.pkl')
threshold = cfg['optimal_threshold']

def feat(age,gender,height,weight,sbp,dbp,chol,gluc,smoke,alco,active):
    bmi=weight/(height/100)**2; pp=sbp-dbp
    hyp = 1 if sbp>=140 or dbp>=90 else 0
    row=[age*365.25,gender,height,weight,sbp,dbp,chol,gluc,smoke,alco,active,
         age,age/10,bmi,0 if bmi<18.5 else 1 if bmi<25 else 2 if bmi<30 else 3,
         pp,dbp+pp/3,sbp/(dbp+1e-6),
         hyp,
         1 if (130<=sbp<140 or 85<=dbp<90) else 0,
         1 if sbp>=160 or dbp>=100 else 0,
         int(smoke)+int(alco)+(1-int(active)),
         age*bmi,age*sbp,chol*gluc,sbp*bmi,chol+gluc+hyp]
    return pd.DataFrame([row],columns=COLS)

profiles=[
    (65,2,168,100,170,105,3,3,1,1,0,'High-risk A'),
    (70,2,168,120,180,110,3,3,1,1,0,'Extreme'),
    (55,2,175,90,150,95,3,2,1,0,0,'Moderate'),
    (45,1,160,65,120,80,1,1,0,0,1,'Healthy'),
]

print(f"{'Profile':22s}  {'MLP':>7}  {'RF':>7}  {'Ensemble':>10}  Risk")
print("-"*60)
for p in profiles:
    X = scaler.transform(feat(*p[:11]))
    pm = float(mlp.predict_proba(X)[:,1][0])
    pr = float(rf.predict_proba(X)[:,1][0])
    ens = pm*0.55 + pr*0.45
    risk = "HIGH" if ens >= threshold else "LOW"
    print(f"{p[11]:22s}  {pm*100:6.1f}%  {pr*100:6.1f}%  {ens*100:9.1f}%  {risk}")
