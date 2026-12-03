from pathlib import Path
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os, json, math, webbrowser, threading, re
import inference as m
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
held=pd.read_csv(ROOT/'demo_examples/heldout_shots_12.csv')

def decode(row):
    d={k:float(row[k]) for k in m.NUMERICAL_FEATURES+m.BINARY_CONTEXT_COLS if k not in ('distance_to_goal','shot_angle_rad')}
    for k,opts in m.CATEGORY_OPTIONS.items():
        d[k]=next((v for v in opts if row[k+'_'+v]==1),m.CATEGORICAL_GROUPS[k])
    return d

def predict(d):
    # Do not accept target labels or user-provided derived geometry from UI.
    allowed=set(m.NUMERICAL_FEATURES+m.BINARY_CONTEXT_COLS+list(m.CATEGORY_OPTIONS))-{'distance_to_goal','shot_angle_rad'}
    d={k:v for k,v in d.items() if k in allowed}
    if set(d)!=allowed: raise ValueError('All shot controls are required')
    for k,opts in m.CATEGORY_OPTIONS.items():
        if d[k] not in opts: raise ValueError('Unsupported '+k)
    for k in m.BINARY_CONTEXT_COLS:
        if d[k] not in (0,1): raise ValueError('Invalid flag '+k)
    for k,lo,hi in [('x',0,120),('y',0,80),('defenders_in_cone',0,10),('closest_defender_dist',0,150),('gk_distance_to_goal',0,150)]:
        d[k]=float(d[k]);
        if not lo<=d[k]<=hi: raise ValueError('Invalid '+k)
    if d['defenders_in_cone']%1: raise ValueError('Defender count must be integer')
    X,_,_=m.prepare_features_for_inference(pd.DataFrame([d])); p,l=m.predict_from_aligned_features(X)
    scaled=X.copy();scaled[m.NUMERICAL_FEATURES]=m.scaler.transform(X[m.NUMERICAL_FEATURES]);
    warnings=[]
    if d['open_goal'] and d['gk_in_cone']: warnings.append('Open goal and goalkeeper in cone are inconsistent; treat as hypothetical only.')
    if d['one_on_one'] and d['defenders_in_cone']>0: warnings.append('One-on-one with defenders in cone may be inconsistent.')
    return dict(mlp=float(p[0]),lr=float(l[0]),geometry=m.calculate_shot_geometry(d['x'],d['y']),features=[dict(name=k,raw=float(X.iloc[0][k]),scaled=float(scaled.iloc[0][k])) for k in m.FEATURE_COLUMNS],warnings=warnings)

def verify():
    rows=[]
    for i,r in held.iterrows():
        d=decode(r); p=predict(d); exp=float(r.expected_mlp_probability); lr=float(r.expected_logistic_probability)
        rows.append(dict(id=i+1,inputs=d,actual=int(r.actual_goal),expected=exp,expected_lr=lr,live=p['mlp'],live_lr=p['lr'],error=abs(exp-p['mlp']),lr_error=abs(lr-p['lr'])))
    return rows

# The exported historical tables are genuine test-set aggregates, not individual matches.
VIS=ROOT/'results/soccer_visualizations'
ZONES=pd.read_csv(VIS/'shooting_zone_analysis.csv')
DIST=pd.read_csv(VIS/'distance_analysis.csv')
ANGLES=pd.read_csv(VIS/'angle_analysis.csv')
DEF=pd.read_csv(VIS/'defender_analysis.csv')

def group(row,label,zone=False):
    n=int(row['Shots' if zone else 'shots'])
    a=float(row['Actual Goal Rate (%)' if zone else 'actual_rate'])/100
    k=int(row['Actual Goals']) if zone else round(n*a)
    p=k/n; z=1.96; den=1+z*z/n
    center=(p+z*z/(2*n))/den; half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return dict(label=label,n=n,goals=k,actual=p,mean=float(row['Predicted Goal Rate (%)' if zone else 'predicted_rate'])/100,ci=[max(0,center-half),min(1,center+half)])

def evidence(d):
    g=m.calculate_shot_geometry(d['x'],d['y']); x=d['x']; y=d['y']; out={}
    # NumPy histogram convention: left inclusive, right exclusive, final edge inclusive.
    for _,r in ZONES.iterrows():
        a,b,c,e=map(float,re.findall(r'\d+',r.Zone))
        if a<=x and (x<b or b==120 and x==b) and c<=y and (y<e or e==80 and y==e):
            out['zone']=group(r,f'{(120-b)*.875:.2f}–{(120-a)*.875:.2f} m out · offset {(c-40)*.85:.2f}–{(e-40)*.85:.2f} m',True); break
    for key,table,edges,val in [('distance',DIST,[0,6,12,18,25,35,float('inf')],g['distance_to_goal']),('angle',ANGLES,[0,10,20,30,40,60,90,180],math.degrees(g['shot_angle_rad']))]:
        ix=min(len(table)-1,int(np.searchsorted(edges[1:],val,side='left')))
        out[key]=group(table.iloc[ix],str(table.iloc[ix,0])+(' StatsBomb units' if key=='distance' else '° (model geometry)'))
    ix=min(3,int(d['defenders_in_cone'])); out['defenders']=group(DEF.iloc[ix],str(DEF.iloc[ix,0]))
    return out

def analyze(d):
    current=predict(d)
    # Batch inference uses exactly the same saved scaler and models as single-shot prediction.
    # Strip extra keys; derived geometry must be recomputed for every hypothetical shot.
    d={k:d[k] for k in set(m.NUMERICAL_FEATURES+m.BINARY_CONTEXT_COLS+list(m.CATEGORY_OPTIONS))-{'distance_to_goal','shot_angle_rad'}}
    for k in m.NUMERICAL_FEATURES:
        if k in d: d[k]=float(d[k])
    points=[dict(d,x=x,y=y) for y in np.arange(2.5,80,5) for x in np.arange(62.5,120,5)]
    counts=list(range(0,max(5,int(d['defenders_in_cone'])+1)))
    cases=points+[dict(d,defenders_in_cone=k) for k in counts]
    X,_,_=m.prepare_features_for_inference(pd.DataFrame(cases)); p,l=m.predict_from_aligned_features(X)
    return dict(current=current,heatmap=[dict(x=float(r['x']),y=float(r['y']),mlp=float(p[i]),lr=float(l[i])) for i,r in enumerate(points)],defenders=[dict(count=k,mlp=float(p[len(points)+i]),lr=float(l[len(points)+i])) for i,k in enumerate(counts)],evidence=evidence(d))

class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*a,**kw): super().__init__(*a,directory=str(ROOT),**kw)
    def send_json(self,d,status=200):
        b=json.dumps(d,allow_nan=False).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
    def do_GET(self):
        if self.path=='/': self.path='/index.html'
        if self.path=='/api/config': return self.send_json({'categories':m.CATEGORY_OPTIONS,'samples':verify(),'metrics':json.loads((ROOT/'results/test_metrics.json').read_text()),'ablation':json.loads((ROOT/'results/ablation.json').read_text())})
        return super().do_GET()
    def do_POST(self):
        try:
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<100000: raise ValueError('Invalid request length')
            d=json.loads(self.rfile.read(size))
            if self.path=='/api/analyze': return self.send_json(analyze(d))
            if self.path=='/api/predict': return self.send_json(predict(d))
            if self.path=='/api/sweep':
                # Controlled position sweep, all other inputs fixed.
                vals=[]
                for x in range(75,120,2):
                    r=predict(dict(d,x=x));vals.append({'x':x,'mlp':r['mlp'],'lr':r['lr']})
                return self.send_json(vals)
            self.send_json({'error':'Unknown endpoint'},404)
        except Exception as e: self.send_json({'error':str(e)},400)

if __name__=='__main__':
    m.torch.set_num_threads(1)
    rows=verify();print('Raw UI replay max MLP error:',max(r['error'] for r in rows));print('Raw UI replay max LR error:',max(r['lr_error'] for r in rows))
    server=ThreadingHTTPServer(('127.0.0.1',8765),Handler)
    print('Open http://127.0.0.1:8765 — Ctrl+C to stop',flush=True)
    threading.Timer(1,lambda:webbrowser.open('http://127.0.0.1:8765')).start()
    server.serve_forever()
