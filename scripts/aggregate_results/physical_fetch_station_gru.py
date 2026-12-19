from scripts.evaluate import physical_fetch_gru as gru
from scripts.aggregate_results import physical_fetch_stations as S
import numpy as np
import json


def main():
    a,b=(S.C.load('patches',k) for k in ['train','dev'])
    data={}
    for m in (2,4,8):
        train,y,_=S.compose(a,m,True)
        dev,actual,_=S.compose(b,m,False)
        metrics={}
        results={}
        for seed in [17,29,43]:
            report=gru.fit(train,y,dev,seed=seed)
            p=report.pop('decisions')
            report.pop('scores')
            report['state']=report['state'].tolist()
            metrics[seed]=S.score(actual,p)
            results[seed]=dict(**report,decision=p.tolist())
        metrics["mean"]=np.mean(list(metrics.values()),axis=0)
        metrics['recent']=np.asarray(json.loads((S.OUT/'stations.json').read_text())['results'][str(m)]['metrics']['recent']['families'])
        data[m]=dict(metrics=S.C.summarize(metrics),results=results)
        print(m,metrics['mean'].mean(),flush=True)
    with (S.OUT/'stations_gru.json').open('x') as f:
        json.dump(dict(records=data,code=S.C.F.sha(__file__),gru=S.C.F.sha(gru.__file__)),f,allow_nan=False)


if __name__=='__main__':
    main()
