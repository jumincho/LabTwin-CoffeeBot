import numpy as np,json,itertools
a={p['name']:p for p in json.load(open('objects.json',encoding='utf8'))}
for x,y in itertools.combinations(a.values(),2):
 if min(np.minimum(x['max'],y['max'])-np.maximum(x['min'],y['min']))<.001: continue
 for i in x['parts']:
  for j in y['parts']:
   s=np.minimum(i['max'],j['max'])-np.maximum(i['min'],j['min'])
   if s.min()>.00025:print(x['name'],y['name'],i['mesh'],j['mesh'],np.round(s*1000,2))
for k in ('Printers','ConferenceTable','Board','S01','S05','S07','Bookshelf','Machine','Cup'):
 print(k,a[k]['min'])
