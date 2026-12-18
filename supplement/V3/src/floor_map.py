"""Signed 2D distance maps of the same static USD collision solids used to walk the G1.
Channels correspond to foot, torso and extended cup. Moving actors are excluded.
"""
import json,numpy as np,hashlib
from scipy.ndimage import distance_transform_edt
from pathlib import Path
b=Path(__file__).resolve().parents[1]
data=json.loads((b/'web/export/meta.json').read_text())
dx=.015
W,H=540,780
yy,xx=np.indices((H,W),dtype=np.float32)*dx
masks=np.zeros((3,H,W),bool)
for obj in data['stage']:
    m=np.array(obj['m']).reshape(4,4)
    X,Y,Z=m[3,:3];a,c,h=np.linalg.norm(m[:3,:3],axis=1)/2
    if Z+h<.022 or Z-h>1.42:continue
    s=m[0,1]/(2*a);u=m[0,0]/(2*a)
    x=(xx-X)*u+(yy-Y)*s;y=(yy-Y)*u-(xx-X)*s
    inside=(np.abs(x)<=a)&(np.abs(y)<=c)
    for k,(lo,hi) in enumerate([(.035,.52),(.49,1.29),(.781,.913)]):
        if Z+h>lo and Z-h<hi:masks[k]|=inside
masks[:,0]=True;masks[:,-1]=True;masks[:,:,0]=True;masks[:,:,-1]=True
def dist(m):return (distance_transform_edt(~m)-distance_transform_edt(m))*dx
vol=np.stack([dist(m) for m in masks]).astype('<f4')
x=np.load(b/'records/retreat36.npz')['body'][2777:4855,0,0,:2]
c=np.load(b/'records/retreat36.npz')['cups'][2777:4855,0,0,:2]
def query(v,x):
    i,j=np.round(x/dx).astype(int).T
    return v[j,i]
print('DEFAULT_CLEARANCE',np.array([np.percentile(query(g,z),[0,1,5,50]) for g,z in zip(vol,[x,x,c])]))
print('VOLUME',vol.shape,vol.min(),vol.max())
assert hashlib.sha256((b/'assets/VariableRoom.usda').read_bytes()).hexdigest()==data['hash']
np.savez(b/'suite/volume.npz',sdf=vol,dx=dx,base=data['hash'])
