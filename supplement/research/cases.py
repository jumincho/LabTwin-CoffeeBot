"""Scenario contract. A row and elapsed time determine obstacle motion independently of the robot."""
import numpy as np, json,hashlib
from pathlib import Path
families=['clear','cross','reverse','linger','chair','door_run','turn_back','pair','door_chair','counterflow','feint_pair','late_door']
fields='kind x0 y0 yaw xline yline onset speed hold sx sy offset speed2 fill noise swing'.split()
def make(split,n,seed):
    r=np.random.default_rng(seed)
    U=lambda a,b:r.uniform(a,b,n)
    kind=np.arange(n)%8 if split!='ood' else 8+np.arange(n)%4
    r.shuffle(kind)
    ood=split=='ood'
    a=np.stack([kind,U(1.5,1.94),U(7.45,7.82),U(-.11,.11),U(1.48,1.95),U(5.79,6.61),
       U(.1,2.9) if not ood else U(.75,3.15),U(.58,1.53) if not ood else U(1.45,2.15),
       U(.3,1.6),U(-.20,.20),U(-.13,.13),U(.58,1.6),U(.63,1.68),U(.048,.053),U(.003,.022 if not ood else .048),U(.37,.85)],1)
    return a.astype('f')
if __name__=='__main__':
    d=Path('suite');d.mkdir(exist_ok=True)
    for split,n,seed in [('train',32768,11001),('val',512,22001),('id',1024,33001),('ood',1024,44001)]:
        a=make(split,n,seed);np.save(d/(split+'.npy'),a)
        np.savetxt(d/(split+'.csv'),a,delimiter=',',header=','.join(fields),comments='',fmt='%.9g')
        print(split,n,hashlib.sha256(a.tobytes()).hexdigest())
    (d/'schema.json').write_text(json.dumps(dict(fields=fields,families=families),indent=2))
