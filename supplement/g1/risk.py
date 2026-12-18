"""Tabular high-level learner. Inputs are oracle conflict categories from the geometry predictor.
Simulated semi-MDP bins represent clear lane, crossing, moving seat, doorway and low friction.
Each step commits to yield for 0.4 s, travel through the conflict corridor, or take a side path.
"""
import numpy as np, json,random
from pathlib import Path
B=Path(__file__).parent
def episode(rng,Q,train,eps):
    s=rng.randrange(1,5)
    initial=s
    duration=rng.uniform(.6,[0,5.0,4.,3.3,60][s])
    gap=rng.uniform(.55,1.55)
    speed=rng.uniform(.32,.55)
    mu=rng.uniform(.065,.23) if s==4 else rng.uniform(.5,.9)
    for i in range(20):
        a=rng.randrange(3) if rng.random()<eps else int(Q[s].argmax())
        terminal=a!=1
        if a==1:
            duration-=.4
            reward=-.105
        elif a==0:
            stopping=speed*speed/(2*.65)+.42
            collision=(0<s<4 and gap-stopping<speed*duration)
            slip=s==4 and .3*speed/.43>mu
            reward=-7. if collision or slip else 2.
        else:
            free_width=rng.uniform(.76,1.05) if s==4 else rng.uniform(.18,.81)
            reward=1.5 if free_width>.65 else -4.
        new=s if duration>0 else 0
        if train:
            Q[s,a]+=.035*(reward+(.974*max(Q[new]) if not terminal else 0)-Q[s,a])
        if terminal:return reward>0,initial
        s=new
    return False,initial
def evaluate(q):
    r=random.Random(819)
    total=np.zeros((4,2),int)
    for j in range(8192):
        r=random.Random(819+j)
        ok,k=episode(r,q,False,0)
        total[k-1]+=np.array([int(ok),1])
    return total.tolist()
def main():
    q=np.zeros((5,3))
    rng=random.Random(42)
    record={'before':evaluate(q)}
    for i in range(30000):episode(rng,q,True,max(.08,.52*(1-i/30000)))
    record.update(dict(after=evaluate(q),table=q.tolist(),choices=q.argmax(1).tolist(),train_episodes=30000))
    print(record);(B/'risk.json').write_text(json.dumps(record,indent=2))
if __name__=='__main__':main()
