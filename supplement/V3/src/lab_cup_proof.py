from frustum_view import Trace,glass,M,B,R,CAM,Image,np,json
from pathlib import Path
if __name__=='__main__':
    out=B/'output/pdf/art'
    final={}
    for i,frames in [(11,[3770,3810,3820,3836,3906,4210,4750,4778,5100,5310]),(47,[3718,3730,3740,3750,3760,3790])]:
        samples=[]
        for phase,tag in [('Before','pp'),('After','pt')]:
            q=Trace(tag+str(i),'Taper'+phase)
            v=float(q.t.h['filled_ml'])
            obs=[float(q.main[-1]),float(q.loss['fine'][-1])]
            assert abs(v-float(q.t.status[-1,2]))<1e-6
            chk=[]
            for frame in frames:
                n=frame-q.m;assert not n%2
                water=q.t.d['fluid'][frame]
                sheet=Image.new('RGB',(646,455),CAM)
                sheet.paste(glass(state=water,w=316,h=442,up=2),(3,0))
                sheet.paste(glass(raw=q.p[n//2],w=316,h=442,up=2),(326,0))
                sheet.save(out/f'liquid{phase}{i}_{frame}.png')
                chk.append([frame,float(v-water[6]),float(v-q.loss['standard'][n]),float(v-q.loss['fine'][n])])
            samples.append(dict(measured=obs,trace=q.checks,frames=chk))
            print(i,phase,np.round(np.array(chk),2).tolist(),flush=True)
            del q
        final[str(i)]=samples
    (B/'records/analysis/lab_cup_compare.json').write_text(json.dumps(final,indent=1))
    print('VERIFIED')
