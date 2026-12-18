"""Photometry on matched, unaligned RGB previews. No image registration or fitted color transforms."""
from pathlib import Path
import numpy as np, json,hashlib,cv2
B=Path(__file__).resolve().parents[1]
S={'ceiling':(176,24,227,55),'light':(106,8,135,23),'paint':(139,127,161,186),'transom':(188,115,223,125),
   'door':(223,220,257,252),'poster':(231,137,251,183),'floor_far':(220,295,264,354),'floor_near':(150,365,191,423)}
def luma(p):return p@np.array([.2126,.7152,.0722])
def measure(im):
    ans={}
    for key,(x0,y0,x1,y1) in S.items():
        h,w=im.shape[:2]
        p=im[round(y0*h/435):round(y1*h/435),round(x0*w/326):round(x1*w/326)].reshape(-1,3)
        y=luma(p)
        ans[key]=dict(n=len(y),median_rgb=np.median(p,axis=0).tolist(),median_Y=float(np.median(y)),sigma_Y=float(y.std()))
    return ans
def read(n,out):
    f=B/'tmp'/(n+'.png')
    out[n]=hashlib.sha256(f.read_bytes()).hexdigest()
    return cv2.imread(str(f),1)[:,:,::-1]
def main():
    out={};hashes={}
    for cam in (3,369):
        orig=read(f'doorRaw{cam}',hashes)
        q={}
        for key in ['entry_q1','entry_q2','entry_q3','entry_q5','entry_final','entry_refined']:
            file=key+f'_C{cam:03d}'
            if not (B/'tmp'/(file+'.png')).is_file():continue
            img=read(file,hashes)
            h,w=img.shape[:2]
            a=cv2.resize(orig,(w,h),interpolation=cv2.INTER_AREA)
            diff=np.abs(img.astype('f')-a)
            entry=dict(width=w,height=h,rgb_mae=float(diff.mean()),psnr=float(20*np.log10(255/np.sqrt((diff*diff).mean()))))
            if cam==3:
                one=measure(a);two=measure(img)
                d=[abs(one[k]['median_Y']-two[k]['median_Y']) for k in S]
                entry.update(source=one,model=two,patch_mean_abs_Y=float(np.mean(d)))
            q[key]=entry
            print(cam,key,w,h,round(entry['rgb_mae'],2),round(entry['psnr'],2),round(entry.get('patch_mean_abs_Y',0.),3),flush=True)
        out['C'+str(cam).zfill(3)]=q
    result=dict(note='In-sample photometric diagnostics. C003 supplied appearance, marks and tuning. C369 includes a real hand and cup and supplied patches. C003 regions were selected after preview. The first four passes use 10 spp at 45%. Full resolution is shown separately. No intensity offset, pixel warping or shift fitting.',regions_326_by_435=S,bt709_coefficients=[.2126,.7152,.0722],raw_rgb_scale=255,images=out,sha256=hashes)
    name='entry_photometry' if 'entry_refined' in out['C369'] else 'entry_preview'
    (B/'records/analysis'/(name+'.json')).write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
