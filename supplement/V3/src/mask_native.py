"""Segment transient foreground in 442 video views. Exclusion map from DINOv2 features and SAM 2.1."""
from pyramid import *
import segment as seg
import inspect
def space(v,scale=1.):
    return read_v(v,576,1024)
def main():
    # Keep the original indices for the training examples.
    full=cameras(True)
    old={v['old']:v for v in full if v['old']>=0}
    meta=[dict(old[i]) for i in range(191)]+[dict(v) for v in full if v['old']<0]
    pairs={}
    for i,v in enumerate(meta):
        pairs[i]=v['i']
        v['i']=i
    assert len(pairs)==len(full) and len(set(pairs.values()))==len(full)
    # Extra foreground seeds at the hopper, cup pickup and beverage panel.
    samples={
      672:[(8,107),(20,118),(5,83)], 696:[(5,57)], 2016:[(5,200),(13,192)],
      2208:[(14,190),(42,177),(8,129)],2256:[(18,187),(17,148),(48,160)]}
    for i,v in enumerate(meta):
        if v['group']=='photo':continue
        t=int(v['source'][6:10])
        if t in samples and not v['test']:
            print('EXTRA',i,t);seg.EXAMPLES[0][i]=samples[t]
    seg.read=space
    f=seg.encode(meta)
    print('FEATURES',len(f))
    density=seg.score(f,meta)
    del f
    m=str(B/'pretrained/sam2')
    model=seg.Sam2Model.from_pretrained(m,local_files_only=True,use_safetensors=True).eval().cuda()
    proc=seg.Sam2Processor.from_pretrained(m,local_files_only=True)
    masks={};stats=[]
    for i in density:
        j=pairs[i]
        binary,ratio=seg.segment(model,proc,space(meta[i]),density[i])
        masks[str(j)]=np.packbits(binary,axis=1)
        stats.append([j,binary.mean(),*ratio])
        if i%20==0:print('SEPARATE',j,meta[i]['source'],round(binary.mean(),5))
    np.savez_compressed(metric/'transient.npz',**masks)
    np.savetxt(metric/'transient.csv',sorted(stats),fmt=['%d']+['%.7f']*4,delimiter=',',header='id,total,arm,cup,shoe',comments='')
    print('SUMMARY',len(masks),np.percentile(np.array(stats)[:,1],[0,10,50,90,100]))
if __name__=='__main__':main()
