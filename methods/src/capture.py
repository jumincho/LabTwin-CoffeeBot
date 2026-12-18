"""Full, unbroken episodes for verification and Isaac Sim RTX replay."""
from balance import *
import os,json
from calm import stabilizer
from tiles import Variable
from proof import watch,header,contact
@configclass
class AuditRoom(Variable):
    inner=watch('Robot/right_inner_link',['Mug','Rinse','Spare'])
    outer=watch('Robot/right_outer_link',['Mug','Rinse','Spare'])
    support=watch('Mug',[],False)
    feet=watch('Robot/.*ankle_roll_link',[],False)
def collect_full(e,args,driver=None,recorder=None):
    start=time.time()
    z=e.zeros
    plan=rl.Agent.load(args.skill) if args.skill!='hand' else None
    st=Brew(e,plan)
    rng=np.random.default_rng(args.seed+9)
    fill=T(rng.choice(args.fill,e.n))
    speed=T(rng.uniform(*args.speed,e.n))
    if driver is not None:fill,speed=driver.initialize(e,fill,speed)
    st.begin(*station_inputs(e.n,args.seed,args.stress),fill=fill)
    if driver is not None:driver.configure(e)
    else:wet_tiles(e,z.long()-1,z.long()-1)
    data=[]
    header0=header(e)
    meta=dict(params=vars(args),lift_frame=st.steps,marks=st.plan.marks)
    if recorder is not None:recorder.start(e,args,meta,header0)
    def snap(j,trip=None):
        drink=(trip is not None)
        if recorder is not None:recorder.push(e,st,trip,driver)
        elif not args.quiet:
            n=trip.nav if drink else None
            frame=dict(body=bodies(e),joints=e.a.joint_pos.torch.clone(),cups=torch.stack([e.cup(i) for i in range(3)],1),
                   panel=keyread(e),finger=contact(e),support=e.scene['support'].data.net_forces_w.torch.clone(),
                   foot=e.scene['feet'].data.net_forces_w.torch.clone(),
                   fluid=trip.fluid if drink else st.fluid,rinse=st.rinse,status=st.status,
                   drive=trip.cmd if drink else torch.stack([z,z,z],1),
                   ctrl=stack(n.i,n.arrival,trip.gap+z,trip.sm.gain,trip.sm.torso) if drink else stack(z,z-1.,st.last[:,7],z,z))
            if driver is not None:frame.update(driver.log())
            data.append(frame)
        if j%500==0:status('MOVE' if drink else 'BREW',j,e,st,start,trip)
    def watch_step(s,j):snap(j)
    st.run(watch_step)
    if not hasattr(args,'run'):
        st.brew.sensor.save(args.tag)
    if os.environ.get('PAPER_STOCK','regular')!='regular':
        # Negative control ends at the station. It must never command a loaded walk.
        assert not st.brew.sensor.accept.any()
        assert st.brew.coffee.max()==0 and st.brew.water.min()>44.9
        assert not st.brew.raised.any()
        # Record actual arm and cup states until after the optional espresso sequence.
        assert recorder is None
        a={k:torch.stack([f[k] for f in data]).cpu().numpy() for k in data[0]}
        np.savez('../records/'+args.tag+'.npz',**header0,**a,meta=json.dumps(meta),fill=fill.cpu().numpy())
        print('STOPPED',args.tag,len(data),float(st.brew.coffee.max()),flush=True)
        return
    status('LIFT',st.steps,e,st,start)
    # Exclude no trials. A non-grasp remains physically empty throughout the transport attempt.
    trip=Trip(e,st,speed)
    damp=stabilizer(e,rl.Agent.load(args.balance),getattr(args,"stability","policy")) if args.balance else None
    sub=[]
    if args.hz200:
        orig=trip.sm.step
        def tick():
            if recorder is not None and hasattr(recorder,'observe_substep'):
                recorder.observe_substep(e.cup())
            else:sub.append(e.cup())
            orig()
        e._apply_action=tick
    for j in range(args.steps):
        if damp:
            if j%9==0:damp.choose(trip)
            damp.apply(trip)
        if driver is not None:driver.before(j,trip)
        trip.step(j*.02,driver)
        if driver is not None:driver.after(j,trip)
        st.rinse=st.brew.wash.observe(e.cup(1))
        snap(j,trip)
    status('END',args.steps,e,st,start,trip)
    if recorder is not None:
        if args.hz200 and hasattr(recorder,'observe_substep'):recorder.observe_substep(e.cup())
        return fill,speed,st
    if args.quiet:return
    info=dict(choices=torch.stack(st.log).cpu().numpy() if st.log else [],meta=json.dumps(meta),fill=fill.cpu().numpy(),speed=speed.cpu().numpy())
    if driver is not None and hasattr(driver,'info'):info.update(driver.info())
    if sub:info['subcup']=torch.stack(sub).cpu().numpy()
    a={k:torch.stack([f[k] for f in data]).cpu().numpy() for k in data[0]}
    print({k:v.shape for k,v in a.items()})
    np.savez('../records/'+args.tag+'.npz',**header0,**info,**a)
def audit_launch(args,fn,cls=AuditRoom):
    cfg=Cfg();cfg.seed=args.seed
    cfg.scene=cls(num_envs=args.n,env_spacing=15.,replicate_physics=True,clone_in_fabric=True)
    if args.hulls:cfg.scene.robot.spawn.usd_path=str(A/'WholeBody.usda')
    for name in ['robot','mug','rinse','spare']:getattr(cfg.scene,name).spawn.activate_contact_sensors=True
    with launch_simulation(cfg):
        e=Coffee(cfg)
        try:
            with torch.no_grad():fn(e,args)
        finally:e.close()
def options():
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=8);p.add_argument('--seed',type=int,default=70188)
    p.add_argument('--skill',default='../models/reach44/iter0150.pt')
    p.add_argument('--balance');p.add_argument('--tag',default='end2end')
    p.add_argument('--stress',type=float,default=1.);p.add_argument('--steps',type=int,default=2860)
    p.add_argument('--fill',type=float,nargs='+',default=[60.,65.,72.])
    p.add_argument('--speed',type=float,nargs=2,default=[.404,.432])
    p.add_argument('--quiet',action='store_true');p.add_argument('--hz200',action='store_true')
    p.add_argument('--stability',default='policy')
    p.add_argument('--hulls',type=int,default=1)
    return p
if __name__=='__main__':
    args=options().parse_args()
    audit_launch(args,collect_full)
