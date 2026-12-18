"""Isaac Sim headless smoke test: paired RGB renders and a PhysX drop."""
from pathlib import Path
from importlib.metadata import version
import json
import sys
import traceback

from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "width": 800, "height": 450,
                     "renderer": "RayTracedLighting", "multi_gpu": False, "enable_crashreporter": False})
out = Path(__file__).resolve().parents[1] / "output"
out.mkdir(exist_ok=True)

def test():
    import numpy as np
    from PIL import Image
    import omni.usd
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics
    from isaacsim.core.api import World

    world = World(stage_units_in_meters=1.0, physics_dt=1/60, rendering_dt=1/60)
    stage = omni.usd.get_context().get_stage()
    def box(name, xyz, dims, color, dynamic=False):
        cuboid = UsdGeom.Cube.Define(stage, "/World/" + name)
        cuboid.CreateSizeAttr(1.0)
        cuboid.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        cuboid.AddOrientOp().Set(Gf.Quatf(1.0))
        cuboid.AddScaleOp().Set(Gf.Vec3f(*dims))
        cuboid.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        prim = cuboid.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        if dynamic:
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(1.)
        return cuboid

    box("Floor", (0,0,-.22), (50,50,.2), (.065,.10,.16))
    box("Platform", (0,0,-.06), (2.6,1.7,.12), (.59,.66,.72))
    box("Reference", (-.55,0,.23), (.46,.46,.46), (.01,.30,.48))
    body = box("Drop", (.45,0,1.35), (.46,.46,.46), (.94,.21,.035), True)
    UsdLux.DomeLight.Define(stage,"/World/Sky").CreateIntensityAttr(510.)
    sun = UsdLux.DistantLight.Define(stage,"/World/Key")
    sun.CreateIntensityAttr(2300.)
    sun.CreateAngleAttr(8.)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(30.,-30.,-20.))
    camera = UsdGeom.Camera.Define(stage,"/World/TestCamera")
    camera.CreateFocalLengthAttr(31.)
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(2.25,-4.65,2.85),Gf.Vec3d(0,0,.62),Gf.Vec3d(0,0,1))
    camera.AddTransformOp().Set(view.GetInverse())
    product = rep.create.render_product(str(camera.GetPath()),(800,450))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    def height():
        return float(body.GetPrim().GetAttribute("xformOp:translate").Get()[2])
    def snapshot(name):
        for _ in range(12):
            world.render()
        a = np.asarray(rgb.get_data()).copy()
        print("IMAGE", name, a.shape, a.std(), flush=True)
        assert a.shape[:2] == (450,800) and a[:,:,:3].std() > 5
        a = a[:,:,:3].copy()
        Image.fromarray(a).save(out/(name+".png"))
        return a
    world.reset()
    z0 = height()
    a = snapshot("before")
    heights = []
    import imageio_ffmpeg as ff
    writer = ff.write_frames(str(out/"drop.mp4"), (800,450), fps=30, codec="libx264",
                             macro_block_size=2, output_params=["-movflags","+faststart"])
    writer.send(None)
    try:
        for i in range(120):
            world.step(render=False)
            heights.append(height())
            if i % 2 == 1:
                world.render()
                writer.send(np.ascontiguousarray(rgb.get_data()[:,:,:3]))
    finally:
        writer.close()
    frames, duration = ff.count_frames_and_secs(str(out/"drop.mp4"))
    print("VIDEO", frames, duration, flush=True)
    assert frames == 60
    b = snapshot("after")
    diff = float(np.abs(a.astype(float)-b).mean())
    print("HEIGHT", z0, heights[-1], "RGB_CHANGE", diff, flush=True)
    assert z0 > 1 and .20 < heights[-1] < .26 and abs(heights[-1]-heights[-15]) < .005 and diff > .5
    result = dict(isaacsim=version("isaacsim"), steps=len(heights), dt=1/60, video_frames=frames, start_z=z0,
                  end_z=heights[-1], expected_z=.23, mean_rgb_difference=diff, heights=heights)
    (out/"physics.json").write_text(json.dumps(result,indent=2))
    rgb.detach([product])
    product.destroy()
    world.stop()
    print("SIM_TEST_PASS", flush=True)

try:
    test()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    app.close()
    raise
app.close()
