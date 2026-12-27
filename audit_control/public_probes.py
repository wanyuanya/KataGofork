"""Independent public geometry, observed field identity and hidden-state noninterference."""
import sys,json,math,tempfile,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
from katatank.native_arena import NativeArena
from katatank.nn_features import encode,encode_public,POS_LEN,TANK_FIELDS,FEATURE_SCHEMA
from katatank.nn_model import build_model,forward
from katatank.trajectory import model_fingerprint
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import save_checkpoint,load_checkpoint

def main():
    torch.manual_seed(81);torch.set_num_threads(2)
    m=build_model("b2c16").eval()
    h=hashlib.sha256()
    for name,t in sorted(m.state_dict().items()):
        a=t.detach().cpu().contiguous().numpy()
        h.update(name.encode()+b"\0"+str(a.dtype).encode()+b"\0"+str(a.shape).encode()+b"\0"+a.tobytes())
    assert model_fingerprint(m)!=h.hexdigest()
    from katatank.public_search import ObservationHistory
    assert not build_model("b7c96h3tfrs-fson-silu-ktq").use_flex_attention
    rebuilds=0
    checks=0;rows=0
    for n in (2,4,6):
        if n==6:
            width=1536;height=math.sqrt(3)*768
            outline=[dict(x=768+768*math.cos(i*math.pi/3),y=height/2+768*math.sin(i*math.pi/3)) for i in range(6)]
        else:
            width=1728 if n==2 else 1536;height=1152 if n==2 else 1536
            outline=[dict(x=x,y=y) for x,y in [(0,0),(width,0),(width,height),(0,height)]]
        mp=dict(width=width,height=height,walls=[],nodes=[],outline=outline)
        a=NativeArena(mp,[dict(x=width/2+180*math.cos(i*2*math.pi/n),y=height/2+180*math.sin(i*2*math.pi/n),angle=0) for i in range(n)],["assault"]*n,seed=77)
        for tick in (0,60,1200,3600,5400,6600,7010,7199):
            a.match.S.tick=tick
            for i in range(n):
                obs,conf=a.observation(i);row=encode_public(*json.loads(json.dumps([obs,conf])))
                s,g,l,cell,prep=row
                for x,y in zip(row,encode(a,i)):np.testing.assert_array_equal(x,y)
                # Separate polygon cross-product reference, including current zone.
                size=max(width,height);grid=(np.arange(POS_LEN)+.5)*size/POS_LEN
                def inside(px,py,points):
                    signs=[]
                    for j,p in enumerate(points):
                        q=points[(j+1)%len(points)]
                        signs.append((q["x"]-p["x"])*(py-p["y"])-(q["y"]-p["y"])*(px-p["x"]))
                    return all(v>0 for v in signs) or all(v<0 for v in signs)
                reference=np.array([[inside(x,y,outline) for x in grid] for y in grid])
                # Floating arithmetic differs on exact boundary points; test
                # points away from edge separately, without weakening other comparisons.
                stable=np.ones_like(reference)
                for p,q in zip(outline,outline[1:]+outline[:1]):
                    gx,gy=np.meshgrid(grid,grid)
                    cross=(q["x"]-p["x"])*(gy-p["y"])-(q["y"]-p["y"])*(gx-p["x"])
                    stable &= np.abs(cross)>1e-7
                np.testing.assert_array_equal(s[0][stable],reference[stable])
                zref=np.array([[inside(x,y,obs["zone"]["outline"]) for x in grid] for y in grid])
                zstable=np.ones_like(reference)
                points=obs["zone"]["outline"]
                for p,q in zip(points,points[1:]+points[:1]):
                    gx,gy=np.meshgrid(grid,grid)
                    cross=(q["x"]-p["x"])*(gy-p["y"])-(q["y"]-p["y"])*(gx-p["x"])
                    zstable &= np.abs(cross)>1e-7
                np.testing.assert_array_equal(s[2][stable&zstable],(reference&zref)[stable&zstable])
                for j in range(n):
                    base=16+j*TANK_FIELDS
                    t=obs["players"][(i+j)%n]
                    assert g[base]==float(t["alive"])
                    assert abs(g[base+5]-t["hp"]/10)<1e-7
                    assert g[base+12]==g[base+15]==g[base+16]==g[base+17]==0
                    assert g[base+14]==(np.float32(obs["self"]["capacityPickupContactTicks"]/60) if j==0 else 0)
                    assert np.all(s[4+j*6+5]==0)
                # Native-only states can differ without altering public inputs.
                b=a.clone()
                for j,t in enumerate(b.match.S.tanks[:n]):
                    t.cooldown+=5;t.inFlight+=2;t.kills+=1;t.ammoAtElim+=1;t.elimTick+=1
                    if j!=i:t.contactAcc+=3
                assert b.observation(i)==a.observation(i)
                for x,y in zip(row,encode(b,i)):np.testing.assert_array_equal(x,y)
                if tick%4==0:
                    # No native match is provided to either reconstruction.
                    o,c=json.loads(json.dumps(a.observation(i)))
                    restored,seat=ObservationHistory().reconstruct(o,c)
                    assert seat==i and restored.observation(i)==(o,c)
                    altered,_=ObservationHistory().reconstruct(*b.observation(i))
                    assert altered.native_state_bytes()==restored.native_state_bytes()
                    for left,right in zip(row,encode(restored,i)):np.testing.assert_array_equal(left,right)
                    rebuilds+=1
                # A visible HP change must affect the correct self feature.
                altered=json.loads(json.dumps(obs));altered["players"][i]["hp"]+=1;altered["self"]["hp"]+=1
                changed=encode_public(altered,conf)[1]
                assert abs(changed[21]-g[21]-.1)<1e-7
                checks+=int((stable&zstable).sum());rows+=1
    t=TrainerStep(m,4)
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"checkpoint.ckpt";save_checkpoint(t,p,"b2c16")
        ck=torch.load(p,map_location="cpu",weights_only=True);assert ck["train_state"]["tank_feature_schema"]==FEATURE_SCHEMA
        ck["train_state"]["tank_feature_schema"]="legacy-private";torch.save(ck,p)
        try:load_checkpoint(p)
        except ValueError:pass
        else:raise AssertionError("old feature schema accepted")
    assert rebuilds==72
    print(json.dumps(dict(public_rebuilds=rebuilds,general_attention=True,public_rows=rows,geometry_cells=checks,private_perturbation_invariance=True,visible_hp_sensitivity=True,legacy_checkpoint_rejected=True)))
if __name__=="__main__":main()
