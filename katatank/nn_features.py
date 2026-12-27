"""Experimental tank-specific raster and global features.
The exact referee state is kept separately for physics/search; rasterization
is lossy. This is NOT the Go feature schema or an official action restriction.
"""
import math
from functools import lru_cache
import numpy as np
from katatank.contract import BATTLE_ACTIONS,TANK_TYPES,legal_actions

FEATURE_SCHEMA="katatank-public-observation-v1"
POS_LEN=19
SPATIAL=4+6*6
TANK_FIELDS=21
GLOBAL=16+6*TANK_FIELDS+1 # reserved neutral Go score-parity input (last column)
ACTIONS=tuple([{}]+[{"tankType":t} for t in TANK_TYPES]+[
    dict(move=m,turn=t,fire=f) for m,t,f in BATTLE_ACTIONS])
ACTION_COUNT=len(ACTIONS)
def action_id(a,prep):
    from katatank.native_arena import action
    a=action(a)
    if prep:return 1+TANK_TYPES.index(a["tankType"]) if "tankType" in a else 0
    return 7+BATTLE_ACTIONS.index((a["move"],a["turn"],a["fire"]))

def zone_scale(s):
    t=s.tick/60.
    if t<=s.stormStart:return 1.
    if t<=s.holdS:return 1.+(s.holdScale-1.)*(t-s.stormStart)/(s.holdS-s.stormStart)
    if t<=s.holdE:return s.holdScale
    if t<s.stormEnd:return s.holdScale+(s.finalScale-s.holdScale)*(t-s.holdE)/(s.stormEnd-s.holdE)
    return s.finalScale

@lru_cache(maxsize=32)
def wall_grid(cell,walls):
    """Geometry only. Keys contain every endpoint, never a mutable map id."""
    x,y=np.meshgrid((np.arange(POS_LEN)+.5)*cell,(np.arange(POS_LEN)+.5)*cell)
    grid=np.zeros_like(x,dtype=bool)
    for ax,ay,bx,by in walls:
        dx=bx-ax;dy=by-ay
        t=np.clip(((x-ax)*dx+(y-ay)*dy)/max(dx*dx+dy*dy,1e-12),0,1)
        grid|=(x-ax-t*dx)**2+(y-ay-t*dy)**2<=cell*cell/2
    grid.flags.writeable=False
    return grid

def encode_public(obs,configuration):
    """Only documented public state. No native state, inference of hidden
    cooldown, kill/elim history, bullet bounces or opponent pickup progress.
    Retain established projection shapes; unobservable slots are neutral zero.
    """
    players=obs["players"];n=len(players)
    if n not in (2,4,6):raise ValueError("player count")
    ids=[p["id"] for p in players];me=obs["self"]
    if len(set(ids))!=n or me["id"] not in ids:raise ValueError("player identity")
    seat=ids.index(me["id"])
    if configuration["playerId"]!=me["id"]:raise ValueError("configuration seat mismatch")
    if configuration["physicsHz"]!=60 or configuration["decisionHz"]!=15:raise ValueError("unsupported timing")
    mp=obs["map"];zone=obs["zone"];pickup=obs["capacityPickup"]
    width,height=float(mp["width"]),float(mp["height"]);size=max(width,height)
    cx,cy=float(zone["cx"]),float(zone["cy"])
    if min(width,height)<=0 or not all(math.isfinite(v) for v in (width,height,cx,cy)):raise ValueError("map dimensions")
    cell=size/POS_LEN
    x,y=np.meshgrid((np.arange(POS_LEN)+.5)*cell,(np.arange(POS_LEN)+.5)*cell)
    outline=mp["outline"]
    if len(outline)<3:raise ValueError("map outline")
    edges=[]
    for i,p in enumerate(outline):
        q=outline[(i+1)%len(outline)]
        ax,ay=float(p["x"]),float(p["y"]);dx=float(q["x"])-ax;dy=float(q["y"])-ay
        norm=math.hypot(dx,dy)
        if norm<=0 or not math.isfinite(norm):raise ValueError("degenerate outline")
        nx,ny=-dy/norm,dx/norm
        h=(cx-ax)*nx+(cy-ay)*ny
        if h<0:nx,ny,h=-nx,-ny,-h
        if not h>0 or not math.isfinite(h):raise ValueError("invalid zone center")
        edges.append((ax,ay,nx,ny,h))
    def inside(scale):
        if scale<=0:return np.zeros_like(x,dtype=bool)
        mask=np.ones_like(x,dtype=bool)
        for ax,ay,nx,ny,_ in edges:
            mask &= (x-(cx+(ax-cx)*scale))*nx+(y-(cy+(ay-cy)*scale))*ny>0
        return mask
    mask=inside(1.)
    if not mask.any():raise ValueError("empty map mask")
    sp=np.zeros((SPATIAL,POS_LEN,POS_LEN),np.float32)
    scale=float(zone["scale"])
    if not math.isfinite(scale) or not 0<=scale<=1:raise ValueError("zone scale")
    sp[0]=mask;sp[2]=inside(scale)&mask
    walls=tuple((float(w["x1"]),float(w["y1"]),float(w["x2"]),float(w["y2"])) for w in mp["walls"])
    sp[1]=wall_grid(cell,walls)&mask
    def valid_cell(px,py):
        iy=min(POS_LEN-1,max(0,int(py/cell)));ix=min(POS_LEN-1,max(0,int(px/cell)))
        if mask[iy,ix]:return iy,ix
        return np.unravel_index(np.argmin(np.where(mask,(x-px)**2+(y-py)**2,np.inf)),mask.shape)
    if pickup["available"]:
        iy,ix=valid_cell(pickup["x"],pickup["y"]);sp[3,iy,ix]=1
    by_owner={p:[] for p in ids}
    for bullet in obs["bullets"]:
        if bullet["ownerId"] not in by_owner:raise ValueError("unknown bullet owner")
        by_owner[bullet["ownerId"]].append(bullet)
    glob=np.zeros(GLOBAL,np.float32)
    glob[:16]=[obs["tick"]/7200,configuration["maxSeconds"]/120,width/1728,height/1728,cx/size,cy/size,
        min(e[4] for e in edges)/size,zone["startSeconds"]/120,zone["holdStartSeconds"]/120,
        zone["holdEndSeconds"]/120,zone["endSeconds"]/120,math.sqrt(zone["holdAreaRatio"]),math.sqrt(zone["finalAreaRatio"]),
        float(pickup["available"]),obs["rules"]["capacityPickupContactDistance"],n/6]
    for j in range(n):
        t=players[(seat+j)%n];base=16+j*TANK_FIELDS;bullets=by_owner[t["id"]]
        contact=me["capacityPickupContactTicks"]/60 if j==0 else 0.
        glob[base:base+TANK_FIELDS]=[float(t["alive"]),t["x"]/size,t["y"]/size,math.cos(t["angle"]),math.sin(t["angle"]),
            t["hp"]/10,t["maxHp"]/10,t["moveSpeed"]/200,t["turnSpeed"]/5,t["bulletSpeed"]/250,t["maxBullets"]/20,
            len(bullets)/20,0.,t["outsideSeconds"]/120,contact,0.,0.,0.,TANK_TYPES.index(t["tankType"])/5,
            t["tankTypeChangesRemaining"],1.]
        b=4+j*6
        if t["alive"]:
            iy,ix=valid_cell(t["x"],t["y"]);sp[b,iy,ix]=1
        for bullet in bullets:
            iy,ix=valid_cell(bullet["x"],bullet["y"])
            sp[b+1,iy,ix]+=1/20;sp[b+2,iy,ix]+=bullet["vx"]/250
            sp[b+3,iy,ix]+=bullet["vy"]/250;sp[b+4,iy,ix]+=bullet["age"]/10
        # b+5 (private bounce count) intentionally zero.
    prep=obs["phase"]=="preparation"
    legal=np.zeros(ACTION_COUNT,dtype=bool)
    terminal=obs["tick"]>=configuration["maxSeconds"]*configuration["physicsHz"] or sum(bool(p["alive"]) for p in players)<=1
    if not terminal:
        for a in legal_actions(obs):legal[ACTIONS.index(a)]=True
    iy,ix=valid_cell(me["x"],me["y"])
    if not np.isfinite(glob).all() or not np.isfinite(sp).all():raise ValueError("nonfinite public features")
    return sp,glob,legal,iy*POS_LEN+ix,prep

def encode(arena,seat):
    if not 0<=seat<arena.n:raise ValueError("seat")
    # Internal read only. The vendor constructs fresh player/projectile records.
    # Its map is shared, but no Python object escapes via the numerical result.
    sp,g,l,cell,prep=encode_public(*arena.match._build_obs_conf(seat))
    # Shortened private regression fixtures end before the public 120s limit;
    # terminal nodes bypass network evaluation. Mask them for legacy tests.
    if arena.terminal:l[:]=False
    return sp,g,l,cell,prep
