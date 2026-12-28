"""Local trusted archive evaluation; no policy learning or network calls."""
import argparse, gzip, hashlib, io, json, random, sys, tempfile, zipfile
from functools import lru_cache
from pathlib import Path

def sha(b): return hashlib.sha256(b).hexdigest()
ARCHIVE_SHA='0e6480792a61afd9307a9c0dc36912699ecdf4d344bebbc405aab9de0053c579'
DUEL_SHA='40955e41722655c356ef4dc1ae86f7827f8f65c90a8cacfaa7578ee75bbe88e4'


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def geometry(board):
    """Group both seats, all seeds and both orientations of every wall."""
    walls = []
    for w in board["walls"]:
        ends = [(float(w[x]), float(w[y])) for x,y in (("x1","y1"),("x2","y2"))]
        walls.append(sorted(ends))
    return sha(json.dumps(sorted(walls), allow_nan=False, separators=(",",":")).encode())


def partition(key):
    bucket = int(key, 16) % 10
    return "holdout" if bucket == 0 else "dev" if bucket < 3 else "train"


@lru_cache(maxsize=1)
def _duel_index(raw):
    if sha(raw) != DUEL_SHA:
        raise ValueError("unrecognized duel archive")
    index = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for path in sorted(z.namelist()):
            if not (path.startswith("2/") and path.endswith(".json")):
                continue
            row = json.loads(z.read(path))
            key = geometry(row["map"])
            if key in index or len(row["spawns"]) != 2:
                raise ValueError("duplicate board or invalid 2P spawns")
            index[key] = path
    return tuple(sorted(index.items()))


def duel_maps(path, split, start, count):
    """Only map, spawns and public seed are consumed. No strategy archive."""
    if split not in ("train","dev","holdout") or start < 0 or count < 1:
        raise ValueError("invalid duel schedule")
    raw = Path(path).read_bytes()
    pool = [(k,p) for k,p in _duel_index(raw) if partition(k) == split]
    if start + count > len(pool):
        raise ValueError("insufficient distinct maps")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for key, member in pool[start:start+count]:
            row = json.loads(z.read(member))
            yield key, row["map"], row["spawns"], int(row["seed"][:12], 16)

def inventory(z):
    roster=json.loads(z.read('work/roster.json'))
    paths={}
    for name,meta in roster.items():
        p='work/src/'+('archive/' if '/' in meta['file'] else '')+meta['file']
        data=z.read(p)
        if sha(data)!=meta['sha256']:raise ValueError('opponent hash mismatch: '+name)
        paths[name]=p
    return roster,paths

def split_maps(z,mode,split):
    items=[]
    for p in z.namelist():
        if not (p.startswith(f'work/data/{mode}_') and p.endswith('.gz')):continue
        row=json.loads(gzip.decompress(z.read(p)))
        # Split by archive map ID, not by index or seat. No current-project overlap.
        held=int(sha(('KataTank-v1:'+row['hash']).encode())[:8],16)%5==0
        if held==(split=='holdout'):items.append((p,row['hash']))
    return sorted(items)

def evaluate(R,archive,hero,mode,count,split,seed,only):
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as temp:
        roster,paths=inventory(z); temp=Path(temp)
        for i,(name,p) in enumerate(paths.items()):
            q=temp/(str(i)+'.py');q.write_bytes(z.read(p));paths[name]=str(q)
        rng=random.Random(seed);maps=split_maps(z,mode,split);rng.shuffle(maps)
        if count>len(maps):raise ValueError('too many distinct maps')
        choices=sorted(roster) if only is None else only
        if len(set(choices))!=len(choices) or len(choices)<mode-1 or any(n not in roster for n in choices):raise ValueError('invalid roster')
        hero_path=paths[hero] if hero in paths else str(Path(hero).resolve())
        hero_sha=sha(Path(hero_path).read_bytes())
        for k,(path,map_id) in enumerate(maps[:count]):
            row=json.loads(gzip.decompress(z.read(path)))
            # Cover roster cyclically in 2P; sample without replacement in multi-player.
            opponents=[choices[k%len(choices)]] if mode==2 else rng.sample(choices,mode-1)
            for seat in range(mode):
                lineup=[paths[n] for n in opponents];lineup.insert(seat,hero_path)
                match=R.LocalMatch(row['map'],row['spawns'],lineup,['scout']*mode,seed=int(row['seed'][:12],16),strict_timeout=True)
                pts,results=match.run();me=next(r for r in results if r['seat']==seat)
                yield dict(mode=mode,map_id=map_id,split=split,seed=row['seed'],seat=seat,opponents=opponents,opponent_sha256={n:roster[n]['sha256'] for n in opponents},hero_sha256=hero_sha,rank=me['rank'],points=pts[seat],win=pts[seat]==100,timeout=bool(match.timeout_elims[seat]),any_timeout=any(match.timeout_elims),peak_ms=match.max_call_ms[seat],end_tick=match.S.tick)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',required=True);p.add_argument('--hero',required=True);p.add_argument('--mode',type=int,choices=(2,4,6),required=True);p.add_argument('--maps',type=int,default=1);p.add_argument('--split',choices=('train','holdout'),default='holdout');p.add_argument('--seed',type=int,default=123);p.add_argument('--only',nargs='+');p.add_argument('--out',required=True);a=p.parse_args()
    if file_sha(a.archive)!=ARCHIVE_SHA:raise ValueError('archive hash mismatch')
    if a.maps<1:raise ValueError('maps must be positive')
    from katatank.referee_build import load
    R=load()
    with open(a.out,'x',encoding='utf8') as f:
        for row in evaluate(R,a.archive,a.hero,a.mode,a.maps,a.split,a.seed,a.only):
            f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();print(json.dumps(row,ensure_ascii=False),flush=True)
# Only the unmodified, pinned Linux strategy is accepted as the opponent.
# There is no entry point that loads its native code inside the referee.
BABY_SHA = "99c2c81687f6c31e9419e709ab819dd714e1286a7394c6cd29970ea05cdb2887"
DUEL_VERSION = "duel-2p-v1"

_GUEST = r"""
import base64, hashlib, json, sys
from time import perf_counter_ns
def emit(obj):
    print(json.dumps(obj, separators=(',', ':'), allow_nan=False), flush=True)
init = json.loads(sys.stdin.buffer.readline())
raw = base64.b64decode(init["code"], validate=True)
if hashlib.sha256(raw).hexdigest() != init["sha"]:
    raise ValueError("opponent bytes changed")
ns = {"__name__": "opponent"}
exec(compile(raw, "opponent.py", "exec"), ns)
core = ns["_CORE"]
if core is None or not core.clock or ns["_SAID"]:
    raise RuntimeError("native opponent unavailable")
emit({"native": True})
for line in sys.stdin.buffer:
    obs, conf = json.loads(line)
    obs["map"] = init["board"]
    start = perf_counter_ns()
    answer = ns["agent"](obs, conf)
    cost = perf_counter_ns() - start
    if ns["_SAID"] or ns["_CORE"] is not core or not core.ready or not core.clock:
        raise RuntimeError("native opponent degraded")
    emit([answer, cost])
"""


def _exchange(process, request, timeout):
    import os
    import selectors
    import time
    data = memoryview(json.dumps(request, allow_nan=False, separators=(",", ":")).encode() + b"\n")
    end = time.monotonic() + timeout
    answer = bytearray()
    with selectors.DefaultSelector() as sel:
        sel.register(process.stdin, selectors.EVENT_WRITE)
        sel.register(process.stdout, selectors.EVENT_READ)
        while time.monotonic() < end:
            for key, event in sel.select(max(0, end - time.monotonic())):
                if event == selectors.EVENT_WRITE:
                    data = data[os.write(key.fd, data[:4096]):]
                    if not data:
                        sel.unregister(process.stdin)
                else:
                    chunk = os.read(key.fd, 4096)
                    if not chunk or len(answer) + len(chunk) > 4096:
                        raise RuntimeError("native guest stopped or malformed reply")
                    answer.extend(chunk)
                    if b"\n" in answer:
                        if data or time.monotonic() > end:
                            raise RuntimeError("invalid guest timing")
                        return json.loads(answer)
    raise TimeoutError("opponent timed out, no result can be claimed")


def _guest():
    import subprocess
    # No network, project mount, home, inherited environment or writable host path.
    return subprocess.Popen([
        "prlimit", "--as=536870912", "--nofile=64", "--cpu=180", "--",
        "bwrap", "--unshare-all", "--die-with-parent", "--new-session",
        "--ro-bind", "/usr/bin/python3", "/usr/bin/python3",
        "--ro-bind", "/usr/lib", "/usr/lib", "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64", "--ro-bind", "/usr/lib64", "/usr/lib64",
        "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
        "--uid", "65534", "--gid", "65534", "--clearenv", "--chdir", "/tmp",
        "/usr/bin/python3", "-I", "-S", "-B", "-u", "-c", _GUEST,
    ], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)


def _arena(item):
    from katatank.native_arena import NativeArena
    _, board, spawns, seed = item
    return NativeArena(board, spawns, ["scout", "scout"], seed=seed)


def _play(item, seat, code, opponent):
    """Candidate is a TRUSTED local export. Opponent only sees its public seat."""
    import base64
    import time
    from katatank.native_arena import action
    from katatank.contract import DECISION_TIMEOUT_MS
    arena = _arena(item)
    random.seed(item[3] + seat)
    ns = {"__name__": "candidate"}
    start = time.perf_counter()
    exec(code, ns)
    if time.perf_counter() - start > 20:
        raise TimeoutError("candidate load")
    trace = []
    with _guest() as guest:
        try:
            init = dict(code=base64.b64encode(opponent).decode(), board=item[1], sha=BABY_SHA)
            if _exchange(guest, init, 20) != {"native": True}:
                raise RuntimeError("no native guest receipt")
            while not arena.terminal:
                # The referee advances only after receiving both actions.
                obs, conf = arena.match._build_obs_conf(1-seat)
                obs.pop("map")
                hero, config = arena.observation(seat)
                start = time.perf_counter_ns()
                mine = action(ns["agent"](hero, config))
                elapsed = time.perf_counter_ns() - start
                other, cost = _exchange(guest, [obs, conf], DECISION_TIMEOUT_MS / 1000)
                other = action(other)
                trace.append([arena.tick, mine, other, elapsed, cost])
                if elapsed > DECISION_TIMEOUT_MS * 1_000_000:
                    mine = None
                arena.advance([mine, other] if seat == 0 else [other, mine])
        finally:
            if guest.poll() is None:
                guest.kill()
    return trace


def _score(item, seat, trace):
    """Recompute each outcome from the two actions, never a declared winner."""
    from katatank.native_arena import action
    from katatank.contract import DECISION_TIMEOUT_MS
    arena = _arena(item)
    limit = DECISION_TIMEOUT_MS * 1_000_000
    shots = [0, 0]
    timeout = False
    first_damage = None
    for tick, mine, other, elapsed, cost in trace:
        if arena.terminal or type(tick) is not int or arena.tick != tick:
            raise ValueError("replay alignment")
        if any(type(x) is not int or x <= 0 for x in (elapsed, cost)) or cost > limit:
            raise ValueError("invalid timing or degraded opponent")
        mine, other = action(mine), action(other)
        if elapsed > limit:
            timeout, mine = True, None
        s = arena.match.S
        before = [t.hp for t in s.tanks[:2]]
        for i, move in enumerate((mine, other)):
            shots[i] += int(tick >= 60 and move is not None and move["fire"])
        arena.advance([mine, other] if seat == 0 else [other, mine])
        if first_damage is None and not timeout and s.tanks[seat].hp < before[seat]:
            first_damage = s.tick
    if not arena.terminal:
        raise ValueError("truncated duel")
    points = arena.scores()[0][seat]
    if timeout and points != 0:
        raise ValueError("timeout must be a loss")
    hero = s.tanks[seat]
    enemy = s.tanks[1-seat]
    cause = ("timeout" if timeout else "alive" if hero.alive else
             "storm" if s.shooter[seat] == 0 else "self" if s.shooter[seat] == seat+1 else "opponent")
    return dict(map_id=item[0], seed=item[3], seat=seat, points=points, timeout=timeout,
                end_tick=arena.tick, native_calls=len(trace), hero_hp=hero.hp, enemy_hp=enemy.hp,
                peak_ms=max(row[3] for row in trace)/1e6, enemy_peak_ms=max(row[4] for row in trace)/1e6,
                cause=cause, first_damage=first_damage, fire_requests=shots, pickup=s.pickupClaimedBy)


def duel(args):
    from katatank.referee_build import ARCHIVE_SHA as referee_sha
    from katatank.rsi import summarize_duel
    candidate = Path(args.hero).read_bytes()
    opponent = Path(args.baby).read_bytes()
    if sha(opponent) != BABY_SHA:
        raise ValueError("BabyModel-7 fingerprint mismatch")
    if len(candidate) > 10_000_000 or sha(candidate) == BABY_SHA:
        raise ValueError("invalid candidate")
    root = Path(args.out)
    plan = list(duel_maps(args.archive, args.split, args.start, args.maps))
    schedule = [(key, seed, seat) for key, _, _, seed in plan for seat in range(2)]
    header = dict(version=DUEL_VERSION, mode=2, split=args.split, start=args.start, maps=args.maps,
                  hero=sha(candidate), opponent=BABY_SHA, referee=referee_sha, archive=DUEL_SHA,
                  lineup=["scout","scout"], schedule=schedule)
    manifest = root/"plan.json"
    canonical = json.dumps(header, indent=2, sort_keys=True).encode()
    if args.verify:
        if manifest.read_bytes() != canonical:
            raise ValueError("trial inputs changed")
    else:
        root.mkdir(parents=True, exist_ok=False)
        manifest.write_bytes(canonical)
        code = compile(candidate, "candidate.py", "exec")
    games, traces = [], []
    for item in plan:
        for seat in range(2):
            path = root/f"{len(games):05}.json.gz"
            if not args.verify:
                trace = _play(item, seat, code, opponent)
                record = dict(plan=sha(canonical), index=len(games), trace=trace)
                path.write_bytes(gzip.compress(json.dumps(record, separators=(",",":")).encode(), mtime=0))
            record = json.loads(gzip.decompress(path.read_bytes()))
            if record["plan"] != sha(canonical) or record["index"] != len(games):
                raise ValueError("replay belongs to another trial")
            row = _score(item, seat, record["trace"])
            games.append(dict(row, replay=file_sha(path)))
            traces.append(record["trace"])
            print(json.dumps(row), flush=True)
    if len(list(root.glob("*.json.gz"))) != len(games):
        raise ValueError("unexpected replay")
    report = summarize_duel(header, games)
    output = json.dumps(dict(plan=sha(canonical), games=games, report=report),
                        sort_keys=True, indent=2, allow_nan=False).encode()
    if args.verify:
        if (root/"receipt.json").read_bytes() != output:
            raise ValueError("altered trial receipt")
    else:
        with (root/"receipt.json").open("xb") as f:
            f.write(output)
    print(json.dumps(report), flush=True)
    from katatank.rsi import duel_feedback
    return duel_feedback(root, traces, header, report)


def duel_cli():
    p = argparse.ArgumentParser(description="2P, Linux bubblewrap, trusted local candidate only")
    for flag in ("archive", "hero", "baby", "out"):
        p.add_argument("--"+flag, required=True)
    p.add_argument("--maps", type=int, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--split", choices=("dev","holdout"), default="dev")
    p.add_argument("--verify", action="store_true")
    duel(p.parse_args())


if __name__ == "__main__":
    if sys.argv[1:2] == ["duel"]:
        del sys.argv[1]
        duel_cli()
    else:
        main()
