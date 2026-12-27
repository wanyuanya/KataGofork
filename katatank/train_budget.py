"""Use the pinned upstream train bucket on verified cumulative self-play rows."""
import ast,hashlib,logging,math
from functools import lru_cache
from katatank.trainer_step import ROOT,SOURCE,OID

@lru_cache(maxsize=1)
def _original():
    buf=(ROOT/SOURCE).read_bytes()
    if hashlib.sha1(b"blob "+str(len(buf)).encode()+b"\0"+buf).hexdigest()!=OID:
        raise RuntimeError("train bucket source changed")
    tree=ast.parse(buf)
    nodes={n.lineno:n for n in ast.walk(tree) if isinstance(n,ast.If)}
    init,refill,take=[nodes[i] for i in (1116,1413,1622)]
    def block(stmts):
        return compile(ast.Module(body=stmts,type_ignores=[]),SOURCE,"exec")
    # Leave the upstream wait/exit policy to our bounded local cycle driver.
    return block([init,refill]),compile(ast.Expression(take.test),SOURCE,"eval"),block(take.body)

def validate_budget(b):
    if (not isinstance(b,dict) or set(b)!={"total_num_data_rows","train_bucket_level_at_row","train_bucket_level"}
            or type(b["total_num_data_rows"])!=int or type(b["train_bucket_level_at_row"])!=int
            or b["total_num_data_rows"]<0 or b["total_num_data_rows"]!=b["train_bucket_level_at_row"]
            or type(b["train_bucket_level"]) not in (float,int) or not math.isfinite(b["train_bucket_level"])):
        raise ValueError("invalid training bucket")

def allocate(previous,total,epoch,ratio,cap,available):
    if (any(type(x)!=int or x<0 for x in (total,epoch,cap,available)) or epoch<1 or cap<epoch or
            type(ratio) not in (int,float) or not math.isfinite(ratio) or ratio<=0):
        raise ValueError("invalid train budget")
    if previous is not None:validate_budget(previous)
    state=dict(previous or {},total_num_data_rows=total)
    scope=dict(train_state=state,samples_per_epoch=epoch,initial_train_bucket_level=None,
               max_train_bucket_per_new_data=ratio,max_train_bucket_size=cap,logging=logging)
    fill,can_take,take=_original()
    exec(fill,scope)
    samples=0
    while samples+epoch<=min(cap,available) and eval(can_take,scope):
        exec(take,scope)
        samples+=epoch
    validate_budget(state)
    return samples,state
