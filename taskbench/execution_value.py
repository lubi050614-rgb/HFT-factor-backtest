"""Frozen sell-task models. Training, label-free decisions and paired audit are separate."""
from hashlib import sha256
import numpy as np
import polars as pl
from .frozen import auc

NS = 10**9
ACTIVITY = "book_event_intensity_60s"
PENALTY = 10.0   # bp per unit of unliquidated target, incremental to 6-second marks
RIDGE = 0.01
BASE = ("l3_spread_ticks", "log_ask", "log_bid", "l3_imb", "l3_wdi", "ask_cancel",
        "bid_cancel", "rv_60s", "ask_change", "bid_change", "mid_move")
KEY = ["date", "task_id", "ts_ms"]
FEATURES = [*KEY, *BASE, ACTIVITY]
LABELS = [*KEY, "maker_qty", "policy_left", "base_left", "target_qty", "move5",
          "delta_bp", "wait_delta_bp", "passive_vs_wait_bp"]
VARIANTS = {"control": BASE, "activity": (*BASE, ACTIVITY)}


def recent(tape, visible, book):
    """Same-price net depth change over one second and cancellations over 60s.
    The reference feed and cancellation counts are right-inclusive at the information cutoff.
    """
    rows = np.flatnonzero(tape.feed_flags)
    idx = np.searchsorted(tape.ts[rows], visible-NS, side="right")-1
    flags = tape.feed_flags[rows[idx.clip(min=0)]]
    old = tape.feed_fields[np.maximum(flags-1,0)].astype(float)
    sec = (visible//NS+28800)%86400
    ok = (idx>=0) & (flags>0) & (((sec>34200)&(sec<41400))|((sec>46800)&(sec<53820)))
    def depth(side):
        same = ok & (old[:,side] == book[:,side])
        return np.where(same, np.log1p(book[:,2+side])-np.log1p(old[:,2+side]), 0.)
    def cancel(slot):
        ts = tape.ts[(tape.kind==1) & (tape.trade_code==1) & (slot>=0)]
        n = np.searchsorted(ts,visible,side="right") - np.searchsorted(ts,visible-60*NS,side="right")
        return np.log1p(n)
    return dict(ask_change=depth(1),bid_change=depth(0),ask_cancel=cancel(tape.ask_slot),
                bid_cancel=cancel(tape.bid_slot),
                mid_move=np.where(ok, (book[:,:2]-old[:,:2]).sum(axis=1)/20, 0.))


def design(frame, columns, state=None):
    if frame.columns != FEATURES:
        raise ValueError("only decision features allowed")
    raw = frame.select(columns).to_numpy().astype(float)
    if state is None:
        center = np.nanmedian(raw, axis=0)
        scale = np.nanstd(raw, axis=0)
        if not np.isfinite(center).all() or not np.isfinite(scale).all():
            raise ValueError("unavailable training feature")
        state = dict(center=center.tolist(), scale=np.where(scale>1e-10,scale,1.).tolist())
    z = (raw-state["center"])/state["scale"]
    if not np.isfinite(z).all():
        raise ValueError("unavailable decision feature")
    # Half-hour effects are fixed dummies, not estimated on each test batch.
    bucket = frame["ts_ms"].to_numpy()//1800000
    times = (bucket[:,None]==np.array([19,20,21,22,26,27,28,29])).astype(float)
    return np.column_stack((np.ones(len(z)),times,np.clip(z,-5,5))),state


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-32,32)))


def regress(a,y,logit=False):
    reg = np.eye(a.shape[1])*(RIDGE*len(y))
    reg[0,0] = 0
    if not logit:
        return np.linalg.solve(a.T@a+reg,a.T@y).tolist()
    beta = np.zeros(a.shape[1])
    for _ in range(60):
        p = sigmoid(a@beta)
        step = np.linalg.solve((a.T*(p*(1-p)))@a+reg, a.T@(p-y)+reg@beta)
        beta -= step
        if np.max(np.abs(step)) < 1e-9:
            return beta.tolist()
    raise ValueError("logit did not converge")


def validate(x,y):
    if (x.columns != FEATURES or y.columns != LABELS or not x.select(KEY).equals(y.select(KEY))
            or x.select(KEY).is_duplicated().any() or y["target_qty"].n_unique()!=1):
        raise ValueError("misaligned task grid")
    for name in LABELS[len(KEY):]:
        if name!="move5" and not np.isfinite(y[name].to_numpy()).all():
            raise ValueError("unpriced outcome "+name)
    for name in ("policy_left","base_left","maker_qty"):
        if ((y[name]<0)|(y[name]>y["target_qty"])).any():
            raise ValueError("invalid quantity")
    if not np.allclose(y["delta_bp"],y["wait_delta_bp"]+y["passive_vs_wait_bp"],atol=1e-7):
        raise ValueError("broken execution attribution")


def fit(x,y):
    validate(x,y)
    fill = y["maker_qty"].to_numpy()>0
    if min(fill.sum(), (~fill).sum())<20:
        raise ValueError("insufficient fills or misses")
    size = int(y["target_qty"][0])
    leftover = (y["policy_left"]-y["base_left"]).to_numpy()/size
    delta = y["delta_bp"].to_numpy()
    models = {}
    for name,columns in VARIANTS.items():
        a,state = design(x,columns)
        models[name] = dict(columns=list(columns),scale=state,p=regress(a,fill.astype(float),True),
                     yes=regress(a[fill],delta[fill]),no=regress(a[~fill],delta[~fill]),
                     remaining=regress(a,leftover))
    return dict(models=models,penalty=PENALTY,ridge=RIDGE,size=size,
                medians={k:float(x[k].median()) for k in ("log_ask","rv_60s","ask_cancel")})


def decide(model,x):
    decisions = x.select(KEY)
    columns = {}
    for name,m in model["models"].items():
        a,_ = design(x,m["columns"],m["scale"])
        p = sigmoid(a@m["p"])
        delta = p*(a@m["yes"])+(1-p)*(a@m["no"])
        impact = np.clip(a@m["remaining"],-1,1)
        columns[name+"_p"] = p
        columns[name+"_post"] = delta-model["penalty"]*impact>0
    return decisions.with_columns(**columns)


def stratified(x,fill,model):
    # Pair only within a trading date, a time bucket and identical spread.
    # The finer comparison splits further at training medians.
    bins = x.with_row_index("_i").with_columns(period=pl.col("ts_ms")//1800000,
        **{k+"_bin":pl.col(k)>v for k,v in model["medians"].items()})
    keys=["date","period","l3_spread_ticks"]
    output={}
    for scenario in ("clock_spread","queue_cancel_vol"):
        if scenario=="queue_cancel_vol":
            keys += [k+"_bin" for k in model["medians"]]
        pairs,correct,covered = 0,0.,0
        values=x[ACTIVITY].to_numpy()
        for group in bins.group_by(keys).agg("_i")["_i"]:
            ids=group.to_numpy()
            y=fill[ids]
            n=int(y.sum())*int((~y).sum())
            if n:
                correct += n*auc(values[ids],y)
                pairs += n
                covered += len(ids)
        output[scenario]=dict(pairs=pairs, covered=covered,auc=correct/pairs if pairs else None)
    return output


def metrics(model,x,y):
    validate(x,y)
    if int(y["target_qty"][0])!=model["size"]:
        raise ValueError("size changed")
    decision=decide(model,x)
    fill=y["maker_qty"].to_numpy()>0
    delta=y["delta_bp"].to_numpy()
    post_left=y["policy_left"].to_numpy()
    base_left=y["base_left"].to_numpy()
    wait=y["wait_delta_bp"].to_numpy()
    move=y["move5"].to_numpy()
    size=model["size"]
    def action(use):
        left=np.where(use,post_left,base_left)
        gain=np.where(use,delta,0.)
        adjusted=gain-model["penalty"]*(left-base_left)/size
        mark=use & fill & np.isfinite(move)
        return dict(posted=int(use.sum()),filled=int((use&fill).sum()),
             full_maker=int((use&(y["maker_qty"].to_numpy()==size)).sum()),
             maker_qty=int(y["maker_qty"].to_numpy()[use].sum()), unfinished=int((left>0).sum()),
             remaining=int(left.sum()), delta_bp=float(gain.mean()),adjusted_bp=float(adjusted.mean()),
             wait_bp=float(np.where(use,wait,0.).mean()),passive_bp=float(np.where(use,delta-wait,0.).mean()),
             move5_n=int(mark.sum()), move5_bp=float(move[mark].mean()) if mark.any() else None)
    policy=dict(ioc=action(np.zeros(len(x),bool)),always=action(np.ones(len(x),bool)))
    prediction={}
    for key in VARIANTS:
        p=decision[key+"_p"].to_numpy()
        policy[key]=action(decision[key+"_post"].to_numpy())
        prediction[key]=dict(auc=auc(p,fill),brier=float(np.mean((p-fill)**2)),mean_p=float(p.mean()))
    return dict(tasks=len(x),prediction=prediction,policy=policy,matched=stratified(x,fill,model),
                decision_hash=sha256(decision.write_csv().encode()).hexdigest())
