"""Clock-safe ETF vs PCF premium diagnostics. All timestamps are exchange nanoseconds."""
import numpy as np

MS = 10**6
SEC = 1000*MS
SESSIONS = ((34200,41400),(46800,53820))
HORIZONS = (30,60,120,180,300)
WINDOWS = (100,500,1000,5000,10000,30000,60000)
FLOWS = ("new","cancel","trade","activity")
RIDGE = .01
PRICE = ("premium","etf_spread","basket_spread","etf_ret30","basket_ret30")
BOOK = PRICE + ("imb","wdi","depth")
SLOW = BOOK + tuple(f"{k}_{ms}" for ms in WINDOWS if ms>=1000 for k in FLOWS)
ALL = SLOW + tuple(f"{k}_{ms}" for ms in WINDOWS if ms<1000 for k in FLOWS)
MODELS = dict(price=PRICE, book=BOOK, seconds=SLOW, fast=ALL)


def grid(start):
    # Same schedule for every horizon, warm-up after each session starts.
    return start + SEC*np.concatenate([np.arange(a+90,b-max(HORIZONS),30) for a,b in SESSIONS])


def before(times, at):
    if len(times)==0 or (np.diff(times)<0).any():
        raise ValueError("missing or unsorted timestamps")
    i=np.searchsorted(times,at,side="left")-1
    return i.clip(min=0),i>=0


def asof_stock(ts,bid,ask,at):
    """Use only quotes strictly before the boundary. One-sided limits are marks only."""
    i,present=before(ts,at)
    b,a=bid[i],ask[i]
    age=at-ts[i]
    valid=present & (age<=10*SEC) & ((b>0)|(a>0)) & ((a>b)|(b<=0)|(a<=0))
    one=(a<=0)|(b<=0)
    mid=np.where(one,np.maximum(a,b),(a+b)*.5)
    return np.where(valid,mid,np.nan),np.where(one,0.,a-b),one,age


def basket(quotes,pcf,at):
    if len(quotes)!=len(pcf.components) or len(quotes)!=100 or pcf.unit_shares!=1000000:
        raise ValueError("incomplete PCF")
    mid=np.full(len(at),float(pcf.est_cash_component))
    spread=np.zeros(len(at))
    single=np.zeros(len(at),dtype=int)
    worst=np.zeros(len(at))
    for c in pcf.components:
        if c.shares<0 or c.symbol not in quotes:
            raise ValueError("bad basket component "+c.symbol)
        if c.substitute_flag=="MUST":
            mid+=float(c.fixed_create_cash)
            continue
        if not c.shares:
            continue
        m,s,o,age=asof_stock(*quotes[c.symbol],at)
        mid+=m*(c.shares/10000.)
        spread+=s*(c.shares/10000.)
        single+=o
        worst=np.maximum(worst,age/MS)
    return mid/pcf.unit_shares,spread/pcf.unit_shares,single,worst


def book_at(tape,at):
    rows=np.flatnonzero(tape.feed_flags)
    i,present=before(tape.ts[rows],at)
    flags=tape.feed_flags[rows[i]]
    book=tape.feed_fields[np.maximum(0,flags-1),:6].astype(float)
    book[~present|(flags<=0)|(at-tape.ts[rows[i]]>10*SEC)]=np.nan
    return book


def flow(tape,at):
    """Half-open windows [t-w,t). Aggregate all rows in a timestamp, including cancels."""
    ts=tape.ts
    j=np.searchsorted(ts,at,side="left")
    starts={w:np.searchsorted(ts,at-w*MS,side="left") for w in WINDOWS}
    order=tape.kind==0
    cancel=~order & (tape.trade_code==1)
    trade=~order & ~cancel
    # Positive = buying pressure. Removing an ask has the same sign as adding a bid.
    out={f"activity_{w}":np.log1p(j-i) for w,i in starts.items()}
    for name,buy,sell in (("new",order&(tape.side==0),order&(tape.side==1)),
                          ("cancel",cancel&(tape.ask_slot>=0),cancel&(tape.bid_slot>=0)),
                          ("trade",trade&(tape.bs_flag==0),trade&(tape.bs_flag==1))):
        b=np.r_[0,np.cumsum(tape.volume*buy,dtype=np.int64)]
        s=np.r_[0,np.cumsum(tape.volume*sell,dtype=np.int64)]
        for w,i in starts.items():
            pos,neg=b[j]-b[i],s[j]-s[i]
            out[f"{name}_{w}"]=(pos-neg)/np.maximum(pos+neg,1)
    return out


def panel(tape,quotes,pcf,start):
    at=grid(start)
    lags=(-30,0,6,*HORIZONS)
    all_times=np.concatenate([at+h*SEC for h in lags])
    mid,width,one,worst=basket(quotes,pcf,all_times)
    book=book_at(tape,all_times)
    etf=(book[:,0]+book[:,1])/20000
    gap=(etf/mid-1)*10000
    def split(x):
        return dict(zip(lags,np.split(x,len(lags)),strict=True))
    g,e,b,o=map(split,(gap,etf,mid,one))
    cur=split(book)[0]
    def imb(x,y):
        return (x-y)/np.maximum(x+y,1)
    x=dict(premium=g[0],etf_spread=(cur[:,1]-cur[:,0])/e[0],
           basket_spread=1e4*split(width)[0]/b[0],etf_ret30=1e4*(e[0]/e[-30]-1),
           basket_ret30=1e4*(b[0]/b[-30]-1),imb=imb(cur[:,2],cur[:,3]),
           wdi=imb(cur[:,4],cur[:,5]),depth=np.log1p(cur[:,2]+cur[:,3]),**flow(tape,at))
    matrix=np.column_stack([x[k] for k in ALL])
    y=np.column_stack([g[h]-g[0] for h in HORIZONS])
    # The delayed comparison uses exactly the same predictions, measuring g(t+h)-g(t+6s).
    valid=np.isfinite(matrix).all(axis=1)
    diag=dict(grid=len(at),visible=int(valid.sum()),one_sided_now=int((o[0]>0).sum()),
              age_p95_ms=float(np.percentile(split(worst)[0],95)),events=len(tape.ts),
              off_10ms=int(np.count_nonzero(tape.ts%(10*MS))))
    return dict(clock=at[valid],x=matrix[valid],y=y[valid],first=(g[6]-g[0])[valid],
                one=(np.column_stack([o[h] for h in HORIZONS])|o[0][:,None]|o[6][:,None])[valid]>0),diag


def fit(rows):
    x=np.vstack([r["x"] for r in rows])
    y=np.vstack([r["y"] for r in rows])
    if not np.isfinite(x).all() or len(x)<100:
        raise ValueError("insufficient clean inputs")
    loc=x.mean(axis=0)
    scale=x.std(axis=0)
    scale[scale<1e-9]=1.
    z=np.clip((x-loc)/scale,-5.,5.)
    output={}
    for name,fields in MODELS.items():
        if fields!=ALL[:len(fields)]:
            raise ValueError("non-nested model")
        weights=[]
        for target in y.T:
            ok=np.isfinite(target)
            if ok.sum()<100:
                raise ValueError("insufficient labels")
            a=np.column_stack((np.ones(ok.sum()),z[ok,:len(fields)]))
            reg=np.eye(a.shape[1])*RIDGE*len(a)
            reg[0,0]=0
            weights.append(np.linalg.solve(a.T@a+reg,a.T@target[ok]))
        output[name]=np.asarray(weights).T.tolist()
    return dict(loc=loc.tolist(),scale=scale.tolist(),weights=output,fields=ALL)


def predict(model,x):
    if tuple(model["fields"])!=ALL or x.shape[1]!=len(ALL) or not np.isfinite(x).all():
        raise ValueError("invalid decision inputs")
    z=np.clip((x-model["loc"])/model["scale"],-5.,5.)
    return {name:np.column_stack((np.ones(len(x)),z[:,:len(fields)]))@model["weights"][name]
            for name,fields in MODELS.items()}


def corr(v,w):
    if len(v)<3 or min(v.std(),w.std())<1e-10:
        return None
    return float(np.corrcoef(v,w)[0,1])


def score(row,pred):
    from hft_autofactor.eval.ic import _rankdata
    result={}
    for j,h in enumerate(HORIZONS):
        ok=np.isfinite(row["y"][:,j])&np.isfinite(row["first"])
        y=row["y"][ok,j]
        late=y-row["first"][ok]
        if len(y)<50:
            raise ValueError("low paired label coverage")
        strict=~row["one"][ok,j]
        metrics={}
        for name,data in pred.items():
            p=data[ok,j]
            def ic(a,b):
                return corr(_rankdata(a),_rankdata(b)) if len(a)>2 else None
            metrics[name]=dict(mse=float(np.mean((p-y)**2)),ic=ic(p,y),late_ic=ic(p,late),
                              two_sided_ic=ic(p[strict],y[strict]))
        result[str(h)]=dict(n=len(y),two_sided=int(strict.sum()),zero_mse=float(np.mean(y*y)),models=metrics)
    return result
