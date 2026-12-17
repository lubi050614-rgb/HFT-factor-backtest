"""Offline per-window comparison. Builds a standalone HTML report from verified tables."""
import csv
import json
from collections import Counter
from decimal import Decimal as D

PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>159915 · 执行对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f6f3;color:#152f38;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(950px,94%);margin:32px auto}h1,h2,p{margin:0 0 10px}h1{font-size:clamp(24px,4vw,34px);line-height:1.3}
h2{font-size:18px}.muted,small{color:#536972;font-size:14px}section{background:white;border:1px solid #d8e1dd;padding:22px;margin:18px 0;border-radius:12px}
.controls,.stats{display:flex;gap:16px;flex-wrap:wrap;align-items:center}.controls label,.stats div{flex:1;min-width:180px}
select{display:block;padding:8px;font:inherit;color:inherit;max-width:100%;border:1px solid #93afa9;border-radius:6px;background:white}
input{width:100%;accent-color:#007866}.stats{margin-top:20px;border-top:1px solid #dde6e0;padding-top:20px}
strong{display:block;font-size:24px}.up{color:#007864}.down{color:#b44126}.row{display:grid;grid-template-columns:135px 1fr 115px;gap:10px;align-items:center;margin-top:14px}
.track{height:24px;background:linear-gradient(to right,#eff3f2 49.8%,#8ba09c 49.8%,#8ba09c 50.2%,#eff3f2 50.2%);position:relative}
.bar{position:absolute;top:3px;height:18px;border-radius:2px}.amt{text-align:right;font-weight:600}
table{border-collapse:collapse;width:100%;text-align:right}th,td{border-bottom:1px solid #e2ebe8;padding:9px 0}td:first-child,th:first-child{text-align:left}
@media(max-width:530px){section{padding:12px}.row{grid-template-columns:98px 1fr 86px;font-size:13px;gap:6px}.stats div{min-width:125px}strong{font-size:19px}table{font-size:13px}}
</style></head><body><main>
<p class="muted">159915　/　2026 年 7–8 月　/　训练期回放</p>
<h1>执行规则怎样影响套利结果？</h1>
<p>每个区间都从 1,000 万元空仓开始。只比较同一批 22 个交易日，金额含费用和期末估值。</p>
<section><div class="controls">
<label>选择对照组<select id="pair">
<option value="dynamic,base">动态组合 对 原规则</option>
<option value="dynamic,reserve">动态门槛 对 固定门槛</option>
<option value="reserve,depth">资金预留 对 盘口余量</option>
<option value="depth,debit">盘口余量 对 已成交量扣减</option>
<option value="debit,base">已成交量扣减 对 原规则</option>
</select></label>
<label>额外交易成本　<b id="rate"></b><input id="cost" type="range" min="0" max="1.5" value="0" step="0.01"></label></div>
<div class="stats" aria-live="polite"><div>六段合计差额<strong id="diff"></strong></div>
<div>去掉最好一段<strong id="drop"></strong></div><div>改善 / 持平 / 变差<strong id="wins"></strong></div></div>
<p class="muted" id="detail"></p></section>
<section><h2>各区间损益差额（元）</h2><p class="muted">左边表示少赚或多亏，右边表示多赚或少亏。差额均为前一组减后一组。</p>
<div id="chart"></div></section>
<section><h2>原始回放指标</h2><p class="muted">下表保留实际回放值，不随上方成本假设变化。</p><table id="risk"></table></section>
<p class="muted">额外成本按每轮 ETF 和股票净现金流的绝对值之和估算，1 bp 为万分之一。只改变费用，保持原交易路径。各区间独立，未结款保留估值。此页未计入后续股票拆单实验。</p>
</main><script>
const input=DATA_HERE;
const el=id=>document.getElementById(id),fmt=x=>Math.round(x).toLocaleString("zh-CN"),sign=x=>x>0?"+"+fmt(x):fmt(x);
const label={dynamic:"动态组合",reserve:"资金预留",depth:"盘口余量",debit:"已成交量扣减",base:"原规则"};
function update(){
 const [a,b]=el("pair").value.split(","),rate=Number(el("cost").value);
 el("rate").textContent=rate.toFixed(2)+" bp";
 const rows=input.blocks.map(r=>({date:r.date,v:r[a][0]-r[b][0]-(r[a][1]-r[b][1])*rate/10000}));
 const xs=rows.map(r=>r.v),tot=xs.reduce((p,v)=>p+v,0),max=Math.max(1,...xs.map(Math.abs));
 function amount(id,v){el(id).textContent=sign(v)+" 元";el(id).className=v<0?"down":v>0?"up":""}
 amount("diff",tot);amount("drop",tot-Math.max(...xs));
 el("wins").textContent=[xs.filter(v=>v>0).length,xs.filter(v=>v===0).length,xs.filter(v=>v<0).length].join(" / ");
 el("detail").textContent=label[a]+" 与 "+label[b]+" 相比，额外成本按滑块数值对两组同时收取。";
 el("chart").innerHTML=rows.map(({date,v})=>{
  const w=Math.abs(v)/max*49.9;
  return '<div class="row"><span>'+date+'</span><div class="track"><div class="bar" style="width:'+w+'%;left:'+(v>=0?50:50-w)+'%;background:'+(v>=0?"#007864":"#b44126")+'"></div></div><span class="amt '+(v>0?"up":v<0?"down":"")+'">'+sign(v)+'</span></div>';
 }).join("");
 el("risk").innerHTML="<tr><th>指标</th><th>"+label[a]+"</th><th>"+label[b]+"</th></tr>"+
 [["净损益（元）","pnl"],["最差单日（元）","worst_day"],["累计费用（元）","fees"],["开仓回合","rounds"],["持仓收盘天数","inventory_days"],["平均收盘购买力（元）","mean_power"],["净敞口拒绝批次","risk_batches"]].map(([k,f])=>
 "<tr><td>"+k+"</td><td>"+fmt(input.totals[a][f])+"</td><td>"+fmt(input.totals[b][f])+"</td></tr>").join("");
}
el("pair").onchange=update;el("cost").oninput=update;update();
</script></body></html>"""


def build(folder):
    def read(name):
        with (folder/(name+".csv")).open(encoding="utf8") as stream:
            return list(csv.DictReader(stream))
    flow = Counter()
    for t in read("rounds"):
        flow[t["start"],t["arm"]] += abs(D(t["etf_cash_flow"]))+abs(D(t["stock_cash_flow"]))
    blocks = {}
    for r in read("windows"):
        start,end,arm = r["start"],r["end"],r["arm"]
        date = start[4:6]+"/"+start[6:]
        if start!=end:
            date += " – "+end[4:6]+"/"+end[6:]
        blocks.setdefault(start,dict(date=date))[arm] = [float(r["pnl"]),float(flow[start,arm])]
    fields = "pnl worst_day fees rounds inventory_days mean_power risk_batches".split()
    totals = {r["arm"]:{k:float(r[k]) for k in fields} for r in read("totals")}
    payload = dict(blocks=list(blocks.values()),totals=totals)
    path = folder/"compare.html"
    path.write_text(PAGE.replace("DATA_HERE",json.dumps(payload)),encoding="utf8",newline="\n")
    return path
