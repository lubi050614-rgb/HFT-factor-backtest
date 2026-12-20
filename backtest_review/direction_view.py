"""Generate a single offline, read-only page from the verified summaries."""
import csv
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path

from backtest_review import direction_report as report, direction_timing as timing


def render(root):
    report.process(root)
    timing.process(root/"timing")
    def load(name):
        with (root/(name+".csv")).open(encoding="utf8",newline="") as f:
            return list(csv.DictReader(f))
    data = {name:load(name) for name in
            ("comparisons","discount_groups","premium_groups","leave_one_day","strata")}
    data["timing"] = [x for x in load("timing/entries") if int(x["extra_qty"])>0]
    for t in data["timing"]:
        t["time"] = datetime.fromtimestamp(int(t["ts"])//10**9,timezone(timedelta(hours=8))).strftime("%H:%M:%S")
    return PAGE.replace("/*ARCHIVE*/",json.dumps(data,separators=(",",":")).replace("<","\\u003c"))


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>159915 · 开仓风险复核</title>
<style>
body{font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;color:#17394a;background:#f5f6f4;margin:0}
main{max-width:1040px;padding:32px 24px 84px;margin:auto}h1{font-size:clamp(26px,4vw,40px);line-height:1.3;margin:12px 0}
h2{font-size:20px;margin:30px 0 10px}header{letter-spacing:1.5px;color:#116860;font-weight:650}
small,p.note{font-size:14px;color:#4a646c}section{background:white;border-top:3px solid #156b68;padding:20px;margin:20px 0}
nav{display:flex;gap:12px;flex-wrap:wrap}select{font:inherit;border:1px solid #87aaa6;background:white;padding:5px;color:inherit}
.panel{background:#153747;color:white;padding:22px;display:grid;gap:14px;grid-template-columns:repeat(3,1fr)}
.panel b{display:block;font-size:26px;font-variant-numeric:tabular-nums}.panel span{font-size:14px;color:#b5ddd6}
.chart{display:grid;grid-template-columns:4em auto 6em;align-items:center;gap:12px;margin-top:12px}.track{background:#edf0ef}
.bar{height:18px;background:#11867e}.high{background:#bc542d}
.scroll{overflow:auto}table{border-collapse:collapse;background:white;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:9px 12px;text-align:right;white-space:nowrap;border-bottom:1px solid #dce5e5}th{background:#dfebe8}
td:first-child,th:first-child{text-align:left}tr:hover{background:#eef6f3}strong,a{color:#116860}details{margin:14px 0}summary{cursor:pointer}
@media(max-width:620px){main{padding:18px 12px 60px}section{padding:12px}.panel{grid-template-columns:1fr 1fr;padding:12px}.panel b{font-size:21px}.chart{gap:6px}}
</style>
<main><header>159915.SZ　/　开仓研究　02</header><h1>开仓前的缺量，能预警后续风险吗？</h1>
<p>2026 年 7 月定分组，8 月内部复核。两组共享行情，原规则为主。每轮 100 万份 ETF。</p>
<nav><label>方向 <select id="side"><option value="DISCOUNT">折价赎回</option><option value="PREMIUM">溢价申购</option></select></label>
<label>账户 <select id="arm"><option value="original">原规则</option><option value="dynamic">动态组</option></select></label>
<label>月份 <select id="month"><option value="202608">8 月</option><option value="202607">7 月</option></select></label></nav>
<section aria-live="polite"><h2 id="title" style="margin-top:0"></h2><div id="bars"></div><p class="note" id="rule"></p>
<div id="summary" class="panel"></div><p id="hint"></p><div id="groups" class="scroll"></div></section>
<h2>逐日剔除后，配对差异还在吗？</h2>
<p class="note">只在同日、同一账户和同方向配对。价差相差最多 1 bp，购买力最多差 100 万元，旧敞口比例最多差 25 个百分点。正值表示高组风险更高。空白用“—”表示。</p>
<div class="scroll" id="drops"></div>
<details><summary>按资金和旧敞口查看高低组</summary><div class="scroll" id="strata"></div></details>
<section><header>事后排查　/　仅溢价</header><h2>同一时刻，股票报价还在更新</h2>
<p>下表跟随账户与月份，列出代买量超预期的申购。策略开仓后还有股票快照在同一时间戳内更新。用原委托限价在更新后盘口复算，可核对每轮代买量。后续更新数仅供归因。</p>
<div class="scroll" id="clock"></div><p class="note">时间按北京时间显示至秒，表内触发均在该秒后 1 毫秒。额外冻结是资金占用，不能当作损失。无真实退补确认。</p></section>
<p class="note">股票按快照模拟，ETF 按逐笔回放。折价排除 1 轮未受理。两月均为开发样本，未用验证与封存行情。<a href="../DIRECTION.md">阅读报告</a> · <a href="comparisons.csv">主结果</a> · <a href="timing/legs.csv">逐股对照</a></p>
</main><script>
const data=/*ARCHIVE*/;
const el=k=>document.getElementById(k), put=(k,s)=>el(k).innerHTML=s;
const fmt=(x,scale=1,d=1)=>x===""||x==null?"—":(Number(x)*scale).toLocaleString("zh-CN",{maximumFractionDigits:d,minimumFractionDigits:d});
const pct=x=>fmt(x,100)+"%",gap=x=>x===""?"—":fmt(x,100)+" 个百分点",cash=x=>fmt(x,1,0);
function table(k,head,rows){
const row=(arr,tag)=>"<tr>"+arr.map(x=>"<"+tag+">"+x+"</"+tag+">").join("")+"</tr>";
put(k,"<table><thead>"+row(head,"th")+"</thead><tbody>"+rows.map(r=>row(r,"td")).join("")+"</tbody></table>")}
function show(){
const side=el("side").value,disc=side==="DISCOUNT",month=el("month").value,arm=el("arm").value;
const sel=r=>r.month===month&&r.policy===arm, filter=r=>sel(r)&&r.direction===side;
const c=data.comparisons.find(filter), rows=data[disc?"discount_groups":"premium_groups"].filter(sel);
const name=x=>x==="high"?"高组":"低组";
put("title",disc?"赎回后 5 秒仍未全部卖出的比例":"实际代买股数超过预计的比例");
put("bars",rows.map(r=>'<div class="chart"><b>'+name(r.band)+'</b><div class="track"><div class="bar '+r.band+'" style="width:'+100*r.rate+'%"></div></div><b>'+pct(r.rate)+'</b></div>').join(""));
put("rule",(disc?"开仓时依赖缺量估值的金额占比 ≥ 6.12%":"预计新增代买金额占比 ≥ 9.18%")+" 为高组。图示阈值已四舍五入。");
put("summary",[["高组减低组",gap(c.raw_gap)],["可比样本",c.pairs+" 对 / "+c.days+" 天"],["配对后按日等权",gap(c.equal_day)]].map(r=>"<div><span>"+r[0]+"</span><b>"+r[1]+"</b></div>").join(""));
put("hint","配对内高组发生 "+c.high_events+" 次，低组发生 "+c.low_events+" 次。"+({development:"7 月用于制定规则。",sensitivity_only:"动态组只用于敏感性检查。",candidate:"通过内部筛选，仍需整账户验证。",not_validated:"未通过本次内部筛选。"}[c.result]));
if(disc) table("groups",["组别","5 秒未完 / 可观察","5 秒平均剩余（元）","30 秒未完 / 可观察","300 秒未完 / 可观察","日终未完"],rows.map(r=>[name(r.band),r.events+" / "+r.observed,cash(r.mean_left_5),r.unsold_30+" / "+r.observed_30,r.unsold_300+" / "+r.observed_300,r.unsold_end]));
else table("groups",["组别","超预计 / 受理","平均额外冻结（元）","最大额外冻结（元）","最大代买成本上调（元）"],rows.map(r=>[name(r.band),r.events+" / "+r.observed,cash(r.extra_deposit),cash(r.max_extra),cash(r.worst_cost_move)]));
table("drops",["剔除日期","未配对差","剩余对数","可比日数","按日等权差"],data.leave_one_day.filter(filter).map(r=>[r.excluded,gap(r.raw_gap),r.pairs,r.days,gap(r.equal_day)]));
table("strata",["分层","高组样本","低组样本","高组发生率","低组发生率","差值"],data.strata.filter(r=>filter(r)&&r.field!=="day").map(r=>[(r.field==="power_band"?"购买力":"旧敞口比例")+name(r.level),r.high,r.low,pct(r.high_rate),pct(r.low_rate),gap(r.gap)]));
table("clock",["日期与时间","回合","后续股票更新","预计股数","限价复算","实际股数","额外冻结（元）"],data.timing.filter(r=>r.day.startsWith(month)&&(r.arm==="dynamic")===(arm==="dynamic")).map(r=>[r.day+" "+r.time,r.arb_id,r.later_stock_updates,r.forecast,r.at_limit,r.actual,cash(r.extra_deposit)]));
}
for(const k of ["side","arm","month"])el(k).onchange=show;
show();
</script></html>"""


if __name__=="__main__":
    (report.OUT/"index.html").write_text(render(report.OUT),encoding="utf8",newline="\n")
