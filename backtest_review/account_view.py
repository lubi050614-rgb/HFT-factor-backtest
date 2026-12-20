"""Standalone account comparison, built from the verified tables."""
import json
from backtest_review import account_report as report


def render(root=report.OUT):
    data = report.process(root)
    payload = {k:data[k] for k in ("comparisons","totals","paired_days","paired_blocks")}
    return PAGE.replace("/*DATA*/",json.dumps(payload,default=str,ensure_ascii=False,
                        separators=(",",":")).replace("<","\\u003c"))


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>159915 · 账户对照实验</title>
<style>
*{box-sizing:border-box}body{background:#f1f4f4;color:#172f41;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;margin:0}
main{max-width:1080px;margin:auto;padding:36px 28px 72px}h1{font-size:clamp(24px,4vw,36px);line-height:1.3;margin:8px 0}
header,a{color:#02655d}header{font-weight:bold;letter-spacing:.09em}p{margin:.6em 0}
nav{display:flex;flex-wrap:wrap;align-items:center;gap:12px;padding:20px 0 14px}
select{font:inherit;max-width:100%;padding:8px 12px;background:white;border:1px solid #63858b;border-radius:5px;color:inherit}
#tiles{background:#123c49;color:white;padding:20px;display:grid;grid-template-columns:repeat(4,1fr);gap:16px}
#tiles span{color:#badfda;font-size:14px}b{font-size:24px;display:block;font-variant-numeric:tabular-nums}
section{background:white;padding:20px;margin:16px 0}h2{font-size:20px;margin:0 0 8px}.note{color:#4b6471;font-size:14px}
.bar{display:grid;grid-template-columns:76px auto 106px;align-items:center;gap:10px;margin:8px 0;font-variant-numeric:tabular-nums}
.track{height:18px;background:linear-gradient(90deg,#f1f4f4 49.8%,#738995 49.8% 50.2%,#f1f4f4 50.2%);position:relative}
.track i{height:100%;position:absolute}.bar span:last-child{text-align:right}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:8px 12px;white-space:nowrap;text-align:right;border-bottom:1px solid #e0ebed}
td:first-child,th:first-child{text-align:left}th{background:#e1edee}tr:hover{background:#f1f8f8}
details{margin:16px 0}summary{cursor:pointer;color:#02655d}
@media(max-width:720px){main{padding:20px 12px}#tiles{grid-template-columns:repeat(2,1fr)}section{padding:12px}.bar{font-size:13px;grid-template-columns:60px auto 80px;gap:6px}b{font-size:20px}}
</style>
<main><header>159915.SZ　/　开仓研究　03</header>
<h1>改变开仓决策，账户能多赚多少？</h1>
<p>2026 年 7–8 月 · 32 个训练日 · 8 段独立账户 · 每段初始 1000 万元</p>
<p class="note">金额均为元。模拟权益含未确认代买和库存估值。各段结果分别计算后相加，不能作为连续收益率。</p>
<nav><label for="pair">实验组与对照组</label><select id="pair"></select></nav>
<div id="tiles"></div>
<section><h2>每段扣费后权益变化之差</h2>
<p class="note">按段首日期排列。左侧表示实验组少赚或多亏，右侧表示多赚或少亏。</p>
<div id="bars"></div><p id="test"></p>
<details><summary>逐日查看差额与开仓变化</summary>
<p class="note">同日同方向先按触发事件匹配，再按一秒内最近时间匹配，每轮只用一次。剩余开仓记为新增或错过。交易路径改变后，两组资金状况也会改变。</p><div id="days" class="scroll"></div></details>
</section>
<section><h2>风险和执行</h2><div id="risk" class="scroll"></div>
<p class="note">最大回撤取各段秒级与收盘样本中最深的一次。折价按已受理且观察期完整的轮次统计。额外冻结是逐轮差额之和，不能当作亏损。</p></section>
<section><h2>差额来自哪里</h2><div id="attr" class="scroll"></div>
<p class="note">新增回合已计费用，另三项来自此前持仓与待结款。费用压力将手续费及税费提高 10%。参考价压力将各段末未确认代买卖按原参考金额估值。两项都固定成交路径，单独计算。</p></section>
<p class="note">原规则逐条决策。保留原单与重算报价都等 1 毫秒，后者按当时可见报价重算。缺量组只过滤比例达到约 6.12% 的折价开仓。留资组对折价开仓额外预留 100 万元。</p>
<a href="../ACCOUNT.md">研究结论</a>　<a href="comparisons.csv">对照结果</a>　<a href="daily.csv">逐日账务</a>　<a href="opens.csv">开仓明细</a>
</main><script>
const data=/*DATA*/;
const el=id=>document.getElementById(id),names={base:"原规则",delay:"保留原单",fresh:"重算报价",gap:"原时序加缺量过滤",fresh_gap:"重算加缺量过滤",fresh_cash:"重算加留资"};
const n=(x,sign=false)=>Number(x).toLocaleString("zh-CN",{maximumFractionDigits:0,signDisplay:sign?"exceptZero":"auto"});
const pair=el("pair");
pair.innerHTML=data.comparisons.map((x,i)=>'<option value="'+i+'">'+names[x.arm]+"　对比　"+names[x.ref]+"</option>").join("");
function table(id,head,rows){
 const row=(r,tag)=>"<tr>"+r.map(v=>"<"+tag+">"+v+"</"+tag+">").join("")+"</tr>";
 el(id).innerHTML="<table><thead>"+row(head,"th")+"</thead><tbody>"+rows.map(r=>row(r,"td")).join("")+"</tbody></table>";
}
function show(){
 const c=data.comparisons[+pair.value],match=r=>r.arm===c.arm&&r.ref===c.ref;
 const rows=data.paired_blocks.filter(match),max=Math.max(1,...rows.map(x=>Math.abs(+x.pnl)));
 el("tiles").innerHTML=[["扣费权益差",c.pnl],["去最佳段后",c.ex_best],["最差日盈亏差",c.worst_day],["回撤增加额",c.drawdown]].map(([k,v])=>"<div><span>"+k+"</span><b>"+n(v,true)+"</b></div>").join("");
 el("bars").innerHTML=rows.map(x=>{
 const v=+x.pnl,w=50*Math.abs(v)/max;
 return '<div class="bar"><span>'+x.start.slice(4,6)+' 月 '+x.start.slice(6)+'</span><div class="track"><i style="background:'+(v<0?'#bb502c':'#007c71')+';left:'+(v<0?50-w:50)+'%;width:'+w+'%"></i></div><span>'+n(v,true)+'</span></div>';
 }).join("");
 el("test").textContent=c.wins+" 段改善，"+c.losses+" 段恶化，"+(8-c.wins-c.losses)+" 段持平。去掉差额最大的一天后合计 "+n(c.ex_day,true)+" 元。"+(c.screen?"通过该组数值筛选，仍需跨时序复核。":"未通过该组数值筛选。");
 table("days",["日期","扣费权益差","同一触发","时间错开","新增","错过","额外冻结差"],data.paired_days.filter(match).map(x=>[x.day,n(x.pnl,true),x.exact,x.shifted,x.added,x.missed,n(x.frozen_diff,true)]));
 const totals=[c.arm,c.ref].map(a=>data.totals.find(x=>x.arm===a));
 const metrics=[["扣费权益变化","pnl"],["费用与税费","fees"],["最差单日","worst_day"],["最大回撤","drawdown"],["资金使用峰值","cash_peak"],["段末库存市值之和","inventory_value"],["段末待结净额之和","pending_value"],["开仓轮数","rounds"],["未受理","not_accepted"],["申购后 ETF 未卖完轮数","sell_incomplete"],["敞口上限拒绝批次","risk_batches"],["溢价代买超预计 / 受理",x=>x.extras+" / "+x.premiums],["额外冻结合计","frozen_diff"],...["5","30","60","300","end"].map(h=>[(h==="end"?"日终":h+" 秒")+"未卖完 / 可观察",x=>x["slow_"+h]+" / "+x["seen_"+h]])];
 table("risk",["指标",names[c.arm],names[c.ref]],metrics.map(([k,f])=>[k,...totals.map(x=>typeof f==="string"?n(x[f]):f(x))]));
 table("attr",["当日新回合","旧库存","现金差额公告","旧代买卖重估","费用压力后差额","参考价压力后差额"],[["new_rounds","inventory","announced","substitutions","fee_stress","reference"].map(k=>n(c[k],true))]);
}
pair.onchange=show;pair.value="3";show();
</script></html>"""


if __name__=="__main__":
    (report.OUT/"index.html").write_text(render(),encoding="utf8",newline="\n")
