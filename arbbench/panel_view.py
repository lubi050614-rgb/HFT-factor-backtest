"""Standalone paired-account browser. No network or extra dependencies."""
import json
from .panel import OUT


def render(rows):
    fields = ('day','policy','pnl','at_est','aligned_pnl','rounds','creates','redeems',
              'rejects','positions','left','pcf_diff','holdings_mark')
    payload = [{k:r[k] if k in ('day','policy') or r[k] is None else float(r[k])
                for k in fields} for r in rows]
    (OUT/'index.html').write_text(HTML.replace('DATASET',json.dumps(payload,allow_nan=False)),
                                   encoding='utf8')


HTML = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>159915 申赎回放 · 逐日配对</title>
<style>
*{box-sizing:border-box}body{background:#f4f6f7;color:#17324a;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;margin:0}main{max-width:1200px;margin:auto;padding:26px}
h1{font-size:28px;line-height:1.35;margin:7px 0}small,p{color:#506576}p{margin:8px 0 16px}small{font-size:13px}
section{background:white;border:1px solid #d9e2e8;border-radius:10px;padding:18px;margin:16px 0}
.filters,.grid{display:flex;flex-wrap:wrap;gap:16px}label{display:grid;gap:4px}select{font:inherit;border:1px solid #94acbd;border-radius:6px;padding:6px;color:inherit;background:white}
.grid>div{flex:1 0 150px;border-top:2px solid #d1e3e3;padding-top:10px}strong{display:block;font-size:22px;font-variant-numeric:tabular-nums}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #e7edf0;padding:7px 9px}th{font-size:13px;color:#506576}th:first-child,td:first-child{text-align:left}
tr:hover{background:#eef5f7}.good{color:#007462}.bad{color:#b53c19}.bar{min-width:155px;position:relative;background:linear-gradient(to right,transparent 49.7%,#aabcd0 49.7% 50.3%,transparent 50.3%)}
i{height:12px;position:absolute;top:calc(50% - 6px);border-radius:2px}h2{font-size:18px;margin:0 0 6px}input{accent-color:#007462}
@media(max-width:600px){main{padding:12px}section{padding:12px}h1{font-size:23px}}
</style>
<main>
<small>研究回放　/　159915.SZ　/　2026 年 6 月与 9 月</small>
<h1>改变申购后的卖单，账户改善了多少？</h1>
<p>每个交易日独立从 1,000 万元、空库存开始。比较同日两种规则，保留未完成和零触发日。日终权益包括残仓与未决估值。</p>
<section class="filters">
<label>研究规则<select id="arm"><option value="half_post">固定拆半挂单</option><option value="gated_post">买一量更大才拆半</option><option value="flow">逐笔预测切换</option><option value="retry">整笔加两次补单</option><option value="original">原追单 1 bp</option><option value="original10">原追单 10 bp</option></select></label>
<label>对照规则<select id="ref"><option value="retry">整笔加两次补单</option><option value="original">原追单 1 bp</option><option value="gated_post">买一量更大才拆半</option><option value="original10">原追单 10 bp</option></select></label>
<label>核算口径<select id="basis"><option value="aligned_pnl">按公告归属日对齐</option><option value="at_est">当日预估现金</option><option value="pnl">回放日终账面</option></select></label>
<label>期间<select id="period"><option value="">全部可配对日</option><option value="202606">6 月</option><option value="202609">9 月</option></select></label>
</section>
<section><div class="grid" id="cards"></div><p id="note"></p><small>正值代表研究规则的账户权益更高。10 bp 与 1 bp 的开仓门槛不同，两者差异包含机会选择。</small></section>
<section><h2>逐日权益增量与未卖数量</h2>
<small>单位为元。成对数据按研究规则 / 对照规则排列。原追单没有统一的 6 秒截止，未卖量显示为「—」。</small>
<div class="scroll"><table><thead><tr><th>日期</th><th>权益变化</th><th>对照</th><th>差额</th><th style="text-align:center">减少　│　增加</th><th>开仓轮数</th><th>超时余量（万份）</th><th>申赎拒绝</th><th>日终持仓品种</th></tr></thead><tbody id="body"></tbody></table></div></section>
<p>固定拆分与整笔补单都使用首次买一价下两跳作为底价，6 秒未卖完将阻止后续开仓。权益差可能来自成交价、余量估值、申赎拒绝或后续轮次变动。样本用于开发，不能据此确认实盘效果。</p>
</main>
<script>
const rows=DATASET, el=id=>document.getElementById(id);
const money=n=>n.toLocaleString('zh-CN',{minimumFractionDigits:2,maximumFractionDigits:2});
const fmt=n=>n==null?'—':Number((n/1e4).toFixed(4)).toString();
function update(){
 const [a,b,k,m]=['arm','ref','basis','period'].map(id=>el(id).value), pairs=[];
 for(const x of rows.filter(r=>r.policy===a && r.day.startsWith(m) && r[k]!=null)){
  const y=rows.find(r=>r.day===x.day && r.policy===b);
  if(y && y[k]!=null)pairs.push({x,y,v:x[k]-y[k]});
 }
 const n=pairs.length,s=pairs.reduce((q,r)=>q+r.v,0),mx=Math.max(1,...pairs.map(r=>Math.abs(r.v)));
 const wins=pairs.filter(r=>r.v>0).length,ties=pairs.filter(r=>r.v===0).length;
 el('cards').innerHTML=[['配对天数',n],['合计差额（元）',n?money(s):'—'],['日均差额（元）',n?money(s/n):'—'],['改善 / 相同 / 变差',[wins,ties,n-wins-ties].join(' / ')],['最差日差额（元）',n?money(Math.min(...pairs.map(r=>r.v))):'—']].map(([t,v])=>'<div><small>'+t+'</small><strong>'+v+'</strong></div>').join('');
 el('note').textContent=(n?'':'当前组合无可比日期。')+(k==='aligned_pnl'?'9 月 14 日无可用后续公告，未纳入。':k==='pnl'?'原始现金差额归属日期有误，仅供追溯。':'保留当日预估现金，仅作敏感性对照。')+(a==='flow'?'逐笔模型只在 9 月 9、10、11、14 日运行。':'');
 el('body').innerHTML=pairs.map(({x,y,v})=>{
 const w=48*Math.abs(v)/mx,good=v>=0,bar='<i style="width:'+w+'%;left:'+(good?50:50-w)+'%;background:'+(good?'#168b79':'#d06b3e')+'"></i>';
 return '<tr><td>'+x.day.slice(4,6)+'-'+x.day.slice(6)+'</td><td>'+money(x[k])+'</td><td>'+money(y[k])+'</td><td class="'+(v===0?'':good?'good':'bad')+'">'+money(v)+'</td><td class="bar">'+bar+'</td><td>'+x.rounds+' / '+y.rounds+'</td><td>'+fmt(x.left)+' / '+fmt(y.left)+'</td><td>'+x.rejects+' / '+y.rejects+'</td><td>'+x.positions+' / '+y.positions+'</td></tr>';
 }).join('');
}
document.querySelectorAll('select').forEach(node=>node.addEventListener('change',update));update();
</script></html>"""
