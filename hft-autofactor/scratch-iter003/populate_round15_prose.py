"""Fill round-15 prose (trigger / pipeline_run / death_map.notes / lessons)
into the server candidates.json downloaded copy.

Round 15 is the FOURTH round under the tightened gate (OOS 10d + |IS/OOS
mean IC| >= 0.03 floor).  55/56 pass screen -- the single death is an
implementation bug (polars 1.43.2 `cum_sum().over(<inline window expr>)`
silently returns zeros -> constant panel -> null ICs -> is_dead), not an
economic death.  Thanks to commit b42cf17 (constant sync), `split` and
`gate.criteria` were already baked correctly by the runner -- this script
only fills the four prose fields and asserts the baked ones.
"""
import json

SRC = "scratch-r15-artifacts/candidates_server.json"
DST = "scratch-r15-artifacts/candidates_round15_final.json"

EXPECT_SPLIT = "train 55d / OOS 10d + 1d embargo, purged day-blocked walk-forward"
EXPECT_CRITERIA = (
    "RankIC-primary: per horizon IS+OOS Newey-West |t|>=2.0, retention>=0.5 "
    "same sign, |IS mean IC|>=0.03 and |OOS mean IC|>=0.03; "
    "panel |Spearman|<=0.85; pooled dedup |Spearman|<=0.85."
)

TRIGGER = (
    "iter-003 round-15：新 gate 第四轮 + round-14 经验种子轮（四个方向全部承接 R14 "
    "lesson 点名的活面，并对两个 watchlist 贴墙谱系换维）。四个方向：R15A premiumlevel "
    "quad 换维深化（premiumlevel quad 的 spell_dur 形式、dur 窗口 150s/600s 扫描 × lead "
    "加权、spreadz 加权移植 ×2、premiumlevel×rangeposlevel / premiumlevel×rangeposvel / "
    "premiumvel×rangeposlevel 三条混合腿 quad、premiumdiff15/300 差分 quad ×2、five_one×"
    "premiumlevel×spreadz、quad_wdi×premiumlevel_agree、odd_wdi×premiumlevel agree/div），"
    "R15B 五层共识透镜扩展（trade_imbalance_60s / avg_trade_size_60s / vol_regime 三个新"
    "第五层透镜、zext_gate/zext_agree 门控、spell 形式、dur 窗口 150s、xwin persist f30s "
    "快窗 + agree_max_abs 加权 + spreadz 乘法、quad_wdi agree_max 移植 + spreadz），"
    "R15C oir_fbi meanrun 谱系 base 移植与形式扩展（oir×wdi / ofi×fbi / wdi×fbi 跨层 "
    "base 移植 ×4、spell age 活体时长形式、xwin persist、meanrun 窗口 150s/600s、"
    "w_oir_abs×fbi_abs 双加权、spreadz 加权、touchconc zext fade 300s 窗扩 + 150s×spreadz、"
    "wdi/ofi fade 窗口扩展），R15D rangepos 新形式 + xwin persist 移植（rangeposaccel / "
    "rangeposvel_sfgap 新腿 quad、touchconc_zaccel agree xwin persist、xwin persist 移植 "
    "odd_wdi / fbi_lead / fbi_lead30 / rangeposvel 四载体、oir_fbi×rangeposvel agree dur、"
    "touch_conc_zaccel×range_pos_vel agree、touchconc_zext_persist×rangeposvel agree）。"
)

PIPELINE_RUN = (
    "66 交易日 20250701..20250930，train 55d / OOS 10d + 1d embargo（新 gate 第四轮）。"
    "56 specs → screen 过 55 / 死 1：唯一 screen 死 fbi_lead_premiumlevel_quad_spell_dur_"
    "w_lead_abs 是实现 bug 死而非经济死——门控每天正常点火（约 7% 行），但 spell 统计的 "
    "`g.cum_sum().over(grp)`（grp 为内联窗口表达式）在 polars 1.43.2 静默返回全零 → 面板"
    "恒为 0 → 全 horizon IC null → is_dead（duplicate check 的 panel_max_corr=−1.0 是 "
    "screen 对 NaN 相关的哨兵值而非真实共线；同模式服务器复现，物化分区键后修复）。"
    "pooled Spearman 去重：55 pass_new × 364 库因子（358 rounds 1-14 入库 + 6 eval-v2 "
    "复筛），314,053 pooled rows，419 列 21,505 对记录（增量数学：只算新×库+新×新），"
    "65 kill events = 19 new-vs-new（13 唯一）+ 18 new-对库（16 唯一）→ 20 唯一新因子被砍"
    " + 7 真替换 + 2 链式记录 + 19 复杀已死因子。入库 35，库账本 364 → 399，累计替换 "
    "46 → 53，有效库 318 → 346（净新增 28）。"
)

DEATH_NOTES = [
    "R15A（premiumlevel quad 换维深化，14 specs）：13 过筛 / 10 入库。screen 死 1："
    "fbi_lead_premiumlevel_quad_spell_dur_w_lead_abs——实现 bug 死：spell 的 cum_sum()."
    "over(内联窗口表达式) 在 polars 1.43.2 静默全零（门控本身日均点火 ~7%，物化分区键"
    "后同式复活 4583 非零行），panel_max_corr −1.0 是 screen NaN 哨兵。同一 spell age "
    "思想在 R15C 用 cum_max(ts_ms) 配方做出本轮冠军——方向未死，配方有坑。去重砍 3（唯一）："
    "dur 窗口 150s/600s 被 300s 主链吞（premiumlevel dur 甜点位确认 300s）、agree_meanrun×"
    "spreadz 被 dur×spreadz 吞。入库 10：premiumlevel_dur×spreadz（−0.0583@60s t −12.89、"
    "ret 1.84 全轮最高）、five_one×premiumlevel×spreadz（t 23.40、ret 1.49）、"
    "premiumlevel_rangeposvel_hybrid_quad（t 21.08，真替换库因子 premiumlevel_quad "
    "ρ0.8804）、premiumdiff15 quad（t 18.15）、premiumlevel_rangeposlevel_hybrid（t 16.97）、"
    "quad_wdi×premiumlevel_agree（t 16.27）、odd_wdi×premiumlevel_div（t 15.84）、"
    "premiumdiff300 quad（t 15.33）、odd_wdi×premiumlevel_agree（t 14.56）、"
    "premiumvel_rangeposlevel_hybrid（t 14.26）。混合腿与差分形式全活，premiumlevel 谱系"
    "换维成功绕过 watchlist 墙。",
    "R15B（五层共识透镜扩展，14 specs）：14 过筛 / 9 入库（本轮过筛率最高家族，零 screen "
    "死）。三个新第五层透镜全活：tradeimb（t 33.47 亚军）、tradesize（+0.1662 本轮 IC "
    "最高、t 25.71）、volregime（+0.1631 t 20.22）——第五层信息维度远未饱和。入库 9："
    "xwin_persist_dur_w_agree_max_abs（t 32.61，第五次信念加权弑父 ρ0.9989 杀 xwin 未加权"
    "父本）、xwin_persist_dur_f30s（t 31.11，30s 快窗与 60s 父本独立共存）、xwin×spreadz"
    "（ret 1.58）、quad_wdi_agree_max（t 18.50，ρ0.9984 弑父杀 consensus_mean 加权形——"
    "agree_max 在 quad_wdi 异议载体也赢）、quad_wdi_agree_max×spreadz（ret 1.68）、"
    "zext_gate（t 11.96 单 horizon）。去重砍 5（唯一）：spell_dur 被 share dur 家族三方"
    "吞（ρ>0.85：五层载体上活体 spell 无增量）、dur_150s 被 300s 主链吞、zext_agree 被 "
    "zext_gate 吞、agree_max×spreadz 被 consensus_mean×spreadz 吞。",
    "R15C（oir_fbi meanrun 谱系 base 移植 + spell age，14 specs）：14 过筛 / 8 入库（零 "
    "screen 死）。入库 8：oir_fbi_zvel_agree_spell_w_oir_abs（+0.1519@15s t +33.75 本轮"
    "冠军——meanrun 谱系第四代升级：活体 spell age 与 trailing meanrun 父本 ρ<0.85 独立"
    "共存且更强，cum_max(ts_ms) 配方）、oir_wdi_zvel_agree_meanrun_w_oir_abs（t 32.53，"
    "真替换 R14 冠军 oir_fbi 版 ρ0.9672——wdi≈oir 代理仍有增量）、wdi_fbi_zvel_agree_"
    "meanrun_w_wdi_abs（+0.1644 t 23.89，全 5 horizons 通过，真替换 wdi_zvel_extreme_15s "
    "ρ0.8775）、ofi_fbi port（t 8.80，真替换 ofi_15s_zvel_extreme_15s ρ0.9507）、w_"
    "spreadz_abs（best 30s、ret 1.25）、touchconc_fade_150s×spreadz（ret 1.16）、"
    "touchconc_zext_fade_dur_150s（−0.1686 t −14.74，fade duration 形杀死 300s 窗口版）、"
    "ofi_zext_fade_150s（真替换 60s 版 ρ0.9109，窗口延伸链继续）。去重砍 6（唯一）：meanrun "
    "窗口 150s/600s 双死（300s 甜点位第三次确认）、双加权 w_oir_x_fbi 被 w_oir_abs 吞、"
    "xwin_persist 在 oir_fbi 载体死（链式记录：先杀库因子 resolved_dur ρ0.901 但因自身"
    "被死因子 meanrun_300s 反杀而保留）、wdi_fade_150s 被 60s 吞（wdi base fade 甜窗 ≠ "
    "touchconc）。",
    "R15D（rangepos 新形式 + xwin persist 移植，14 specs）：14 过筛 / 8 入库（零 screen "
    "死）。入库 8：odd_wdi_quad_xwin_persist_dur（+0.1503 t 23.24、4h、ret 1.09——xwin "
    "persist 移植 odd_wdi 异议载体成功）、rangeposaccel_quad（t 18.75，位置加速度新腿活）、"
    "touchconc_zext_persist×rangeposvel_agree（t 18.23）、fbi_lead30×rangeposvel30_w_"
    "spreadz（ret 1.45）、touchconc_zaccel_xwin_persist_dur（t 14.81@30s）、rangeposvel_"
    "sfgap_quad（t 14.09）、oir_fbi×rangeposvel_agree_dur（t 12.08、4h）、touch_conc_"
    "zaccel×range_pos_vel_agree（t 6.08 尾部）。去重砍 6（唯一）：rangepremiumvel_hybrid_"
    "quad_dur 被 premiumlevel dur 家族三方夹杀（其对库因子 fbi_lead_quad_dur 的杀记录是"
    "复杀——该因子 R14 已死）、xwin persist 移植 fbi_lead 载体死（被 premiumlevel dur 吞）"
    "、fbi_lead30_rangeposvel30_xwin 被非 xwin 兄弟吞、oir_fbi_xwin 链式死。xwin persist "
    "移植清点：共识/异议家族载体（five_one/odd_wdi/touchconc_zaccel）活，flow-lead 载体"
    "（fbi_lead/fbi_lead30/oir_fbi）全死。",
]

LESSONS = [
    "新 GATE 第四轮画像：过筛率 55/56 = 98.2%（新 gate 时代新高），入库 35，库账本 364 "
    "→ 399，有效库 318 → 346（净新增 28），watchlist 57 → 47（大批高对库相关被替换式"
    "解决而非挂墙）。唯一 screen 死是实现 bug 死（polars 陷阱）而非经济死——本轮零经济"
    "screen 死，四个方向全部产出。",
    "本轮头号发现：SPELL AGE 活体时长形式在 meanrun 谱系突破——oir_fbi_zvel_agree_spell_"
    "w_oir_abs（t 33.75）第四代升级出冠军：活体 spell age 与 trailing meanrun 父本在 "
    "oir_fbi 载体上 ρ<0.85 独立共存且更强（新信息而非克隆）；同一形式在五层共识载体上"
    "被 share dur 家族吞（ρ>0.85）——spell 形式的增量是载体相关的：base 记忆性越强，"
    "活体时长与尾随统计的分化越大。实现教训（重要 DSL 坑）：cum_sum().over(内联窗口"
    "表达式) 在 polars 1.43.2 静默返回全零（服务器复现：同式物化分区键后 4583 非零行"
    "复活；8 行最小反例却能算对 → 小面板 smoke 抓不到），cum_max(ts_ms) 时间戳配方是"
    "安全实现；screen duplicate check 对 NaN 相关记 −1.0 哨兵（screen.py 265 行），"
    "panel_max_corr=−1.0 就是常数面板的诊断签名——R16 brief 应把 inline-expr over() "
    "列为 DSL 禁区并要求 smoke 增加非常数面板检查。",
    "第五层透镜远未饱和（R15B 三新透镜全活）：trade_imbalance_60s（t 33.47 亚军）、"
    "avg_trade_size_60s（+0.1662 本轮 IC 最高、t 25.71）、vol_regime（+0.1631 t 20.22）。"
    "five_one 共识的第五层 = 开放矿脉：成交行为类透镜（谁在交易、以多大体量、什么波动"
    "体制）与既有盘口/NAV 类透镜正交。R15B 同时零 screen 死 = 本轮最纯家族。",
    "信念加权赢家结论改写：agree_max_abs 在 quad_wdi 异议载体（ρ0.9984 弑父）与 five_"
    "one xwin 载体（ρ0.9989 弑父）双杀 consensus_mean 系——R14 的「赢家载体相关（quad "
    "consensus 载体 → consensus_mean_abs）」修正为「凡有明确异议结构的载体（five_one "
    "超级多数 / quad_wdi one_odd / 其 xwin 衍生）agree_max 恒赢」；consensus_mean 的"
    "存活域收缩到无异议者的同质共识载体。spreadz 加权 × agree_max 组合 ret 1.58-1.68："
    "spread-z 条件化继续全活且 OOS 强于 IS。",
    "跨层 BASE PORT 清点（R15C）：zvel_agree 模板跨 base 移植仍出增量——oir×wdi port "
    "真替换 R14 冠军 oir×fbi 版（ρ0.9672：wdi≈oir 代理但端口携带增量）、wdi×fbi port "
    "全 5 horizons 通过并替换 wdi_zvel_extreme（老极端因子正式退休）、ofi×fbi port 替换 "
    "ofi extreme（kill_t 4.32 弱替换）；meanrun 谱系已四代（meanrun → agree_meanrun → "
    "w_oir_abs 加权 dur → spell age）且每代都有真替换。死侧：oir_fbi 载体的 xwin "
    "persist 与 w_oir×w_fbi 双加权。fade 窗口链：ofi 60→150s 替换、touchconc fade_dur "
    "形 −0.1686 杀 300s 窗、wdi 150s 被 60s 吞——fade 甜窗 base 相关（touchconc≥150s、"
    "ofi 150s、wdi 60s）。watchlist 出现首批负 ρ 对：fade_dur_150s × zext_persist_dur "
    "−0.822、× zext_ofi_agree_dur −0.798——fade 与 persist 是同一 regime 的两面，负相关"
    "本身即 regime 信号。",
    "xwin persist 移植清点（跨 R14/R15）：共识/异议家族载体活（five_one R14、odd_wdi "
    "t 23.24 4h ret 1.09、touchconc_zaccel t 14.81），flow-lead 载体全死（fbi_lead/"
    "fbi_lead30/oir_fbi 三载体零存活）——跨窗持续是共识类载体的专属放大器，flow-lead "
    "谱系的持续性已由 meanrun/spell 形式承接。rangepos 新腿：rangeposaccel（位置加速度）"
    "活 t 18.75、sfgap 活 t 14.09，与 watchlist 上的 rangeposvel_sfgap × rangeposaccel "
    "ρ0.795 对互证。",
    "去重账本：65 kill events = 37 new-side（19 new-vs-new 13 唯一 + 18 new-对库 16 唯一；"
    "合计 20 唯一新因子被砍 = 55−35 ✓）+ 28 对库记录（7 真替换 + 2 链式 + 19 复杀已死"
    "因子）。**复杀 19 创历史新高**：premiumlevel dur 主链对已死的 fbi_lead dur 谱系持续"
    "吸附（fbi_lead_quad_dur ×4、fbi_lead_oir_zvel_diff_15s ×4、mismatch_dur ×4、"
    "meanrun_300s ×2、fbi_lead_ts_agree ×1——ts_agree 自 R13 被替换后残影仍在被反复打）。"
    "真替换 7：2 信念加权弑父 + 1 冠军替换（oir_wdi port 杀 R14 冠军）+ 2 老极端因子"
    "清退（wdi/ofi zvel_extreme 让位 meanrun port）+ 1 fade 窗口（ofi 60→150s）+ 1 混合"
    "腿升级（premiumlevel quad → +rangeposvel hybrid）。链式 2：touchconc_fade_150s ← "
    "fade_300s（killer 被 fade_dur 杀）、resolved_dur ← xwin_persist（killer 被死因子"
    "反杀）——两个库因子均幸存。",
    "R16 种子：活面 = spell age 形式移植其他载体（必须用 cum_max 配方：five_one/odd_wdi/"
    "touchconc/wdi_fbi base）、第五层透镜继续（large_trade_share/n_trades/trade_gap_ms "
    "等成交行为维）、oir_wdi port 的 spell 形与加权变体、fade×persist 负相关 regime 组合、"
    "agree_max 加权移植剩余载体、premiumlevel dur × spreadz（ret 1.84）透镜扩展。死向"
    "回避：term_structure duration/meanrun base（地板）、premiumlevel dur 300s 以外窗口、"
    "xwin persist 移植 flow-lead 载体、w_oir×w_fbi 双加权、fade 窗口外推到 wdi 150s、"
    "cum_sum().over(内联窗口表达式)（DSL 禁区，必须先物化分区键）。",
]


def main() -> None:
    with open(SRC, encoding="utf-8") as f:
        cand = json.load(f)
    b = cand["iter003_round15"]
    # assert the runner-baked constants are already correct (b42cf17 fix)
    assert b["split"] == EXPECT_SPLIT, f"split mismatch: {b['split']!r}"
    assert b["gate"]["criteria"] == EXPECT_CRITERIA, (
        f"criteria mismatch: {b['gate']['criteria']!r}"
    )
    b["trigger"] = TRIGGER
    b["pipeline_run"] = PIPELINE_RUN
    b["death_map"]["notes"] = DEATH_NOTES
    b["lessons"] = LESSONS
    with open(DST, "w", encoding="utf-8") as f:
        json.dump(cand, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("wrote", DST)
    # sanity echo
    b2 = json.load(open(DST, encoding="utf-8"))["iter003_round15"]
    print("split:", b2["split"])
    print("criteria:", b2["gate"]["criteria"][:80], "...")
    print("lessons:", len(b2["lessons"]), "| death notes:", len(b2["death_map"]["notes"]))
    print("trigger:", b2["trigger"][:60], "...")
    print("pipeline_run:", b2["pipeline_run"][:60], "...")


if __name__ == "__main__":
    main()
