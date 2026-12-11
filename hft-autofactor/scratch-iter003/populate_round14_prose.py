"""Fill round-14 prose (trigger / pipeline_run / death_map.notes / lessons)
into the server candidates.json downloaded copy.

Round 14 is the THIRD round under the tightened gate (OOS 10d + |IS/OOS mean
IC| >= 0.03 floor).  It produced the floor's first structural batch: 4 of the
5 screen deaths are term_structure-based duration/meanrun forms with highly
significant t (|t| up to ~4.9) but |mean IC| 0.010-0.016 < 0.03.  Thanks to
commit b42cf17 (constant sync), `split` and `gate.criteria` were already baked
correctly by the runner -- this script only fills the four prose fields and
asserts the baked ones.
"""
import json

SRC = "scratch-r14-artifacts/candidates_server.json"
DST = "scratch-r14-artifacts/candidates_round14_final.json"

EXPECT_SPLIT = "train 55d / OOS 10d + 1d embargo, purged day-blocked walk-forward"
EXPECT_CRITERIA = (
    "RankIC-primary: per horizon IS+OOS Newey-West |t|>=2.0, retention>=0.5 "
    "same sign, |IS mean IC|>=0.03 and |OOS mean IC|>=0.03; "
    "panel |Spearman|<=0.85; pooled dedup |Spearman|<=0.85."
)

TRIGGER = (
    "iter-003 round-14：新 gate 第三轮 + round-13 经验种子轮（四个方向全部承接 R13 "
    "lesson 7 点名的活面）。四个方向：R14A rangeposvel 第四腿深化（R13 冠军 quad 的 "
    "duration/spell_dur 形式、spreadz 加权移植 ×2、rangepremiumvel 混合腿 ×2、"
    "term_accel_hybrid × rangeposvel、rangeposlevel 位置水平腿 ×2、rangeposvel30 慢锚 + "
    "lead30 双慢 ×3、rangeedge_vel 边缘速度腿），R14B premium 深化（premiumvel/"
    "premiumlevel quad duration × lead 加权、spreadz 加权移植 ×4、premiumhybrid/"
    "premiumlvprod/premiumdiff60 组合腿、term/base × premiumlevel quad、premiumlevel/"
    "premiumvel quad agree_meanrun），R14C five_one 五层共识扩展（三种信念加权弑父配方、"
    "跨窗 xwin persist 移植、meanrun_300s、allfive 全一致、five_one−allfive contrast、"
    "wdi 共识加权 ×3、premiumlevel/bookslope 透镜、spreadz 乘法 vs 加权），"
    "R14D meanrun 体制移植 + fade 扩展 + fbi_lead dur（meanrun 移植 touchconc_oir_ofi/"
    "premiumvel quad/quad_one_odd/touchconc_zext_persist 四 base、oir_fbi meanrun 窗口 "
    "150s/600s 扫描 + w_oir_abs 加权 duration、term/accel/lead30 quad_dur、zext_fade "
    "窗口 30s/150s + ofi/wdi base 扩展）。"
)

PIPELINE_RUN = (
    "66 交易日 20250701..20250930，train 55d / OOS 10d + 1d embargo（新 gate 第三轮）。"
    "56 specs → screen 过 51 / 死 5：4 个死于 |IC|≥0.03 地板（全是 term_structure base 的 "
    "duration/meanrun 形式：fbi_lead_term_structure_x_oir_x_ofi_x_rangeposvel_quad_dur、"
    "fbi_lead_term_premiumvel_quad_dur_w_term_abs、fbi_lead_term_premiumvel_quad_agree_"
    "meanrun_300s、fbi_lead_term_structure_quad_dur_w_term_abs——15/30s IS+OOS |t| 均 ≥2"
    "（最大 |t| 4.9）、retention 正常，唯 |mean IC| 0.010-0.016 低于地板），"
    "1 个 OOS 全 horizon 符号翻转（five_one_minus_allfive_contrast_dur）。"
    "pooled Spearman 去重：51 pass_new × 331 库因子（325 rounds 1-13 入库 + 6 eval-v2 复筛），"
    "314,053 pooled rows，382 列 18,156 对记录，48 kill events = 17 new-vs-new"
    "（12 个唯一候选被砍）+ 11 new-对库（10 个唯一）+ 10 真替换（轮次纪录，前纪录 R11 的 8）"
    "+ 6 链式记录打在本轮即被杀死的 killer 身上 + 4 重复记录打在已死因子上。"
    "入库 33，库账本 331 → 364，累计替换 36 → 46，有效库 295 → 318（净新增 23）。"
)

DEATH_NOTES = [
    "R14A（rangeposvel 第四腿深化，14 specs）：13 过筛 / 8 入库。screen 死 1："
    "fbi_lead_term_structure_x_oir_x_ofi_x_rangeposvel_quad_dur（R13 冠军 quad 的 duration "
    "形：15/30s IS/OOS |t| 全 ≥2（最大 −4.88）、retention 正常，唯 |mean IC| 0.011-0.015 "
    "远低于 0.03 地板——分类器因 60s OOS t 崩塌标为 oos_collapse，实际绑定约束是地板）。"
    "去重砍 5（唯一因子 4）：spell_dur 被 quad base 吞（ρ0.89）、rangeedge_vel_quad 被 "
    "quad+spell 双杀、rangeposvel30 base 被 rangeposvel quad 吸收（慢锚无增量）、"
    "base×rangeposvel_quad_dur 被 R14B premiumlevel/premiumvel dur 夹杀（链式记录：它先杀了"
    "库因子 fbi_lead_quad_dur_w_lead_abs ρ0.954）。入库 8：term_accel_hybrid×rangeposvel "
    "quad（t 30.89，家族冠军，混合腿+新腿双确认）、lead30×rangeposvel30（t 23.12，双慢版活）、"
    "term×rangeposvel quad_w_spreadz_abs（t 22.80、ret 1.58）、base×rangepremiumvel_hybrid"
    "_quad（t 22.03）、term×rangepremiumvel_hybrid（t 17.24）、base×rangeposvel quad_w_"
    "spreadz_abs（t 17.13、ret 1.49）、term×rangeposlevel（t 12.52）、base×rangeposlevel"
    "（t 10.62）。rangeposlevel（位置水平）活但弱于速度形；rangeedge（边缘速度）死。",
    "R14B（premium 深化，14 specs）：12 过筛 / 11 入库（本轮最富家族）。screen 死 2，"
    "全是 term_structure base 的 duration/meanrun 形地板死：fbi_lead_term_premiumvel_quad_"
    "dur_w_term_abs（15s IS t −3.21 / OOS t −3.49 但 |IC| 0.010-0.016）、"
    "fbi_lead_term_premiumvel_quad_agree_meanrun_300s（15s t −4.70/−3.10 但 |IC| "
    "0.012-0.013）——term base + duration = IC 幅度崩塌定律。去重砍 1：premiumvel_quad_dur "
    "被 premiumlevel_quad_dur 吞（ρ0.968，链式：被砍者先杀了库因子 fbi_lead_quad_dur ρ0.97）。"
    "入库 11：premiumlevel_quad_dur_w_lead_abs（−0.1177 t −25.89、4h，替换 R13 负号冠军 "
    "fbi_lead_quad_dur_w_lead_abs——负号 duration 谱系第二代）、premiumlevel_quad_agree_"
    "meanrun_300s（−0.0912 t −21.82、4h）、term×premiumlevel quad（+0.1121 t 20.5）、"
    "spreadz 加权 4 个（ret 1.24-1.82，premiumlevel_w_spreadz ret 1.82 全轮最高：OOS 强于 "
    "IS）、premiumhybrid（t 17.5）、premiumlvprod（t 17.3）、lead30×premiumlevel（t 14.7）、"
    "premiumdiff60（t 11.2）、premiumvel quad_w_spreadz（t 18.4）、lead30×premiumvel_w_"
    "spreadz（t 18.9）、term×premiumvel_w_spreadz（t 19.7）。premiumlevel（水平）全面取代 "
    "premiumvel（速度）成为 premium 主表示。",
    "R14C（five_one 五层共识扩展，14 specs）：13 过筛 / 7 入库。screen 死 1："
    "five_one_minus_allfive_contrast_dur（IS +0.013..+0.022 → OOS −0.007..−0.044 全 horizon "
    "符号翻转，真 oos_collapse，且 |IC| 亦低于地板）。去重砍 6（唯一因子 6）："
    "five_one_w_consensus_mean_abs 被 w_agree_max_abs 与 meanrun 双杀——本轮五层载体的信念"
    "加权赢家是 agree_max_abs，连续三轮在 quad 载体上弑父的 consensus_mean_abs 在五层载体上"
    "失效；w_odd_inv_abs 被四方夹杀；allfive_unanimous 被库因子 quad_allagree 吞"
    "（全一致相对超级多数无增量）；x_spreadz_abs 乘法形被加权形吞；five_one meanrun_300s "
    "链式死；odd_wdi_w_agree_max_abs 被 w_odd_wdi_abs 吞。入库 7：five_one_consensus_xwin_"
    "persist_dur（+0.1383 t 31.4 亚军，跨窗持续成功移植到五层载体——R13 的 xwin 仅 consensus "
    "层活）、five_one_w_agree_max_abs（+0.1530 t 31.0，第四次信念加权弑父）、five_one_w_"
    "consensus_mean_abs_x_spreadz_abs（+0.1297 t 30.9、ret 1.54，加权父本死而 spreadz 子入库）、"
    "odd_wdi_quad_dur_w_odd_wdi_abs（+0.2064 t 27.5，本轮 IC 最高）、five_one_premiumlevel"
    "（+0.1639 t 25.0）、five_one_bookslope（+0.1633 t 20.1）、quad_wdi_w_consensus_mean_abs"
    "（+0.1432 t 17.5，第五次弑父）。five_one 载体 = 最富透镜 base。",
    "R14D（meanrun 体制移植 + fade 扩展 + fbi_lead dur，14 specs）：13 过筛 / 7 入库。"
    "screen 死 1：fbi_lead_term_structure_quad_dur_w_term_abs（与 R14A/R14B term-duration "
    "死同构：15/30s |t| ≥2（最大 −4.26）但 |IC| 0.012-0.016 低于地板）。去重砍 6（唯一因子 "
    "6）：meanrun 移植 4/6 死——touchconc_oir_ofi/quad_one_odd/touchconc_zext_persist "
    "meanrun 全被同 base duration 形吞（touchconc_zext_persist_meanrun 同时复杀死因子 "
    "touchconc_zext_persist_dur）、oir_fbi meanrun 150s/600s 窗口扫描双死（300s 是甜点位）、"
    "fade_30s 被 150s 吞。入库 7：oir_fbi_zvel_agree_meanrun_w_oir_abs（+0.1535 t 31.5、"
    "3h，本轮冠军——meanrun 谱系第三代升级：加权 duration 形同时替换 meanrun_300s（ρ0.868）"
    "与 mismatch_dur_w_oir_abs（ρ0.914）双杀）、fbi_lead30_quad_dur_w_lead_abs（−0.1412 "
    "t −23.6、4h，替换 fbi_lead30_oir_zvel_diff_15s）、fbi_lead_premiumvel_quad_agree_"
    "meanrun_300s（−0.0895 t −15.3、3h，meanrun 移植仅存者之一）、fbi_lead_accel_quad_dur_"
    "w_accel_abs（−0.0380@60s t −14.9、3h）、wdi_zext_fade_60s（−0.1146 t −14.5，fade 扩展"
    "到 wdi base 活）、touchconc_zext_fade_150s（−0.1291 t −14.2，60→150s 窗口升级替换 60s "
    "版）、ofi_zext_fade_60s（−0.0467@30s t −5.4 边缘）。zext_fade contrarian 负号链跨 "
    "base × 窗口扩展。",
]

LESSONS = [
    "新 GATE 第三轮画像：过筛率 51/56 = 91.1%（R13 为 94.6%），入库 33。**|IC|≥0.03 地板"
    "首次批量结构性拦截**：5 死中 4 个全是 term_structure base 的 duration/meanrun 形式，"
    "15/30s IS+OOS |t| 全 ≥2（最大 |t| 4.9）、retention 正常，唯 |mean IC| 0.010-0.016 "
    "低于地板（死因分类器无地板模式，按 t 标为 oos_collapse，实际绑定约束是地板）；第 5 死"
    "（five_one−allfive contrast）是真 OOS 符号翻转。定律：term_structure 腿是强 quad 腿"
    "（R14A/B 共 5 入库），但作 duration/meanrun base 时 IC 幅度崩塌——期限结构一致性的"
    "时长化统计真实但经济量级低于门槛。R13 预言「地板的结构性拦截要到门控/极端类候选轮才显现」"
    "提前兑现，触发者不是极端类而是 duration 类。",
    "R14C 信念加权赢家在五层载体上易主：agree_max_abs 胜出（t 31.0，第四次弑父），"
    "consensus_mean_abs 死——信念加权的赢家是载体相关的（quad consensus 载体 → "
    "consensus_mean_abs 三连冠 R11-R13；五层超级多数载体 → agree_max_abs：有明确异议者时，"
    "同意阵营的极端信念才最关键）。odd_wdi_dur_w_odd_wdi_abs +0.2064 = 本轮 IC 最高"
    "（信念加权在 wdi base 同样成立）。allfive 全一致扩展死于 quad_allagree（ρ0.90）："
    "第五层的信息在超级多数/异议结构，不在全一致；five_one−allfive contrast 符号翻转死。"
    "five_one 载体是最富透镜 base：premiumlevel（+0.1639）/bookslope（+0.1633）/xwin "
    "persist（+0.1383 t 31.4，跨窗持续成功移植到五层载体）全活。",
    "R14B PREMIUMLEVEL 取代 PREMIUMVEL 成为最富家族（11 入库、主链零 dedup 死）："
    "premiumlevel_quad_dur_w_lead_abs（−0.1177、4h）替换 R13 负号冠军（负号 duration 谱系"
    "第二代）；premiumlevel quad/meanrun/spreadz 全活。premiumvel 仅以混合组件存活"
    "（rangepremiumvel_hybrid/premiumhybrid/premiumlvprod）。水平（level）是比速度更稳的 "
    "premium 表示。rangepremiumvel 混合腿在 2 个 quad 里击败纯 premiumvel 腿（两条替换升级 "
    "ρ0.936/0.934）：日区间位置速度 + premium 速度的同腿组合 = 流动性确认腿。spreadz 加权"
    "移植到 premium quad 4/4 活且 retention 1.24-1.82（OOS 强于 IS）——spread-z 条件化形式"
    "在样本外增强。",
    "R14A RANGEPOSVEL 第四腿深化：hybrid 腿 × rangeposvel 双确认最强（term_accel_hybrid × "
    "rangeposvel quad t 30.9）；lead30 × rangeposvel30 双慢版活（t 23.1）；rangeposlevel"
    "（位置水平）活但弱于速度形（t 12.5/10.6）；rangeedge（边缘速度）死；duration 形一死"
    "（地板）一被夹杀。spreadz 加权移植到 rangeposvel quad 2/2 活（ret 1.49/1.58）。",
    "R14D MEANRUN 体制清点：移植 4/6 死（touchconc_oir_ofi/quad_one_odd/touchconc_zext_"
    "persist base 全被同 base duration 吞），仅 premiumvel quad meanrun（负号 −0.0895、3h）"
    "与 oir_fbi 加权 dur 活；窗口 300s 甜点位再确认（150s/600s 双死）；加权 duration 形"
    "（w_oir_abs）击败裸 meanrun——meanrun 谱系连续第三轮替换式升级产出本轮冠军（t 31.5，"
    "同时双杀 meanrun_300s 与 mismatch_dur）。zext_fade contrarian 负号链扩展：wdi base 活"
    "（t −14.5）、150s > 60s 替换升级、ofi base 边缘（t −5.4）——fade 的活窗尺度与 persist "
    "不同（persist 60s 封顶 R13，fade 150s 活）。",
    "去重账本：48 kill events = 28 new-side（17 new-vs-new 12 唯一 + 11 new-对库 10 唯一；"
    "合计 18 唯一新因子被砍 = 51−33 ✓）+ 20 条对库记录（**10 真替换 = 轮次纪录**，前纪录 "
    "R11 的 8 + 6 链式记录 killer 本轮即死 + 4 重复记录打已死因子：fbi_lead_oir_zvel_diff_"
    "15s ×3（R9 起已死）、touchconc_zext_persist_dur ×1（R13 起已死））。真替换 10："
    "3 条信念加权弑父（five_one→agree_max_abs、quad_wdi→consensus_mean_abs、odd_wdi→"
    "odd_wdi_abs）+ 2 条混合腿升级（premiumvel quad 与 term×premiumvel quad 均让位 "
    "rangepremiumvel_hybrid）+ 2 条负号 dur 代际（premiumlevel_dur、lead30_quad_dur）+ "
    "2 条 meanrun 谱系（agree_meanrun_w_oir_abs 双杀）+ 1 条 fade 窗口（150s→60s）。"
    "库账本 331 → 364，累计替换 36 → 46，有效库 295 → 318（净新增 23）。watchlist 57 对"
    "新高：rangepremiumvel_hybrid quad × fbi_lead_x_oir_x_ofi_triple ρ0.848 贴墙、"
    "premiumlevel_dur × fbi_lead_ts_agree ρ0.844——premiumlevel 谱系逼近 ts_agree 谱系"
    "饱和边界，下轮 premium/rangepos 变体预期批量落 watchlist。",
    "下轮种子：活面 = premiumlevel 谱系深化（watchlist 0.844 贴墙需换维：dur 其他窗口/"
    "透镜、与 rangepos 交互）、five_one 载体透镜继续扩展（spreadz、更多 base）、oir_fbi "
    "meanrun 谱系加权 dur 形（w_oir_abs 换其他加权/base 移植）、zext_fade base/窗口扩展"
    "（wdi 150s、premium base）、rangeposvel 谱系换维（watchlist 0.848 贴墙）、xwin persist "
    "移植其他载体（wdi/ofi）。死向回避：term_structure duration/meanrun base（地板）、"
    "allfive 全一致、five_one 减法 contrast、meanrun 移植 touchconc/quad_one_odd base、"
    "|vel| 幅度加权、quad base 上非 spread-z 加权。",
]


def main() -> None:
    with open(SRC, encoding="utf-8") as f:
        cand = json.load(f)
    b = cand["iter003_round14"]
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
    b2 = json.load(open(DST, encoding="utf-8"))["iter003_round14"]
    print("split:", b2["split"])
    print("criteria:", b2["gate"]["criteria"][:80], "...")
    print("lessons:", len(b2["lessons"]), "| death notes:", len(b2["death_map"]["notes"]))
    print("trigger:", b2["trigger"][:60], "...")
    print("pipeline_run:", b2["pipeline_run"][:60], "...")


if __name__ == "__main__":
    main()
