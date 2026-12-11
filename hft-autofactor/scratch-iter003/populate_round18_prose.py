"""Fill round-18 prose (trigger / pipeline_run / death_map.notes / lessons)
into the server candidates.json downloaded copy.

Round 18 is the SEVENTH round under the tightened gate (OOS 10d + |IS/OOS
mean IC| >= 0.03 floor).  54/56 screen pass (2 is_dead: both new opposing-
pair difference probes).  Dedup: 77 kill events incl. 8 genuine
replacements (4 = regime-difference lineage upgrades); 25 admitted;
library 444 -> 469.  Gate strings are runner-baked; this script fills the
four prose fields only.
"""
import json

SRC = "scratch-r18-artifacts/candidates_server.json"
DST = "scratch-r18-artifacts/candidates_round18_final.json"

EXPECT_SPLIT = "train 55d / OOS 10d + 1d embargo, purged day-blocked walk-forward"
EXPECT_CRITERIA = (
    "RankIC-primary: per horizon IS+OOS Newey-West |t|>=2.0, retention>=0.5 "
    "same sign, |IS mean IC|>=0.03 and |OOS mean IC|>=0.03; "
    "panel |Spearman|<=0.85; pooled dedup |Spearman|<=0.85."
)

TRIGGER = (
    "iter-003 round-18：新 gate 第七轮 + round-17 经验种子轮（四个方向全部承接 R17 "
    "lesson 点名的活面）。四个方向：R18A volregime 透镜继续移植（premiumlevel quad "
    "dur 下一代 + spreadz 成员上的 volregime 门控变体、touchconc ofi_agree 载体、"
    "five_one_odd premiumlevel 载体、wdi_fbi meanrun 双加权组合、oir_fbi meanrun 首次 "
    "volregime、王载体 five_one xwin persist 的第三轴组合、wdi_fbi spell×volregime、"
    "odd_wdi quad volregime_gate——R17 验证 volregime 是五层加权新王轴），R18B "
    "watchlist 定向打击（R17 四对 ρ0.80-0.85 各 2 变体）+ regime 差值谱系加深（"
    "fade_minus_persist 家族 ltns/ltshare 加权升级 + 60s 窗口扩展 + 新对立对 "
    "extreme_minus_quiet 探针），R18C 透镜门控扩展到 7 个从未门控的载体（odd_wdi 三"
    "门、王载体 ltns/ltshare 双门、premiumlevel quad 双门、touchconc fade 双门、"
    "oir_fbi/ofi_fbi meanrun ltshare 门、five_one_odd ltshare 载体 ntrades 门、"
    "touchconc ofi_agree ntrades 门、wdi_fade tradegap 门——R17 门控 4 新载体全活），"
    "R18D agree_max 加深剩余透镜载体 + 负 ρ 跟进 + 王载体第三轴（five_one_odd "
    "ltns/volregime/premiumlevel 载体 agree_max 再加权、touchconc ofi_agree 双透镜、"
    "ofi_agree_minus_fade 差值探针、wdi_fbi 门控×spreadz 双条件、spell 透镜×spreadz、"
    "wdi_fade ltshare 第三腿、王载体 agree_max×volregime、odd_wdi 自/信念×volregime）。"
)

PIPELINE_RUN = (
    "66 交易日 20250701..20250930，train 55d / OOS 10d + 1d embargo（新 gate 第七轮）。"
    "56 specs → screen 过 54 / 死 2（均 is_dead：两个新对立对差值探针——R18B "
    "extreme_minus_quiet 成交强度对立对 + R18D ofi_agree_minus_fade 同源衰减系差值）。"
    "pooled Spearman 去重：54 pass_new × 444 库因子，498 列 25,407 对，77 HIGH kill "
    "events = 16 new-vs-new（13 唯一）+ 30 对库（25 唯一）→ 29 唯一新因子被砍 + "
    "**8 真替换**（4 个 = regime 差值谱系加权/窗口升级）+ 5 链式记录 + 18 复杀。"
    "入库 25，库账本 444 → 469，累计替换 71 → 79，有效库 373 → 390（净新增 17），"
    "watchlist 33 → 34。"
)

DEATH_NOTES = [
    "R18A（volregime 透镜继续移植，14 specs）：14 过筛 / 3 入库（零 screen 死）。入库 3："
    "oir_fbi_zvel_agree_meanrun_x_volregime_abs（+0.0891@30s t +22.19 4h——oir_fbi "
    "meanrun 载体首次 volregime 激活）、odd_wdi_quad_dur_volregime_gate（+0.1386 t "
    "+19.09——volregime 门控在 odd_wdi 载体激活）、fbi_lead_premiumlevel_quad_dur_x_"
    "spreadz_abs_volregime_gate（−0.0696 t −9.85 ret 1.70——premiumlevel quad 载体 "
    "volregime 门控激活，负号）。去重砍 11（本轮被砍最重家族）：王载体 ×volregime×"
    "spreadz 第三腿被 x_spreadz 单条件库因子吞（volregime 第三腿冗余）、王载体 w_ltns "
    "双加权被王本身吞、five_one_odd premiumlevel volregime 3 兄弟被 premiumlevel 父本 + "
    "agree_max 家族吞（premiumlevel 载体已饱和）、wdi_fbi meanrun volregime 双加权 2 兄弟"
    "被 R18B ltshare/agree_max 版吞、touchconc ofi_agree volregime 2 兄弟被父本 + ltshare "
    "家族吞（volregime 在 touchconc 载体无增量——延续 R17）、oir_fbi volregime×spreadz 被"
    "库 w_spreadz 吞（单条件已吸收增量）、wdi_fbi spell×volregime 被 oir_fbi spell 库因子"
    "吞（wdi≈oir 同源定律）。",
    "R18B（watchlist 定向打击 + regime 差值加深，14 specs）：13 过筛 / 6 入库（1 screen "
    "死）。入库 6：wdi_fbi_zvel_agree_meanrun_w_ltshare_abs（+0.1268@15s t **+30.28 本轮"
    "冠军** 4h——brief 偏差替补变体加冕：原 pair-4 槽位名已存在，替补的 ltshare 版同时"
    "砍掉 R18A 两个 volregime 双加权兄弟）、wdi_zext_fade_dur_60s_w_ltshare_abs_ntrades_"
    "gate（−0.0953 t −23.18——watchlist 定向第二代：R17 命中因子加 ntrades 门）、"
    "touchconc_zext_fade_minus_persist_dur_60s_w_ltns_abs（−0.1421 t −21.53 **ret 1.75 "
    "全项目新纪录**，ρ0.9579 真替换单腿父本）、touchconc_zext_fade_minus_persist_dur_300s_"
    "w_ltns_abs（−0.1716 t −18.35，双替换：ρ0.8614 窗口替换 150s ltns 版 + ρ0.8577 替换"
    " 300s 单腿）、wdi_zext_fade_minus_persist_dur_60s_w_ltshare_abs（−0.1403 t −16.09 "
    "ret 1.51，ρ0.9488 替换单腿）、ofi_fbi_zvel_ts_agree_spell_w_ltshare_abs（+0.0722@30s "
    "t +12.18，ρ0.9803 替换同门 w_ofi 版）。screen 死 1：touchconc_zext_extreme_minus_"
    "quiet_dur_150s（is_dead——新『极端 vs 平静』成交强度对立对差值无残差，差值模板第三"
    "个实证边界）。去重砍 7：ofi_fbi spell ltns 版被 ltshare 版吞（spell 载体 ltshare>"
    "ltns）、wdi_fade ltshare×spreadz 被 odd_wdi agree_max×spreadz 跨载体吞、wdi_fbi "
    "volregime×agree_max 双加权被库 agree_max 单加权吞（双加权饱和定律再现）、wdi regime "
    "差值 ltns 版被 ltshare 版吞、touchconc regime 差值 300s ltshare 版被 ofi_agree "
    "ltshare 跨载体吞、150s ltns×spreadz 被 ofi_agree×spreadz 家族跨载体吞、ofi regime "
    "差值 ltns 版被未加权父本吞（ofi 载体 ltns 无增量）。",
    "R18C（透镜门控扩展，14 specs）：14 过筛 / **12 入库（本轮最富家族，入库率 85.7% "
    "创纪录）**。入库 12：five_one_odd_consensus_dur_ltshare_ntrades_gate（t +19.09）、"
    "five_one_consensus_xwin_persist_dur_ltns_gate（t +18.79——**王载体首次门控激活**）、"
    "five_one_consensus_xwin_persist_dur_ltshare_gate（t +18.03）、fbi_lead_premiumlevel_"
    "quad_dur_ltns_gate（−0.0705 t −18.51——premiumlevel 载体首次门控，负号）、odd_wdi_"
    "quad_dur_ltshare_gate（t +18.09）、touchconc_zext_ofi_agree_dur_ntrades_gate（t "
    "+17.05）、oir_fbi_zvel_agree_meanrun_ltshare_gate（t +16.62）、odd_wdi_quad_dur_"
    "ltns_gate（t +13.66）、wdi_zext_fade_dur_60s_tradegap_gate（−0.0372@60s t −13.44）、"
    "fbi_lead_premiumlevel_quad_dur_ltshare_gate（−0.0385@60s t −13.41）、odd_wdi_quad_"
    "dur_tradegap_gate（+0.0370@60s t +11.46）、ofi_fbi_zvel_agree_meanrun_ltshare_gate"
    "（+0.0301@30s t +5.88 边缘 1h）。去重砍 2：touchconc fade 150s 双门控被 ofi_agree "
    "门控吞（touchconc fade 载体 R17 已被 ofi_agree 载体替换，门控跟随载体迁移）。",
    "R18D（agree_max 加深 + 负 ρ 跟进 + 王载体第三轴，14 specs）：13 过筛 / 4 入库（1 "
    "screen 死）。入库 4：wdi_zext_fade_dur_60s_w_ltshare_abs_x_volregime_abs（−0.1675@15s "
    "t −21.84——**watchlist 命中因子第三代升级**：ρ0.9674 替换 R17 watchlist 命中因子"
    "本身，volregime 第二腿）、five_one_odd_consensus_dur_volregime_w_agree_max_abs"
    "（+0.1679 t +21.55，ρ0.9891 弑父替换库内 volregime 单加权版——agree_max 定律第五"
    "载体复现）、wdi_fbi_zvel_agree_meanrun_ltns_gate_x_spreadz_abs（+0.0812 t +17.78 "
    "ret 1.40——门控形式扩展双条件）、ofi_fbi_zvel_agree_spell_w_ltns_abs_x_spreadz_abs"
    "（+0.0731 t +11.94 ret 1.41，ρ0.9987 高位带替换 w_spreadz 单条件版）。screen 死 1："
    "touchconc_ofi_agree_minus_fade_dur（is_dead——ofi_agree 减 fade 同源衰减系差值无"
    "残差）。去重砍 9：touchconc ofi_agree ltshare×ntrades 双透镜被 ltshare 单加权父本"
    "吞、王载体 w_ltshare×volregime / w_agree_max×volregime 3 兄弟被王本身与 ltns 版吞"
    "（王载体双加权已饱和）、odd_wdi agree_max×volregime 与自加权×volregime 2 兄弟被 "
    "odd_wdi 自加权父本吞（odd_wdi 自信念定律再现）、wdi_fade ltshare×ltns 被 ltshare "
    "父本 + volregime 版双杀、five_one_odd premiumlevel agree_max×spreadz 被 premiumlevel"
    "×spreadz 库因子吞、five_one_odd ltns×agree_max 被 tradeimb 库因子吞、touchconc "
    "ofi_agree×spreadz 被 ltshare×spreadz 版吞（ltshare 定律）。",
]

LESSONS = [
    "**门控形式是本轮最大赢家**：R18C 14 specs 入库 12（入库率 85.7% 创单家族纪录），"
    "7 个从未门控的载体首试全活——王载体 ltns/ltshare 双门激活（t +18.79/+18.03）、"
    "premiumlevel quad 首次门控（负号 t −18.51）、odd_wdi 三门全活、meanrun 双载体 "
    "ltshare 门、wdi_fade tradegap 门（60s 边缘）。门控（乘性零化）已从『单载体探针』"
    "变成『泛化增量』：任何有交互潜力的载体都能靠门控获得独立的过闸信号。**门控 vs "
    "双加权不对称定律固化**：本轮双加权 0 入库（王载体/odd_wdi/wdi_fbi 全灭），门控 "
    "12+3 入库。",
    "**regime 差值谱系『加权升级』丰收**：8 真替换中 4 个是 fade_minus_persist 家族的"
    "加权/窗口升级（touchconc 60s ltns 版 ρ0.9579、300s ltns 版 ρ0.8577 双替换 + 窗口"
    "替换 150s→300s ρ0.8614、wdi 60s ltshare 版 ρ0.9488）。touchconc 60s ltns 版 ret "
    "**1.75 创全项目新纪录**（OOS 大幅强于 IS）。边界定律补全：差值模板活面（fade vs "
    "persist）的加深方式是加权与窗口延展，**不是新对立对**——本轮两个新对立对探针全死"
    "（extreme vs quiet、ofi_agree vs fade，均 is_dead）。",
    "**watchlist 定向打击三代演化**：R17 首次命中（wdi_fade ltshare 版 ρ0.9468）→ "
    "本轮第二代门控变体 t −23.18 + 第三代 volregime 第二腿版 ρ0.9674 **替换掉第一代"
    "命中因子本身**——一个 watchlist 对两轮产出 3 个入库因子。wdi_fade ltshare_x_"
    "volregime 又与祖父 wdi_zext_fade_60s 挂 ρ0.820 watchlist（第四代种子）。**watchlist"
    " 已验证为替换因子的直接种子库**。",
    "**agree_max 弑父定律跨载体稳定但作用域有限**：five_one_odd volregime 载体 "
    "w_agree_max ρ0.9891 弑父（fifth-vote-swap 定律在第五个载体复现：odd 共识载体上 "
    "agree_max > 透镜）。对照：王载体 / odd_wdi 载体上 agree_max 双加权全灭（被单加权"
    "父本吞）——**agree_max 的弑父区间限定在 five_one_odd 共识载体**，其他载体的信念"
    "增量已被自加权/单加权吸收。",
    "**ltshare > ltns 定律继续扩张**：ofi_fbi spell 载体 ρ0.9803 替换 w_ofi 版、wdi "
    "regime 差值载体 ltns 版被 ltshare 版吞、touchconc 家族延续 ltshare。wdi_fbi "
    "meanrun 载体 ltshare 版加冕本轮冠军（t +30.28）。**成交流两透镜等级：ltshare 在"
    "几乎所有载体胜出**，ltns 仅存于负号 regime 差值载体（touchconc/wdi 60s 加权活）。",
    "**跨载体吞并成为去重主形态**：30 new-by-lib 事件创新高——regime 差值载体被 "
    "ofi_agree 载体吞、wdi_fade 被 odd_wdi 吞、touchconc fade 门控跟随载体迁移被 "
    "ofi_agree 门控吞。库密度升高后『载体同源 + 形式相同』越来越容易撞库：**新因子"
    "需要载体 × 形式 × 加权三重差异化才有生存空间**（本轮入库 25 个全部至少有一维"
    "全新：新门控形式 / 新窗口 / 新第二腿）。",
    "高位带替换与负对动态：ofi_fbi agree_spell ltns×spreadz ρ0.9987 替换 w_spreadz "
    "单条件版（0.85-0.999 带高 t 胜）。本轮**无负 ρ 真替换**（R15-R17 连续三轮纪录"
    "中断），但 watchlist 负对仍在产生（ntrades_gate 对 ρ−0.841、tradegap_gate 对 "
    "ρ−0.799）。ret>1 因子 6 个：regime 差值 ltns 版 ret 1.75/1.51 + 门控×spreadz "
    "ret 1.70/1.40/1.41 领衔。",
    "**R19 种子**：活面 = 门控形式补齐剩余载体组合（premiumlevel/touchconc 载体 "
    "ntrades/tradegap 门，注意撞库风险）、regime 差值谱系 ltshare 窗口系列（wdi 60s "
    "ltshare 版的 150s/300s 窗口）、watchlist ρ0.82-0.85 五对定向（oir_fbi volregime"
    "×300s ρ0.846、wdi_fade 第四代 ρ0.820、ofi_fbi spell ltshare×ofi ρ0.818、wdi_fbi "
    "ltshare×agree_max ρ0.812、ntrades_gate 负对 ρ−0.841）、冠军 wdi_fbi meanrun "
    "ltshare 版的门控/双条件扩展、volregime_gate 载体第二腿（odd_wdi 门控已活）。死向"
    "回避：新对立对差值探针、volregime 双加权（王/wdi_fbi/odd_wdi 载体全灭）、touchconc"
    " fade 载体门控（已整体被 ofi_agree 载体替换）、premiumlevel ltns 透镜、ofi 载体 "
    "ltns 加权。",
]


def main() -> None:
    with open(SRC, encoding="utf-8") as f:
        cand = json.load(f)
    b = cand["iter003_round18"]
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
    b2 = json.load(open(DST, encoding="utf-8"))["iter003_round18"]
    print("split:", b2["split"])
    print("criteria:", b2["gate"]["criteria"][:80], "...")
    print("lessons:", len(b2["lessons"]), "| death notes:", len(b2["death_map"]["notes"]))
    print("trigger:", b2["trigger"][:60], "...")
    print("pipeline_run:", b2["pipeline_run"][:60], "...")


if __name__ == "__main__":
    main()
