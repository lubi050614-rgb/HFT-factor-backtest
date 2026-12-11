"""Fill round-12 prose (trigger / pipeline_run / split / gate.criteria /
death_map.notes / lessons) into the server candidates.json downloaded copy.

Round 12 is the FIRST round under the tightened gate (2026-08-10 user
directive: OOS 5 -> 10 days, |IS/OOS mean IC| >= 0.03 floor).  The runner
process that archived the round had imported the OLD constants, so the
baked-in `split` and `gate.criteria` strings are corrected here too.
"""
import json

SRC = "scratch-r12-artifacts/candidates_server.json"
DST = "scratch-r12-artifacts/candidates_round12_final.json"

TRIGGER = (
    "iter-003 round-12：新 gate 首轮 + round-11 经验种子轮。四个方向："
    "R12A odd-man-out 异议层延伸（triple_odd_*_dur 信念加权、1-vs-3 共识占比 "
    "quad_one_odd_consensus_dur、逐层 resolution 时机、短窗对比），"
    "R12B touch 浓度高阶运动学 × agree 门（zaccel/zjerk × oir/ofi/wdi 同意门、"
    "zext 持续、zvel × fbi_veldiff），R12C fbi_lead 系 triple 的第四腿扩展"
    "（term-structure/accel/lead30 quads 以 touchconc 为第四腿、w_oir_abs 信念加权、"
    "extreme1p5 体制门），R12D duration 信念加权推广 + 交互面"
    "（mismatch/agree/odd duration × |z| 加权、range_pos × oir × touchzvel triple、"
    "dev_open × wdi agree）。注：本轮先在旧 gate 下跑完一遍（40 过筛/20 入库），"
    "用户当日下达 gate 收紧指令（OOS 5→10 天 + |IS/OOS mean IC| ≥ 0.03 地板），"
    "回退归档后按新 gate 重跑 screen→archive，panel 未重算。"
)

PIPELINE_RUN = (
    "66 交易日 20250701..20250930。重跑时 add/run 阶段 skip（56 specs 与 panel 在首跑已落地）；"
    "screen 按收紧 gate 重跑（train 55d / OOS 10d + 1d embargo，|IS/OOS mean IC| >= 0.03）："
    "39 过 / 17 死（is_dead 3、oos_collapse 8、panel_duplicate 2、retention_or_sign 4）。"
    "Gate 效应解剖：同 10 天 OOS split 下去掉 IC 地板为 40 过——地板精确剔除 1 个"
    "（odd_touchconc_dur_short_contrast：IS mean IC -0.0506 (t -15.6) → OOS -0.0272 (t -5.4)，"
    "即 t 显著但效应微小的病理格），另把 9/39 个过筛因子的 trailing horizon（|IC| < 0.03）"
    "从过筛集剥离。pooled Spearman 去重：39 pass_new × 278 库因子（272 rounds 1-11 入库 "
    "+ 6 eval-v2 复筛过因子），314,053 pooled rows，11,583 对，48 kill events "
    "= 31 new-vs-new + 17 替换记录（覆盖 5 个真替换 + 3 个已死因子再记录）。"
    "入库 19，库账本 278 → 297，累计替换 30，有效库 253 → 267。"
)

SPLIT = "train 55d / OOS 10d + 1d embargo, purged day-blocked walk-forward"

CRITERIA = (
    "RankIC-primary: per horizon IS+OOS Newey-West |t|>=2.0, retention>=0.5 "
    "same sign, |IS mean IC|>=0.03 and |OOS mean IC|>=0.03; "
    "panel |Spearman|<=0.85; pooled dedup |Spearman|<=0.85."
)

DEATH_NOTES = [
    "R12A（odd-man-out 延伸，14 specs）：5 过筛 / 2 入库。死因：odd_touchconc_resolved_dur、"
    "odd_ofi_resolved_dur（is_dead，resolution 时机无信号）；odd_oir_resolved_with_dur、"
    "odd_oir_resolved_against_dur、odd_iopv_quad_dur、odd_layer_migration_dur（oos_collapse）；"
    "triple_odd_oir_dur_w_odd_abs（panel duplicate vs microprice_dev ρ 0.851）；"
    "odd_oir_dur_short_contrast、odd_touchconc_dur_short_contrast（retention/sign，短窗对比衰减；"
    "后者 OOS mean IC -0.0272 未达 0.03 地板，是本轮唯一被地板整因子剔除者）。"
    "去重再砍 3：odd_touchconc_quad_dur、triple_odd_touchconc_dur_w_agree_max_abs、"
    "triple_odd_touchconc_dur_w_odd_ext（均对库因子 triple_odd_touchconc_dur ρ 0.86-0.95，"
    "touchconc 异议层的加权/四腿变体被父因子吞并）。"
    "入库：quad_one_odd_consensus_dur、triple_odd_oir_dur_w_agree_max_abs。",
    "R12B（touch-conc 高阶运动学，14 specs）：12 过筛 / 6 入库。screen 死 2："
    "touch_conc_zvel_x_zaccel_div、touch_conc_zaccel_x_fbi_veldiff_agree（oos_collapse）。"
    "去重砍 6：zjerk × oir/ofi agree 两个均过 gate 但被各自 zaccel 父因子吞并（ρ 0.89/0.88，"
    "jerk 的残余信号完全含于加速度）；touch_conc_zaccel_x_oir_agree 被 wdi 版替换（ρ 0.90，"
    "wdi 门更强）；touch_conc_zext_x_wdi_agree 对 zext_x_oir_agree ρ 0.98；"
    "touchconc_zext_oir_agree_dur 对 zext_persist_dur ρ 0.9999 近克隆；"
    "touchconc_zaccel_oir_ofi_agree_dur 对 ofi 版 ρ 0.89。"
    "入库：touch_conc_zaccel_x_wdi_agree、touchconc_zext_persist_dur、"
    "touch_conc_zaccel_x_ofi_agree、touchconc_zaccel_ofi_agree_dur、"
    "touch_conc_zaccel_x_zext_oir_agree、touch_conc_zvel_x_fbi_veldiff_agree。",
    "R12C（fbi_lead quad 扩展，14 specs）：12 过筛 / 5 入库。screen 死 2："
    "extreme1p5 体制门两个（fbi_lead quad × oir_extreme1p5、term-structure quad × oir_extreme1p5，"
    "均 retention/sign 死——已多层门控的 base 上再叠体制门是冗余）。"
    "去重砍 7：lead30 quad 对其 w_oir_abs 版 ρ 0.9999 近克隆（加权版 t 更强胜出）；"
    "term-structure triple 的两个加权版互杀（ρ 0.9992）且均被 touchconc quad 吞并"
    "（ρ 0.96-0.97）；两个 wdi 第四腿 quad 被库 triple 与 touchconc quad 压制"
    "（ρ 0.92-0.95，wdi 第四腿死）；fbi_lead_x_oir_x_ofi_x_touchconc_quad_w_oir_abs "
    "对 R11 冠军 quad ρ 0.9999 近克隆（库优先，未强 20%）。"
    "入库：fbi_lead_accel_x_oir_x_ofi_x_touchconc_quad（本轮 t 冠军 42.0）、"
    "fbi_lead30_x_oir_x_ofi_x_touchconc_quad_w_oir_abs、"
    "fbi_lead_term_structure_x_oir_x_ofi_x_touchconc_quad、"
    "fbi_lead_x_oir_x_ofi_x_touchconc_zaccel_quad、fbi_lead30_x_oir_x_ofi_x_touchconc_zaccel_quad。",
    "R12D（duration 信念加权 + 交互面，14 specs）：10 过筛 / 6 入库。screen 死 4："
    "range_pos_accel_x_ofi15z_agree_15s（is_dead）；range_pos_vel_x_ofi15z_agree_15s、"
    "dev_open_x_range_pos_zvel_div_15s（oos_collapse）；triple_odd_oir_dur_w_oir_abs"
    "（panel duplicate vs microprice_dev ρ 0.851）。"
    "去重砍 4：touchconc_ofi_mismatch_dur_w_touchzvel_abs 被 "
    "triple_odd_touchconc_dur_w_touchzvel_abs 吞并（ρ 0.97）、"
    "touchconc_ofi_mismatch_dur_w_ofi15_abs 被两者夹杀（ρ 0.86-0.87）、"
    "triple_disagree_dur_w_maxz_abs 被 touchconc_oir_ofi_agree_dur_w_oir_abs 吞并（ρ 0.87）、"
    "range_pos_vel_oir_agree_w_oir_abs_15s 对库因子 range_pos_vel_oir_agree_15s "
    "ρ 0.9999 近克隆（加权不增信息）。"
    "入库：touchconc_oir_ofi_agree_dur_w_oir_abs、triple_odd_touchconc_dur_w_touchzvel_abs、"
    "range_pos_vel_x_oir_x_touchzvel_triple_15s（retention 1.25）、"
    "dev_open_vel_x_wdiz_agree_15s（retention 1.38）、oir_ofi_agree_dur_w_ofi15_abs、"
    "dev_open_zaccel_x_ofi15z_agree_15s。",
]

LESSONS = [
    "新 GATE 首轮实测：量化温和、质变精准。同 10 天 OOS split 下去掉 IC 地板为 40 过，"
    "加上地板 39 过——地板精确剔除 odd_touchconc_dur_short_contrast"
    "（IS mean IC −0.0506 (t −15.6) → OOS −0.0272 (t −5.4)：t 显著但效应微小，"
    "正是 gate 设计要杀的病理格），并把 9/39 个过筛因子的 trailing horizon"
    "（|IC| < 0.03）从过筛集剥离（如 triple_odd_touchconc_dur_w_odd_ext 5h→3h）。"
    "净入库 20（旧 gate 首跑）→ 19（新 gate）。本批以高 IC 的 agree/duration 家族为主"
    "（19 个入库因子 |OOS mean IC| 全部 ≥ 0.047），地板主要咬在 horizon 边缘；"
    "其结构性作用（阻止门控/极端类因子靠 n 小的低 IC 高 t 日过筛）体现在后续轮次。"
    "旧 gate 首跑 40 过/20 入库与新 gate 39 过/19 入库的差异不大，恰说明本轮候选强度真实，"
    "不是 gate 松紧的产物。",
    "R12C FBI_LEAD 系 QUAD 确认攀爬继续并再次替换式消费父代："
    "fbi_lead_accel_x_oir_x_ofi_x_touchconc_quad（OOS t 42.0 本轮最强、30s +0.1109）"
    "替换其 accel triple；term-structure quad（t 25.7、15s +0.1501）与 lead30 "
    "quad_w_oir_abs（t 32.1）同样替换 R11 triple。touchconc 第四腿是 R10 以来连续第三轮"
    "替换式升级（R10 triple → R11 加权 → R12 quad）。extreme1p5 体制门变体在 quad base 上"
    "全死于 retention（2/2）——R6 在 z-accel base 上存活的 1.5sig 门，在已多层门控的 "
    "base 上变冗余：门控叠加边际递减，quad 之后不应再叠离散体制门。",
    "R12A ODD-MAN-OUT：共识聚合活、逐层 resolution 时机死。quad_one_odd_consensus_dur"
    "（1-vs-3 干净异议态的时间占比、按共识三层方向定号；15s +0.1147、t 23.7）与 "
    "triple_odd_oir_dur_w_agree_max_abs（15s +0.2003，本轮最高 OOS IC）入库；"
    "但 6 个 odd_*_resolved/migration/iopv-quad 变体全死（4 oos_collapse + 2 is_dead）——"
    "「异议层何时让步」对异议占比本身无可交易增量。两个信念加权变体 panel 重复 "
    "microprice_dev（ρ 0.851）：odd-oir 加权 duration 触及该代理的边界。"
    "此方向在 resolution 轴饱和，剩余活面 = 共识聚合 + 极端信念加权。",
    "R12B TOUCH-CONC 高阶运动学：加速度活且拿到第三透镜，jerk 被加速度吞并。"
    "touch_conc_zaccel_x_wdi_agree（15s +0.1873、t 28.8、3 horizons）——wdi"
    "（5 层深度加权失衡）作为独立于 oir/ofi 的第三 book 透镜确认 touch 浓度加速度；"
    "zaccel_x_ofi_agree、zaccel_ofi_agree_dur、zext_persist_dur（+0.1851）、"
    "zaccel_x_zext_oir_agree 亦入库。zjerk × oir/ofi agree 两个变体过了 gate 但被各自 "
    "zaccel 父因子吞并（ρ 0.89/0.88）：jerk 残余信号完全含于加速度——R7「jerk 分裂」"
    "定律在 touch-conc 基上复现。除法/速度差形式（zvel_x_zaccel_div、zaccel_x_fbi_veldiff）"
    "oos_collapse：touch-conc 家族乘法活、除法死。",
    "R12D DURATION 信念加权持续产出并消费旧代冠军：本轮 5 个真替换 = R11 三个 fbi_lead "
    "triple（term-structure/accel/lead30-touchconc-ofi）+ R8 touch_conc_asym_zvel_15s "
    "+ R2 ofi_15s_z_120s；新 duration-conviction 因子对 3 个已死旧冠军"
    "（oir_vel_accel_div、oir_vel_jerk_div、touchconc_ofi_mismatch_dur）也保持 ρ 0.88-0.92"
    "压制——duration 份额是比瞬时导数严格更强的载体。两个 retention > 1 值得记录："
    "range_pos_vel_x_oir_x_touchzvel_triple_15s（retention 1.25）与 "
    "dev_open_vel_x_wdiz_agree_15s（retention 1.38、4 horizons），OOS 块强于 IS，"
    "10 天 OOS 块下这类因子更可信。ofi15z-agree × range_pos 方向死"
    "（1 is_dead + 1 oos_collapse），dev_open × range_pos 除法死。",
    "去重账本：48 kill events = 31 new-vs-new + 17 替换记录；真替换 5 个（连续第五轮 ≥5），"
    "另 5 条替换记录打在 3 个已死因子身上（账本不重复剥夺）。库账本 278 → 297"
    "（含 6 个 eval-v2 复筛因子，不含 2 个 iter-001 顶层 admitted），累计替换 30，"
    "有效库 253 → 267。替换链即项目演化图：R2 ofi z → R6/7 速度/jerk 除法冠军 → "
    "R8 touch-conc 速度 → R10/R11 triple 家族，每代冠军被下一代确认/加权升级形态消费。"
    "watchlist 10 对 ρ 0.78-0.85 清一色「加权 duration vs 未加权父代」"
    "（如 triple_odd_touchconc_dur_w_touchzvel_abs × 父 0.848、"
    "touchconc_oir_ofi_agree_dur_w_oir_abs × 父 0.841）——信念加权的边际信息正逼近去重边界，"
    "下轮加权变体预期更多落 watchlist 而非入库。",
    "下轮种子：活面 = fbi_lead quad 第四腿继续变体（touchconc 仍有收益，wdi 第四腿已死勿再）、"
    "touch-conc zaccel × 新第三透镜（wdi 是本轮赢家透镜；候选 fbi/premium/range_pos 门）、"
    "duration 信念加权移植到尚未加权 base、共识聚合扩展（2-vs-2 分裂占比、加权共识、"
    "跨窗共识）。死向回避：odd 层 resolution 时机、jerk（三阶导）、touch-conc 除法形式、"
    "已门控 base 上再叠 extreme1p5/3sig 体制门、ofi15z-agree × range_pos、"
    "wdi 作为 fbi_lead 第四腿。",
]


def main() -> None:
    with open(SRC, encoding="utf-8") as f:
        cand = json.load(f)
    b = cand["iter003_round12"]
    b["trigger"] = TRIGGER
    b["pipeline_run"] = PIPELINE_RUN
    b["split"] = SPLIT
    b["gate"]["criteria"] = CRITERIA
    b["death_map"]["notes"] = DEATH_NOTES
    b["lessons"] = LESSONS
    with open(DST, "w", encoding="utf-8") as f:
        json.dump(cand, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("wrote", DST)
    # sanity echo
    b2 = json.load(open(DST, encoding="utf-8"))["iter003_round12"]
    print("split:", b2["split"])
    print("criteria:", b2["gate"]["criteria"][:80], "...")
    print("lessons:", len(b2["lessons"]), "| death notes:", len(b2["death_map"]["notes"]))


if __name__ == "__main__":
    main()
