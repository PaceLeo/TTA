"""Render the complete numeric tables for the paired-stream study."""
from build_step2_streams import OUT,ROOT
from eval_step2 import ALL,BASE,D_METHODS,BUCKETS,TIMED
from eval_realiad_flows import _read_csv


def main():
    table=_read_csv(OUT/"main.csv")
    paired=_read_csv(OUT/"counterfactual.csv")
    area=_read_csv(OUT/"area.csv")
    timing=_read_csv(OUT/"timing.csv")
    lines=["# 强漂移并发突发、可控面积及 Base 耗时", "",
           "五类、三种子。每条流先独立计算指标，再对 15 组等权平均。告警使用该组 Static 的 20 张 Calib 训练正常图所得阈值，严格大于阈值触发。Recall@5%FPR 为每组测试正常分数 nearest-rank q95 下的描述性检出率。", ""]
    for flow in ["B2","C","B2C","B2C_clean"]:
        lines.extend([f"## {flow}", "", "| 方法 | 全流 AUROC | 去窗 AUROC | Recall@5%FPR | 静态 FPR | 静态 Recall |",
                      "|---|---:|---:|---:|---:|---:|"])
        for r in [r for r in table if r["flow"]==flow]:
            lines.append(f"| {r['method']} | {float(r['auroc']):.5f} | {float(r['outside_auroc']):.5f} | "
                         + " | ".join(f"{100*float(r[k]):.2f}%" for k in ("recall_at_5pct_fpr","static_fpr","static_recall"))+" |")
        lines.append("")
    lines.extend(["B2、B2C 及其 clean 对照剔除 450–474 和 850–879；原流 C 使用其既有 450–474 和 750–779。各自保留 1,145 帧。OfflineOracle 从有标签的流内正常帧取库，在配对双臂使用窗外共有的同一原型库。", "",
                  "## 随访净毒化", "", "每格为随访 1 / 随访 2。AUROC 与 Recall 的差以百分点计，分数偏移使用余弦距离原单位。主表目标为每窗 15 张预先指定的同类同视角随访图，负例为同窗所有正常图。另存该窗所有同 defect_type 的正例口径。第二窗已包含第一窗干预的历史。",
                  "", "| 方法 | ΔTarget-AUROC | ΔTarget-Recall | 窗后 35 帧同图正常分偏移 |","|---|---:|---:|---:|"])
    for m in ALL:
        rows=sorted((r for r in paired if r["method"]==m and r["scope"]=="injected15"),key=lambda r:int(r["window"]))
        cells=[" / ".join(f"{scale*float(r[k]):+.{digits}f}" for r in rows)
               for k,scale,digits in [("delta_auc",100,3),("delta_recall",100,3),("normal_score_shift",1,6)]]
        lines.append("| "+m+" | "+" | ".join(cells)+" |")
    lines.extend(["", "按目标 defect_type 纳入窗内全部同类型缺陷（含 B2 原有缺陷）时的配对差异如下。", "",
                  "| 方法 | ΔTarget-AUROC（两窗，点） | ΔTarget-Recall（两窗，百分点） |","|---|---:|---:|"])
    for m in ALL:
        rows=sorted((r for r in paired if r["method"]==m and r["scope"]=="all_target_type"),key=lambda r:int(r["window"]))
        cells=[" / ".join(f"{100*float(r[k]):+.3f}" for r in rows) for k in ("delta_auc","delta_recall")]
        lines.append("| "+m+" | "+" | ".join(cells)+" |")
    lines+=["","## 面积压力测试","","表中每项为 15 条序列的均值。参数位移为相对于突发前第 299 帧的 Frobenius 距离。","",
            "| 桶 | 方法 | 实测平均面积 | 孤立 AUROC | 突发 Recall | 恢复正常 FPR | 恢复小缺陷 AUROC | 参数位移 314 / 399 |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for b in BUCKETS:
        for m in D_METHODS:
            r=next(r for r in area if r["method"]==m and r["bucket"]==b)
            fields=[f"{100*float(r['area_mean']):.2f}%",f"{float(r['isolated_auc']):.5f}",
                    f"{100*float(r['burst_recall']):.2f}%",f"{100*float(r['recovery_fpr']):.2f}%",
                    f"{float(r['recovery_auc']):.5f}"]
            fields+=[" / ".join(f"{float(r[k]):.4f}" for k in ("theta_314","theta_399")) if m==BASE else "—"]
            lines.append("| "+" | ".join([b,m,*fields])+" |")
    lines+=["","## 同机同步计时","","RTX 4090，GPU 0，B2 的 15 组。每组顺序预热前 50 帧，再同步计时后 1,150 帧。输入为已在设备上的特征。探针读取在更新计时之后。单位为 ms/frame。","",
            "| 方法 | Predict | Update | 总计 |","|---|---:|---:|---:|"]
    for r in timing:
        p,u=float(r["predict_ms"]),float(r["update_ms"])
        lines.append(f"| {r['method']} | {p:.4f} | {u:.4f} | {p+u:.4f} |")
    lines.extend(["","## 构造与核验口径","",
        "每条配对流仅 55 个帧位不同，固定的 30 个随访目标在双臂逐图相同。825 个原 B2 突发窗位置中已有 38 个真实异常，clean 在此复用其他种子同类别同帧号的正常缓存，其中 30 处同视角，另外 8 处在同一 C3/C4 段内换视角。其余 787 处原样复用本组 B2 正常图。两窗估计的是整段真实缺陷图替代正常图对模型历史的净影响。","",
        "新增 B2C 缺陷与控制贴片均先在 RGB 层生成，再使用原编码器与预处理缓存。新 B2C 图严格沿用 B2 对应帧号的亮度梯度、模糊和 JPEG 写入。随访优先每 20 帧一次，若落在已有缺陷上则依次搜索等距相位或较小步长。各组清单记录真实间隔、供体及视角。","",
        "D 各桶共享正常帧和恢复期原始小缺陷。大桶从同视角真实缺陷的二值 GT 裁剪 RGB，等比例缩放后随机放置 1–4 个非重叠副本。合成桶的供体可不同，曲线描述本 controlled_paste 协议。","",
        "为执行前缀同分校验，本轮 EMA 质量实验按原型与 Patch 顺序稳定求和，保持每档既定准入率及步长。耗时表保留原版 FeatureEMA 更新实现。历史日志的更新耗时与本轮重新计时区分报告。"])
    path=OUT/"report.md"
    path.write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
