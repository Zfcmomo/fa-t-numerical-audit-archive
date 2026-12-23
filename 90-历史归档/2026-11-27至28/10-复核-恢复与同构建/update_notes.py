from pathlib import Path
import shutil
ROOT=Path(__file__).parent
STUDY=ROOT.parent
def edit(name,fn):
    p=STUDY/name;b=ROOT/'preaudit_docs'/name;b.parent.mkdir(parents=True,exist_ok=True)
    if not b.exists():shutil.copy2(p,b)
    s=p.read_text(encoding='utf8');p.write_text(fn(s),encoding='utf8')

def prefix(s,note):
    first,rest=s.split('\n',1)
    return first+'\n\n'+note+'\n'+rest

link='../10-复核-恢复与同构建/复核意见与下一步任务.md'
note=f'> **后续复核更正**：原始CSV确认D/C=+4.24787%，总体重建差异较小；但“安全几乎免费”和“O/LSE分母不一致已证实”均不成立。下一项优先非恒定V+FP64 O/LSE验证。见[复核意见]({link})。\n'
edit('08-实验执行/证据-四格修正协议-2026-11-27.md',lambda s:prefix(s,note).replace(
    '因此"安全语义几乎不花代价"只在 S≤4096 成立，长序列上是"无差异"。',
    '这只是D/A两因素合成结果；安全化成本应看D/B或C/A。不能由D/A称安全化免费，也不能无单shape区间称某段显著。'))
edit('08-实验执行/证据-同构建对照-2026-11-27.md',lambda s:prefix(s,note).replace(
    '**五个预注册预测全部命中，跨构建质疑关闭。**',
    '**按原2000次bootstrap和汇总判据，五项观察符合预期；这两个TU的总体构建差异较小。** 不应外推为所有输入/shape的等价；P2区间上界接近零且受bootstrap抽样影响。'))
edit('08-实验执行/远端源码恢复记录-2026-11-27.md',lambda s:prefix(s,
    '> **本次独立核对**：两个header当前SHA-256与原备份一致。`find -newermt`只能检查mtime，不能证明整个csrc未改；已有二进制不证明当前树可重新编译。详见[复核意见]('+link+')。\n').replace(
    '| 恢复后是否仍可编译 | 可：A/B 二进制', '| 旧二进制是否保留 | A/B 二进制'))
edit('09-独立复核-2026-11-27/执行者核对-我的验证与更正-2026-11-27.md',lambda s:prefix(s,note+
    '> O=1与LSE有偏差可由同一组近似权重同时产生，不能据此断言两个分母。BSSY双倍来自`WANT`列表重复，不是合理的口径差异；已修工具并保留历史副本。\n'))
edit('08-实验执行/count_sass_total.py',lambda s:s.replace('"UMOV", "UIADD3", "LDG", "STS", "LDS", "BAR", "BSSY"]','"UMOV", "UIADD3", "LDG", "STS", "LDS", "BAR"]'))
edit('09-独立复核-2026-11-27/复核报告-三轮推进纠错与下一步.md',lambda s:prefix(s,
    '> **后续更新**：已只读确认共享header恢复；新prime/omega数据确认D/C≈4.25%，总体构建差异受控。下一步仍是通用正确性。原SASS总数漏计无操作数指令，现C/C2总数修正为116456/119376，BSSY计数不变。见[后续复核](../10-复核-恢复与同构建/复核意见与下一步任务.md)。\n').replace('| 总静态指令 | 116165 | **119093** |','| 总静态指令 | 116456 | **119376** |'))
edit('08-实验执行/证据-结构变换-quadREDUX-2026-11-27.md',lambda s:s.replace('| 总静态指令 | 116165 | 119093 |','| 总静态指令 | 116456 | 119376 |'))
for name in ['README.md','00-综合研判与研究路线-2026-11-27.md']:
    edit(name,lambda s:prefix(s,
        '> **最新复核结论**：共享源码两个header已恢复。新prime/omega原始CSV确认D/C=+4.24787%，但D/A不能说明“安全免费”；O恒1而LSE偏差也不能证明分母不同。**下一项先做非恒定V+FP64 O/LSE正确性（含两块诊断），通过后再测标准输入性能。** 详细任务见[复核意见](10-复核-恢复与同构建/复核意见与下一步任务.md)。\n'))
print('Notes updated; historical copies preserved.')
