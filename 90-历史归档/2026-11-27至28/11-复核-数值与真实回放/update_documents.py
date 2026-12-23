"""Apply review corrections; archived originals are retained separately."""
from pathlib import Path
import ast
import json
import hashlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
report_link = '11-复核-数值与真实回放/复核报告与下一步-2026-11-27.md'

summary = '''> **最新独立复核（2026-11-27）**：已复算旧张量并完成 27 次新增 A100 正确性运行。真实回放通过数仍为 C 36/36、D 6/36，但跨度代码把 token 轴当 head 轴：修正后相关系数为 **0.987**，原“跨度 6 的失败样本”实际跨度 **158.4**。B/D 的整张 O、LSE 均为 **0/36 逐位相同**。跨度≈29 不是安全保证。新增三个真实因果选择中 C 全过，D 有两个 LSE 超限；显式最近舍入也未修复。下一步先做 **S/scale 精度补偿消融**，再扩模型和性能。共享 csrc 未改。详见[完整复核与推进报告](REPORT)。
'''.replace('REPORT', report_link)

readme = ROOT / 'README.md'
s = readme.read_text(encoding='utf-8')
start = s.index('> **最新复核结论**')
end = s.index('> 2026-11-27独立复核更新。')
s = s[:start] + summary + '\n' + s[end:]
s = s.replace('3. C/D逐行max在这些O反例上均0坏行，但V恒1不能证明一般片段映射正确；D的高行LSE仍存在误差。需要非恒定V、FP64参考和多块测试。',
'''3. C/D在常量V反例上均0坏行；后续非恒定V与真实回放已完成。C在旧36个非因果真实选择全部通过，D仅6个通过；新增因果样本仍见D的LSE超限。完整边界见最新复核。''')
a=s.index('> **修正协议复测（2026-11-27 晚，新增）**')
b=s.index('### 下一步', a)
s=s[:a]+'''修正协议的 `D/C=+4.2479%` 是旧 `rand、scale=1` 计时结果，不能与本轮 `scale=1/8` 正确性样本拼接为“真实层加速”。重建总体差异约−0.14%，等价性应对照预设±0.5%范围；不能由“区间跨0”或总体均值外推逐shape等价。交互比只作描述，不作因果贡献分解。

'''+s[b:]
a=s.index('### 下一步');b=s.index('\n---', a)
s=s[:a]+'''### 下一步

先在隔离源码副本中做 S/scale 精度补偿消融。候选通过固定正确性矩阵后，再测标准输入及真实QKV上的同源计时，并与可运行的FA2/SDPA比较。当前显式最近舍入只能部分减误差，不能作为修复交付。具体候选、误差界、停止条件及复现入口见[最新报告](11-复核-数值与真实回放/复核报告与下一步-2026-11-27.md) §7–8。
'''+s[b:]
readme.write_text(s,encoding='utf-8')

main=ROOT/'00-综合研判与研究路线-2026-11-27.md'
s=main.read_text(encoding='utf-8')
a=s.index('> **最新复核结论**');b=s.index('> 整理日期：',a)
s=s[:a]+summary+'\n'+s[b:]
a=s.index('#### 17.4.6 ')
s=s[:a]+'''#### 17.4.6 通用正确性、幅度扫描与归因：复核后的结论

旧通用矩阵的24个非T1输入经FP64独立重算：C 24/24、D 23/24，T5的D仍失败。原“B/D逐位相同、max不参与误差”错误：这24例仅T3的B/D完整O与LSE均相同。共享shift的独立反例成立，不代表一般输入下两种max方案数值等价。

幅度扫描的≈29只是有限样本插值交点，不是可用于派发的安全阈值；与max|logit|也不等价。旧T3由于内核逆序遍历KV，未触发running max上升；本轮反转两块位置后补测，六个变体均通过这个具体测试。

旧归因模型漏掉混合列比例、逆序分块及真实输入舍入路径。新A100探针显示该原始寄存器路径在测试数上与截断一致。按真实路径重建后，五个合成/真实样本的LSE误差相关均>0.9999，主要误差已被解释；“剩下只有exp2/rescale”撤回。FP16半ULP是舍入误差上界尺度，不是普遍正下界；改用逐元素round(FP64参考)作格式基准。

#### 17.4.7 真实层回放：输出结论保留，跨度索引与因果外推修正

旧36个非因果选择独立重算仍为A 8/36、B 6/36、C 36/36、D 6/36。旧回放在[S,H,D]上用q16[h]，误将token轴当head轴；L1W0G0最大跨度实际158.4205、max|logit|86.9651。修正后D的LSE最大误差与最大行跨度相关0.9871，与max|logit|相关0.9887。原“低跨度失败”和相关0.33/0.30撤回。288个head-window统计的另一路索引正确，但该比例不是全体行的比例。B/D完整O、LSE相等均为0/36。

这些输入来自FP32模型投影再转FP16，不是端到端FP16模型。旧非因果回放不等于真实因果部署；本轮已对三个选定真实输入补测因果内核，Ccausal全过，Dcausal有两个LSE超1e−2。

#### 17.4.8 本轮实际推进：因果与显式最近舍入

在独立的fwd_validation_audit_v2目录完成27次正确性运行，共享csrc未改。新增Ccausal、Dcausal、Drn、Dcausalrn四个二进制。L1W0G0/L2W0G2的Dcausal LSE误差分别为0.041116/0.080914；显式最近舍入后为0.024722/0.048588，仍失败。L2的O还从0.002996升到0.017756，说明最近舍入不是充分或单调改进。第三个真实选择L5W0G0的三种因果变体均通过。

完整数据、反转块测试、代码与哈希见[本轮报告](11-复核-数值与真实回放/复核报告与下一步-2026-11-27.md)。新输出/源码/日志已有本地压缩归档。没有新增性能计时，也没有下载第二个模型。

### 17.5 当前判断与下一步

1. 暂停固定tile局部R扫描；保留“精度约束下的非GEMM tensorization”作为可行性方向。已有误差机制证据和评测集合，尚未形成新的高性能方法。
2. 旧D/C≈4.25%是rand+scale=1的同族计时；不代表标准输入、真实QKV、因果内核或补偿方案的收益。C/A的3.3%也不是安全必须支付的理论成本。
3. 下一项先做scale残差补偿与S残差补偿的分离消融，固定逐行max与R，复用已知失败/通过输入。最近舍入单独不足以修复。逐项补偿的代数和停止条件见最新报告§7。
4. 候选先过固定矩阵与严格哈希/集合/逐head检查，再做同源真palindrome计时及FA2/SDPA比较；有可用候选后增加现代GQA+RoPE模型作为留出验证。不能靠再增加模型数量替代修复设计。
5. 不再把O=1且LSE有偏差称为“两套分母”的证据，不再用span29作安全界，不再用半ULP作误差地板或聚合统计相等作逐位证明。

完整依据见[复核报告与下一步](11-复核-数值与真实回放/复核报告与下一步-2026-11-27.md)。本轮修改前文档与脚本保存在该目录的preaudit_docs中。
'''
s=s.replace('（bootstrap 均跨 0）','（区间跨零不是等价性判据；±0.5%预设范围才是参照，B′/B高次数bootstrap上界略低于0）')
main.write_text(s,encoding='utf-8')

for filename in ['证据-通用正确性矩阵-2026-11-27.md','证据-真实层回放-2026-11-27.md']:
    p=ROOT/'08-实验执行'/filename
    old=p.read_text(encoding='utf-8')
    first,body=old.split('\n',1)
    notice='''

> **2026-11-27 独立复核更正：以下正文保留为历史执行记录，不应独立引用其解释。** 原始输出重算保留主要通过数；但“逐位相同”、跨度≈29安全界、FP16地板及旧归因的排除结论不成立。回放统计存在[S,H,D]索引错位：相关应为0.987而非0.33，L1W0G0跨度为158.4而非6。旧T3没有触发running max上升。本轮已补27次因果/最近舍入/反转块测试。**当前结论与全部更正见[复核报告](../11-复核-数值与真实回放/复核报告与下一步-2026-11-27.md)。** 原文件快照在该目录preaudit_docs。

## 历史执行正文（解释以最新复核为准）
'''
    p.write_text(first+notice+body,encoding='utf-8')

# Frozen originals remain in 08 and preaudit_docs. New versions correct indexing
# and refuse occupied output folders; they are templates, not newly executed runs.
for filename in ['real_layer_replay.py','replay_matrix.py']:
    s=(ROOT/'08-实验执行'/filename).read_text(encoding='utf-8')
    end=s.index('"""',3)+3
    s='"""Corrected replay template: FP32 projections cast to FP16; no certified span threshold.\nOriginal execution is frozen separately. Not rerun by this review.\n"""'+s[end:]
    s=s.replace('q16[h], k16[h]', 'q16[:, h, :], k16[:, h, :]')
    s=s.replace('import real_layer_replay as R','import real_layer_replay_v2 as R')
    # Preserve imports to the frozen harness while keeping new script HERE independent.
    s=s.replace('import validate as V', 'import sys\nfrom pathlib import Path\nHARNESS = Path(__file__).resolve().parent.parent / "08-实验执行"\nif not HARNESS.exists():\n    HARNESS = Path(__file__).resolve().parent.parent / "fwd_invariant"\nsys.path.insert(0, str(HARNESS))\nimport validate as V')
    s=s.replace('os.makedirs(a.outdir, exist_ok=True)', 'if os.path.exists(a.outdir) and os.listdir(a.outdir):\n        raise RuntimeError("Use a new, empty output directory; frozen evidence must not be overwritten")\n    os.makedirs(a.outdir, exist_ok=True)')
    name=filename.replace('.py','_v2.py')
    ast.parse(s)
    (HERE/name).write_text(s,encoding='utf-8')

manifest={}
for p in sorted(HERE.rglob('*')):
    if p.is_file() and p.name != 'MANIFEST.local.json':
        manifest[str(p.relative_to(HERE))]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
(HERE/'MANIFEST.local.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print('Updated documents; archived originals retained; corrected v2 templates syntax checked.')
