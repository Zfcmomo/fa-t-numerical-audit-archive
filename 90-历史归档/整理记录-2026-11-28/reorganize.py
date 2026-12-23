"""One-time reversible reorganisation; original files are retained byte-for-byte."""
from pathlib import Path
import hashlib,json,os,re,shutil

ROOT=Path(__file__).resolve().parents[2]
ARCHIVE_REL=Path('90-历史归档/2026-11-27至28')
ARCHIVE=ROOT/ARCHIVE_REL
LOG=Path(__file__).resolve().parent
KEEP={'16-稿件','18-证据固定与账本'}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def checked(path):
 p=path.resolve()
 if not p.is_relative_to(ROOT.resolve()) or p==ROOT.resolve():
  raise ValueError(f'Unsafe target outside project: {p}')
 return p
def write(path,text):
 checked(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')

if ARCHIVE.exists():raise SystemExit('Archive target exists; refusing to repeat or overwrite.')
original=[p for p in ROOT.iterdir() if p.name!='90-历史归档']
manifest={}
for top in original:
 for p in ([top] if top.is_file() else top.rglob('*')):
  if p.is_symlink():raise SystemExit(f'Refuse symlink: {p}')
  if p.is_file():manifest[str(p.relative_to(ROOT))]={'sha256':sha(p),'bytes':p.stat().st_size}
write(LOG/'before_manifest.json',json.dumps({'files':manifest},ensure_ascii=False,indent=2))

ARCHIVE.mkdir(parents=True)
actions=[]
for top in original:
 dest=ARCHIVE/top.name;checked(top);checked(dest)
 if top.name in KEEP or top.name=='README.md':
  if top.is_dir():shutil.copytree(top,dest)
  else:shutil.copy2(top,dest)
  actions.append({'action':'snapshot-copy','old':top.name,'archive':str(dest.relative_to(ROOT))})
 else:
  shutil.move(str(top),str(dest))
  actions.append({'action':'move','old':top.name,'archive':str(dest.relative_to(ROOT))})

# Validate the full historical projection before changing live entry points.
for rel,meta in manifest.items():
 p=ARCHIVE/rel
 if not p.is_file() or sha(p)!=meta['sha256']:raise RuntimeError(f'Snapshot mismatch: {rel}')

# The original 17 was moved into the historical tree. Create a clean live hub.
(ROOT/'17-论文定位与研究路线').mkdir()

def remap_links(text,base):
 def replacement(match):
  target=match.group(1)
  if target.startswith(('http:','https:','mailto:','#')):return match.group(0)
  inner=target.strip('<>');frag=''
  if '#' in inner:inner,frag=inner.split('#',1);frag='#'+frag
  old=(base/inner).resolve()
  if old.is_relative_to(ROOT.resolve()):
   rel=old.relative_to(ROOT)
   # All old 17 documents are now historical; 16 and 18 remain active.
   if rel.parts and (rel.parts[0] not in {'16-稿件','18-证据固定与账本','90-历史归档'}):
    new=ARCHIVE/rel
    if new.exists():
     value=os.path.relpath(new,base).replace('\\','/')+frag
     return ']('+value+')'
  return match.group(0)
 return re.sub(r'\]\(([^)]+)\)',replacement,text)

draft=ROOT/'16-稿件/数值审计与性能边界-初稿-2026-11-28.md'
text=remap_links(draft.read_text(encoding='utf-8'),draft.parent)
first,rest=text.split('\n',1)
text=first+'\n\n> **阅读状态（目录整理 2026-11-28）**：本文件是保留的工作初稿，含待修订结论，不能作为当前研究裁决。当前状态与下一步统一见[研究总览](../17-论文定位与研究路线/研究总览.md)。本次只调整入口和来源链接，未重写正文或实验数字。\n'+rest
write(draft,text)

ledgerdir=ROOT/'18-证据固定与账本'
builder=ledgerdir/'build_ledger.py'
text=builder.read_text(encoding='utf-8')
old='ROOT = Path(__file__).resolve().parents[1]'
assert text.count(old)==1
text=text.replace(old,'PROJECT_ROOT = Path(__file__).resolve().parents[1]\nROOT = PROJECT_ROOT / "90-历史归档" / "2026-11-27至28"',1)
# Ledger source_file remains relative to the historical source root, keeping
# all entry values and source hashes stable. Only the interpretation is explicit.
text=text.replace('"generated_by": "build_ledger.py",','"generated_by": "build_ledger.py",\n        "source_root": "90-历史归档/2026-11-27至28",',1)
write(builder,text)
data=ledgerdir/'数据账本.json';payload=json.loads(data.read_text(encoding='utf-8'))
payload['source_root']=ARCHIVE_REL.as_posix()
payload['layout_note']='source_file and sources.path are relative to source_root; entry values and source hashes unchanged by directory reorganisation.'
write(data,json.dumps(payload,ensure_ascii=False,indent=2))
table=ledgerdir/'数据账本.md'
text=table.read_text(encoding='utf-8');first,rest=text.split('\n',1)
write(table,first+'\n\n> 来源根目录已固定为 `90-历史归档/2026-11-27至28/`。表中旧目录号均相对此根解析。目录整理未改变条目数值或来源文件哈希；本表含尚待复核的历史结论，校验通过不等于结论已获独立确认。\n'+rest)
record=ledgerdir/'证据固定记录-2026-11-28.md'
write(record,remap_links(record.read_text(encoding='utf-8'),record.parent))
checker=ledgerdir/'check_manuscript.py';text=checker.read_text(encoding='utf-8')
text=text.replace('ROOT = HERE.parent','ROOT = HERE.parent\nHISTORY_ROOT = ROOT / "90-历史归档" / "2026-11-27至28"',1)
start=text.index('    extra = [ROOT / "README.md"');end=text.index('\n    for doc in extra:',start)
part=text[start:end]
part=part.replace('ROOT / "','HISTORY_ROOT / "').replace('HISTORY_ROOT / "README.md"','ROOT / "README.md"')
text=text[:start]+part+text[end:]
write(checker,text)

write(ROOT/'README.md', '''# FA-T 数值与性能研究

日常只看以下三个入口，不再按执行轮次追读文件夹。

- [研究总览](17-论文定位与研究路线/研究总览.md)：当前结论、研究阶段与边界。
- [下一步](17-论文定位与研究路线/下一步.md)：S2 的待核查项与开工条件。
- [证据索引](17-论文定位与研究路线/证据索引.md)：按问题查原始材料。

[工作初稿](16-稿件/数值审计与性能边界-初稿-2026-11-28.md) · [数据账本及检查](18-证据固定与账本/README.md) · [历史归档说明](90-历史归档/README.md)

2026-11-28 已将逐轮目录归入历史归档。原始文件完整保留；旧综合路线不再是日常入口。目录迁移没有执行 GPU 实验，也没有采纳新的实验结论。
''')

write(ROOT/'17-论文定位与研究路线/研究总览.md', '''# 研究总览

更新：2026-11-28。这是唯一的日常结论入口；逐轮报告是证据和历史，不互相覆盖为“最新总览”。

## 当前阶段

已经形成有价值的数值审计、补偿原型和有限工作点的性能证据。尚未形成可推广的新方法贡献；不处于“只差扩写论文”的阶段。当前目标是找到一个在固定 O+LSE 契约下、相对逐行 FP32/SIMT 基线 C 减少完整执行代价的明确变换。

**已停止**：固定 R 邻域继续搜索、给 C/D/Dc1 包复杂选择器、网格 max 加整体 LSE 温度缩放候选。**未关闭**：S/scale 表示研究；不能用一个候选失败或相同峰值关闭整个方向。

## 能沿用的结果

| 结果 | 证据边界 |
|---|---|
| 共享 16 行 shift 可造成严重错误，包含有限 LSE 下的 O=0 | 特定反例和已测真实输入；head0/head1 各 960 坏行，不能写四个 head 都坏 |
| 逐行 max 修复这些共享 shift 失效；混合 TF32 仿射另有精度损失 | 两类机制分开；不是否定整个 FA-T 或所有硬件路径 |
| C 与 Dc1 在已审计的 36 个非因果、3 个因果真实条目均满足原 1e−2 契约 | 有限输入通过，不是一般正确性证明；Dc1 精度不等同于 C |
| 当前 Dc1 在所测因果 prefill 工作点慢于 C；非因果工作点可有小幅收益 | 形状、输入、版本及计时层限定；不称“mask 决定所有符号” |
| 峰值相同不代表数组相同；CPU 模型也不能替代完整内核验证 | 旧“exact-S 地板”“只剩 P/累加”已撤回 |
| 1e−2 是沿用的工程预算，O-only 与 O+LSE 必须按调用方需求区分 | 删除 LSE 检查不是算法加速，LSE 的消费者需明确 |

## 最新状态：26 号材料与 S2

最新执行者提出 S2：量化前先做 `x=λ(s−m)`，再用一次 TF32 MMA 缩放，尝试省去 Dc1 的第二次 MMA。**目前只有简化 CPU 预测，未构建 S2 内核；本次整理未对它作完整独立复核。**

需继续核查：模型使用最终行 max、完整内核却在线更新；SIMT/MMA 列映射与逆序分块；实际 FP32/FMA 的 λ 和偏移构造；完整 O/LSE 误差及候选对 C 的成本。不能把“预测过门”写成已达标或已更快。

最新 E 的输出/算子证据、短序列计时和预算分析有信息量，但“逐位输出确定后端”“小 S 时间就是可相减宿主地板”“B≥4 必然 GPU-bound”“99.3% 归因”等仍需按证据条件审核。当前不使用这些新解释推导普适的 kernel 优势。

## 面向论文的判断

主论文需要一个有新意且能推广的误差控制/表示变换，或一般性的可靠性分析方法。现有高低位补偿、已知下溢现象与有限计时不能单独当主贡献。后续验证围绕一个候选进行，不靠追加模型、反复校对表格或累积文件夹充当进展。

[下一步与开工条件](下一步.md) · [按问题查证据](证据索引.md) · [历史阶段判断全文](../90-历史归档/2026-11-27至28/17-论文定位与研究路线/研究阶段判断与高水平论文路线-2026-11-28.md)
''')

write(ROOT/'17-论文定位与研究路线/下一步.md', '''# 下一步：先核查 S2，再决定是否做一个原型

更新：2026-11-28。目录整理已完成；尚未实现 S2，也没有启动新的 GPU 工作。旧轮次文件不再各自维护“下一步”。

## 1. 先补最短的一段证据

只核查 S2，不再继续一般性的 R 扫描或宿主计时扫描。

- 将最终 max 模型改为与内核一致的逆序分块、在线 max/rescale、实际混合列布局和 FP32/FMA 顺序。
- 明确 `λ`、`−λm` 的存储与舍入；`c_hat·λ=c` 是实数公式，不能当作浮点逐位恒等。最大元素在 FMA 后也未必严格为零。
- 保留零输入、常量平移、后块 max 上升、量化边界的正负控制；同时报告完整 O、自然对数 LSE、逐 batch/head relL2 及数组残差，不能只看四格 LSE 峰值。
- 先写明要省的是哪项执行成本。每元素一次 FMA加一次 MMA是否优于 C 的仿射，不能由“指令数更少”或“scale 步占40%”直接推出。

## 2. 原型的进入条件

CPU 预测在同一误差定义下可复算、能解释与已有 D/Dc1 的偏差，并在上述控制与固定四格上达标后，才考虑一个隔离原型。候选首先必须满足原 O+LSE 契约；新的 1e−3 应明示为设计余量，不能冒充所有历史实验都使用的门。

性能主比较仍是 **S2 对 C**。只比慢于 C 的 Dc1 快 1.5%，即使成立也不代表本项目目标成功。可以把 S2 对 Dc1 作为补偿成本消融，并明确是否还慢于 C。

届时固定同一输入、正确返回语义和计时层，保留 C/Dc1/S2；E 的派发和接口成本另列。只做这一个原型，不顺带改 R、tile 或加入新模型。未通过则停止该候选，保留审计结论，不宣称整个表示方向不可能。

## 3. 当前暂缓

- 不因 S2 尚未验证而开 P/Kahan 项目。
- 不用短序列时间相减估计纯 kernel 时长。
- 不扩论文正文；初稿仍是材料库。
- 不维护第二份综合路线；新结论经核查后只更新[研究总览](研究总览.md)，执行材料放历史归档的新批次中。

最新待审核原件：[26 号预算与 S2 方案](../90-历史归档/2026-11-27至28/26-复核-后端身份与数值预算/数值预算与实现成本-2026-11-28.md)。
''')

write(ROOT/'17-论文定位与研究路线/证据索引.md', '''# 证据索引

按问题查材料，不必逐轮追读。下列目录均为历史原件，包含当时的错误和后续撤回；当前判断以[研究总览](研究总览.md)为准。

| 要查的问题 | 优先材料 |
|---|---|
| 原论文与领域背景 | [06 背景资料](../90-历史归档/2026-11-27至28/06-背景资料/) |
| 原始 R 扫描与工具 | [04 原始轮次](../90-历史归档/2026-11-27至28/04-证据-round1-六变体/) · [05 scan64](../90-历史归档/2026-11-27至28/05-证据-scan64-局部扫描/) · [03 工具](../90-历史归档/2026-11-27至28/03-工具/) |
| 反例、逐行 max、静态计数 | [08 执行材料](../90-历史归档/2026-11-27至28/08-实验执行/) · [09 独立复核](../90-历史归档/2026-11-27至28/09-独立复核-2026-11-27/) |
| 源码恢复与同构建对照 | [10 恢复与同构建](../90-历史归档/2026-11-27至28/10-复核-恢复与同构建/) |
| 真实回放、错轴、C0s 与 Dc1 | [11 数值与回放](../90-历史归档/2026-11-27至28/11-复核-数值与真实回放/) · [12 C0s](../90-历史归档/2026-11-27至28/12-复核-C0s与停止判断/) · [13 Dc1](../90-历史归档/2026-11-27至28/13-复核-Dc1计时与真实覆盖/) |
| 因果负结果及测量层限制 | [14 v5](../90-历史归档/2026-11-27至28/14-复核-v5因果结论/) · [15 测量层](../90-历史归档/2026-11-27至28/15-复核-测量层与收束/) |
| 论文定位、一次完整建议 | [原17 阶段判断](../90-历史归档/2026-11-27至28/17-论文定位与研究路线/研究阶段判断与高水平论文路线-2026-11-28.md) |
| 数据来源、稿件数字 | [活动账本](../18-证据固定与账本/README.md) · [19 账本复核](../90-历史归档/2026-11-27至28/19-复核-账本与机会筛查/) |
| Oracle、外部基线与契约 | [20 机会筛查](../90-历史归档/2026-11-27至28/20-机会筛查/) · [21 复核](../90-历史归档/2026-11-27至28/21-复核-机会筛查与契约/) |
| 温度校正失败、错误地板撤回 | [22 假设](../90-历史归档/2026-11-27至28/22-假设验证/) · [23 复核](../90-历史归档/2026-11-27至28/23-复核-温度校正与研究边界/) |
| 同层基线、解析控制与新 S2 提案 | [24 执行](../90-历史归档/2026-11-27至28/24-未开展清单/) · [25 复核](../90-历史归档/2026-11-27至28/25-复核-同层基线与解析检查/) · [26 待核查提案](../90-历史归档/2026-11-27至28/26-复核-后端身份与数值预算/) |
| 原始预登记 | [02 实验设计](../90-历史归档/2026-11-27至28/02-实验设计/) |

[历史归档总说明](../90-历史归档/README.md) · [活动稿件](../16-稿件/数值审计与性能边界-初稿-2026-11-28.md)
''')

write(ROOT/'18-证据固定与账本/README.md', '''# 数据账本

[可读账本](数据账本.md) · [结构化账本](数据账本.json) · [研究总览](../17-论文定位与研究路线/研究总览.md)

账本是引用与回归检查工具，既含原始记录也含汇总、文档转录和预测；条目存在、数字匹配不等于相关科学解释正确。26 号材料尚未完成独立核查。

目录整理后，所有历史来源以项目下 `90-历史归档/2026-11-27至28/` 为根。`source_file`、`sources.path` 保留原相对值，`source_root` 指明位置。数值、来源文件字节和来源哈希未改。

在项目根目录执行（使用有 Python 的环境）：

```powershell
python .\18-证据固定与账本\build_ledger.py --check
python .\18-证据固定与账本\check_manuscript.py
python .\18-证据固定与账本\check_manuscript.py --self-test
```

历史的整理前生成器、账本和稿件亦完整保存于归档；当前生成器只调整来源根目录，未重算或替换实验数值。需重生成时仍先审查来源与结论，不以自动检查替代独立复核。
''')
write(ROOT/'16-稿件/README.md', '''# 工作稿

[内部初稿](数值审计与性能边界-初稿-2026-11-28.md) 是历史材料整理稿，仍有待修订的表述，不是已可投稿的论文。

当前研究裁决见[研究总览](../17-论文定位与研究路线/研究总览.md)。目录整理只修来源链接，未扩写稿件。新方法与证据范围明确后再做一次整体重写，不在正文继续堆积逐轮更新。
''')
write(ROOT/'90-历史归档/README.md', '''# 历史归档

[2026-11-27 至 28 完整历史树](2026-11-27至28/) 保存整理前全部文件：01–26 号目录、旧综合路线、旧 README、当时稿件及账本。

归档保留原相对层级与文件字节，因此历史文档之间的相对链接保持原关系。材料内的过时结论、硬编码绝对路径和历史脚本均未改写，不能把它们当作当前推荐。旧项目绝对路径的映射为：在项目根之后加 `90-历史归档/2026-11-27至28/`。

日常入口：[研究总览](../17-论文定位与研究路线/研究总览.md)。

整理校验：[整理记录](整理记录-2026-11-28/整理记录.md) · [原始文件清单](整理记录-2026-11-28/before_manifest.json)。恢复时依据清单将原件复制回原相对位置；先保留活动文件，不直接覆盖。归档未压缩、未删除原始数据，远端没有改动。
''')
write(LOG/'整理记录.md', '''# 2026-11-28 目录整理

目的：把日常阅读收拢到17，保留所有逐轮证据。

- 根目录从26个阶段文件夹收拢为16稿件、17总览、18账本、90历史归档。
- 01–15、19–26及旧综合路线移入历史树；16–18整理前完整快照同样存入历史树。
- 原17内容完整移入历史树；活动17仅留三份短文档。
- 当前稿件仅改链接并加阅读状态；账本条目与来源哈希未改，生成器改为读取固定历史根。
- 目录整理没有GPU工作、没有远端写入，也没有审批或实现S2。

完整动作、字节数、SHA256见JSON清单。历史树每个原始文件已与整理前清单逐个比对。
''')
write(LOG/'actions.json',json.dumps({'archive_root':ARCHIVE_REL.as_posix(),'actions':actions,'historical_file_count':len(manifest)},ensure_ascii=False,indent=2))
print(f'Archived {len(manifest)} original files; live roots: 16,17,18,90. Ready for integrity and link checks.')
