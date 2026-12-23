"""Archive previous local prose before applying this review's scoped corrections."""
from pathlib import Path
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPORT = '15-复核-测量层与收束/复核结论与收尾建议-2026-11-28.md'
paths = [ROOT/'README.md', ROOT/'00-综合研判与研究路线-2026-11-27.md',
         ROOT/'08-实验执行/证据-因果负结果的测量层核查-2026-11-27.md']
notice = ('> **测量层复核（2026-11-28）**：本地运行器又只取回文第一侧；Graph 输出未被身份闸门直接验证，'
          '图回放也不等于纯 kernel 时间。新报 −2.670%/−2.271% 尚未独立复算（SSH 不通）。'
          '继续停止当前因果性能目标，但暂不采用“kernel 内慢 2.3%、API 另加 0.4pp”的归因。'
          f'见[本轮复核]({REPORT})。')

updates = {}
for path in paths:
    text = path.read_text(encoding='utf-8')
    if '**测量层复核（2026-11-28）**' in text:
        raise SystemExit('Already updated; refusing to overwrite original snapshots')
    if path.name == 'README.md':
        lines = text.splitlines()
        matches = [i for i,l in enumerate(lines) if l.startswith('12. **测量层核查已补完')]
        assert len(matches) == 1
        lines[matches[0]] = ('12. **测量层核查仍有待补证项**：执行者报告固定 L2W0/H12/causal 的 API −2.670%、Graph 回放 −2.271%。'
            '本地代码审查发现汇总只取每轮第一侧、Graph 身份验收缺失；不同流的差值不能拆成 API 开销。'
            f'新数字待原始数据复算，已核实的 v5 API 负结果仍支持收束。见[本轮复核]({REPORT})。')
        matches = [i for i,l in enumerate(lines) if l.startswith('以②为主收尾：')]
        assert len(matches) == 1
        lines[matches[0]] = ('以②为主收尾，不再扩模型、S 或 R。先冻结并复算新测量的 252 个原始值，修复回文汇总与身份链；'
            '写作可先使用已核实的数值审计和 v5 API 负结果。Graph 结果按“回放计时”单列，'
            '若坚持纯 kernel 归因再补固定 case 的同流预分配测量，不把它变成继续研究的前置条件。'
            f'具体边界见[本轮收尾建议]({REPORT})。')
        text = '\n'.join(lines)+'\n'
    elif path.name.startswith('00-'):
        lines = text.splitlines()
        matches = [i for i,l in enumerate(lines) if l.startswith('   **该项已完成（23:24–23:39）**')]
        assert len(matches) == 1
        lines[matches[0]] = ('   **测量已执行，证据尚未闭环（2026-11-28 复核）**：固定 L2W0/H12/causal，'
            '3 变体 × 2 层 × 3 块 × 7 轮 × 2 镜像。执行者报告 API −2.670%、Graph −2.271%，'
            '但汇总只取第一侧；Graph 身份闸门未直接验证回放输出，API/Graph 还采用不同流。'
            '新原始数据本轮因 SSH 超时未复算。暂撤“损失已定位 kernel 内、API 再加 0.4pp”，'
            f'维持停止当前目标的决定。见[测量层复核]({REPORT})。')
        text = '\n'.join(lines)+'\n'
        heading = '### 17.5 当前判断与下一步'
        assert text.count(heading) == 1
        text = text.replace(heading, '#### 17.4.14 测量层复核：停止决定与内部归因分开\n\n'
            '已核实的 v5 API 负结果支持停止当前实现的因果性能主线。新 Graph 回放实验暂按执行者报告保存；'
            '先补完整镜像统计、原始数据哈希链与回放输出验收，不能用单节点数量代替纯 kernel 时长，'
            '也不能把不同流下的 speedup 差当 API 开销分解。详见'
            f'[2026-11-28 复核]({REPORT})。\n\n'+heading)
    else:
        notice_local = notice.replace(f']({REPORT})', f'](../{REPORT})')
        first, rest = text.split('\n', 1)
        text = first+'\n\n'+notice_local+'\n'+rest
        updates[path] = text
        continue
    first, rest = text.split('\n', 1)
    updates[path] = first+'\n\n'+notice+'\n'+rest

before = {}
for path in paths:
    dest = HERE/'preaudit_docs'/path.relative_to(ROOT)
    if dest.exists(): raise SystemExit(f'Snapshot already exists: {dest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest)
    before[str(path.relative_to(ROOT))] = hashlib.sha256(dest.read_bytes()).hexdigest()
for path, content in updates.items():
    path.write_text(content, encoding='utf-8')
(HERE/'document_changes.json').write_text(json.dumps({'before_sha256':before,
    'after_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}},
    ensure_ascii=False,indent=2),encoding='utf-8')
print('Archived and updated three local documents; no experiment script changed.')
