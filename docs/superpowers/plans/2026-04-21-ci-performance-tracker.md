# CI Performance Tracker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 自动采集GitCode PR的CI执行耗时数据，对比相邻两次PR的性能差异，生成Markdown格式对比报告。

**Architecture:** 创建独立模块 `ci_analyzer.py`，使用SQLite存储数据，被 `scheduled_pr_creator.py` 调用。

**Tech Stack:** Python 3, SQLite, requests, beautifulsoup4, GitCode API

---

## File Structure

| 文件 | 职责 |
|------|------|
| `ci_analyzer.py` | CI数据采集、存储、对比、报告生成 |
| `ci_data.db` | SQLite数据库（运行时生成） |
| `scheduled_pr_creator.py` | 修改：集成CIAnalyzer调用 |
| `reports/` | 报告输出目录（运行时生成） |

---

### Task 1: 创建数据库模块

**Files:**
- Create: `ci_analyzer.py`

- [ ] **Step 1: 创建CIAnalyzer类骨架和数据库初始化**

```python
#!/usr/bin/env python3
"""
CI Analyzer - CI性能追踪模块
自动采集CI耗时数据，对比分析，生成报告
"""

import os
import sqlite3
import logging
from datetime import datetime
from typing import List, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

class CIAnalyzer:
    DB_PATH = "ci_data.db"
    
    def __init__(self, api_token: str, db_path: str = "ci_data.db"):
        self.api_token = api_token
        self.db_path = db_path
        self.api_base_url = "https://gitcode.com/api/v5"
        self.target_repo = "cann/ge"
        self._init_db()
    
    def _init_db(self):
        """初始化SQLite数据库"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS pr_records (
                pr_number INTEGER PRIMARY KEY,
                created_at TIMESTAMP,
                ci_links TEXT,
                status TEXT
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS ci_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pr_number INTEGER,
                ci_name TEXT,
                stage_name TEXT,
                duration_seconds REAL,
                fetch_time TIMESTAMP,
                FOREIGN KEY (pr_number) REFERENCES pr_records(pr_number)
            )
        """)
        
        conn.commit()
        conn.close()
        logger.info(f"数据库初始化完成: {self.db_path}")
```

- [ ] **Step 2: 验证数据库初始化**

运行测试脚本验证数据库创建：

```python
# 测试代码（临时）
if __name__ == "__main__":
    analyzer = CIAnalyzer("test_token")
    print("数据库初始化测试通过")
```

- [ ] **Step 3: 提交**

```bash
git add ci_analyzer.py
git commit -m "feat: add CIAnalyzer database initialization"
```

---

### Task 2: 实现CI链接获取

**Files:**
- Modify: `ci_analyzer.py`

- [ ] **Step 1: 添加获取PR评论的方法**

```python
import urllib.request
import urllib.error
import json
import re

def _get_pr_comments(self, pr_number: int) -> List[Dict]:
    """获取PR评论列表"""
    url = f"{self.api_base_url}/repos/{self.target_repo}/pulls/{pr_number}/comments"
    headers = {"Authorization": f"Bearer {self.api_token}"}
    
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as response:
            return json.loads(response.read().decode('utf-8'))
    except Exception as e:
        logger.error(f"获取PR评论失败: {e}")
        return []
```

- [ ] **Step 2: 添加解析CI链接的方法**

```python
def _extract_ci_links(self, comments: List[Dict]) -> List[Tuple[str, str]]:
    """从评论中提取CI链接"""
    ci_links = []
    pattern = r"pipelineRunId=([a-f0-9]+)"
    
    for comment in comments:
        body = comment.get('body', '')
        if '流水线任务触发成功' in body:
            matches = re.findall(pattern, body)
            for run_id in matches:
                ci_name = run_id
                ci_url = f"https://www.openlibing.com/apps/pipelineDetail?pipelineRunId={run_id}"
                ci_links.append((ci_name, ci_url))
    
    return ci_links
```

- [ ] **Step 3: 添加等待CI链接的方法**

```python
import time

def wait_for_ci_links(self, pr_number: int, max_wait_minutes: int = 30, interval: int = 60) -> List[Tuple[str, str]]:
    """等待CI链接出现"""
    max_wait_seconds = max_wait_minutes * 60
    waited = 0
    
    while waited < max_wait_seconds:
        comments = self._get_pr_comments(pr_number)
        ci_links = self._extract_ci_links(comments)
        
        if ci_links:
            logger.info(f"获取到CI链接: {len(ci_links)}个")
            return ci_links
        
        logger.info(f"等待CI链接... ({waited}/{max_wait_seconds}秒)")
        time.sleep(interval)
        waited += interval
    
    logger.warning(f"等待超时，未获取到CI链接")
    return []
```

- [ ] **Step 4: 验证CI链接获取**

```python
# 测试代码（临时）
if __name__ == "__main__":
    analyzer = CIAnalyzer("L34m7_U5_Nt6Ejm3ttFBxiwU")
    links = analyzer.wait_for_ci_links(2114, max_wait_minutes=1, interval=10)
    print(f"CI链接: {links}")
```

- [ ] **Step 5: 提交**

```bash
git add ci_analyzer.py
git commit -m "feat: add CI link fetching from PR comments"
```

---

### Task 3: 实现CI耗时数据解析

**Files:**
- Modify: `ci_analyzer.py`

**注意**: CI页面API接口地址待用户提供。

- [ ] **Step 1: 添加CI数据获取方法（预留API接口）**

```python
# 目标阶段列表
TARGET_STAGES = ["Image", "编译构建", "Smoke", "后处理阶段", "LLT", "lcov", "static-check"]

def _fetch_ci_data(self, ci_name: str, ci_url: str) -> Dict[str, float]:
    """获取CI耗时数据
    
    TODO: 需要用户提供CI页面真实API接口地址
    当前为占位实现，返回模拟数据
    """
    # 占位：模拟数据结构
    # 实际需要调用用户提供的API接口
    logger.warning(f"CI数据获取待实现，需要用户提供API接口: {ci_url}")
    
    # 模拟返回数据（待替换）
    mock_data = {}
    for stage in TARGET_STAGES:
        mock_data[stage] = 0.0  # 占位
    
    return mock_data
```

- [ ] **Step 2: 用户补充API接口后更新**

用户需要在浏览器F12 Network面板找到返回CI耗时数据的API接口，提供：
1. API URL格式（包含pipelineRunId等参数）
2. 返回JSON数据结构示例

更新 `_fetch_ci_data` 方法：

```python
def _fetch_ci_data(self, ci_name: str, ci_url: str) -> Dict[str, float]:
    """获取CI耗时数据"""
    # TODO: 根据用户提供的API接口实现
    # 示例格式：
    # api_url = f"https://www.openlibing.com/api/xxx?pipelineRunId={ci_name}"
    # response = requests.get(api_url)
    # data = response.json()
    # 解析各阶段耗时...
    
    pass  # 待补充
```

- [ ] **Step 3: 提交**

```bash
git add ci_analyzer.py
git commit -m "feat: add CI data fetching placeholder (awaiting API endpoint)"
```

---

### Task 4: 实现数据存储

**Files:**
- Modify: `ci_analyzer.py`

- [ ] **Step 1: 添加存储PR记录的方法**

```python
def _save_pr_record(self, pr_number: int, ci_links: List[Tuple[str, str]], status: str = "pending"):
    """存储PR记录"""
    conn = sqlite3.connect(self.db_path)
    cursor = conn.cursor()
    
    ci_links_json = json.dumps([link[0] for link in ci_links])
    
    cursor.execute("""
        INSERT OR REPLACE INTO pr_records 
        (pr_number, created_at, ci_links, status)
        VALUES (?, ?, ?, ?)
    """, (pr_number, datetime.now().isoformat(), ci_links_json, status))
    
    conn.commit()
    conn.close()
    logger.info(f"PR记录已存储: #{pr_number}")
```

- [ ] **Step 2: 添加存储CI指标的方法**

```python
def _save_ci_metrics(self, pr_number: int, ci_name: str, metrics: Dict[str, float]):
    """存储CI耗时指标"""
    conn = sqlite3.connect(self.db_path)
    cursor = conn.cursor()
    
    for stage_name, duration in metrics.items():
        if duration > 0:  # 只存储有效数据
            cursor.execute("""
                INSERT INTO ci_metrics
                (pr_number, ci_name, stage_name, duration_seconds, fetch_time)
                VALUES (?, ?, ?, ?, ?)
            """, (pr_number, ci_name, stage_name, duration, datetime.now().isoformat()))
    
    conn.commit()
    conn.close()
    logger.info(f"CI指标已存储: #{pr_number}, CI:{ci_name}, {len(metrics)}个阶段")
```

- [ ] **Step 3: 添加采集数据的主方法**

```python
def collect_ci_data(self, pr_number: int, ci_links: List[Tuple[str, str]]) -> bool:
    """采集CI数据"""
    self._save_pr_record(pr_number, ci_links, status="collecting")
    
    success = True
    for ci_name, ci_url in ci_links:
        metrics = self._fetch_ci_data(ci_name, ci_url)
        if metrics:
            self._save_ci_metrics(pr_number, ci_name, metrics)
        else:
            success = False
            logger.warning(f"CI数据采集失败: {ci_name}")
    
    status = "collected" if success else "partial"
    self._save_pr_record(pr_number, ci_links, status=status)
    
    return success
```

- [ ] **Step 4: 提交**

```bash
git add ci_analyzer.py
git commit -m "feat: add data storage methods"
```

---

### Task 5: 实现对比分析

**Files:**
- Modify: `ci_analyzer.py`

- [ ] **Step 1: 添加获取上一个PR的方法**

```python
def _get_last_pr_number(self, current_pr: int) -> Optional[int]:
    """获取上一个PR编号"""
    conn = sqlite3.connect(self.db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT pr_number FROM pr_records 
        WHERE pr_number < ? AND status = 'collected'
        ORDER BY pr_number DESC LIMIT 1
    """, (current_pr,))
    
    result = cursor.fetchone()
    conn.close()
    
    return result[0] if result else None
```

- [ ] **Step 2: 添加获取PR指标的方法**

```python
def _get_pr_metrics(self, pr_number: int) -> Dict[str, Dict[str, float]]:
    """获取PR的所有CI指标"""
    conn = sqlite3.connect(self.db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT ci_name, stage_name, duration_seconds 
        FROM ci_metrics WHERE pr_number = ?
    """, (pr_number,))
    
    metrics = {}
    for row in cursor.fetchall():
        ci_name, stage_name, duration = row
        if ci_name not in metrics:
            metrics[ci_name] = {}
        metrics[ci_name][stage_name] = duration
    
    conn.close()
    return metrics
```

- [ ] **Step 3: 添加对比方法**

```python
def compare_with_last_pr(self, pr_number: int) -> Optional[Dict]:
    """与上一个PR对比"""
    last_pr = self._get_last_pr_number(pr_number)
    
    if not last_pr:
        logger.info(f"无上一个PR数据，跳过对比")
        return None
    
    current_metrics = self._get_pr_metrics(pr_number)
    last_metrics = self._get_pr_metrics(last_pr)
    
    comparison = {
        "current_pr": pr_number,
        "last_pr": last_pr,
        "comparisons": []
    }
    
    for ci_name in current_metrics:
        if ci_name in last_metrics:
            for stage in current_metrics[ci_name]:
                if stage in last_metrics[ci_name]:
                    current_dur = current_metrics[ci_name][stage]
                    last_dur = last_metrics[ci_name][stage]
                    change = current_dur - last_dur
                    
                    comparison["comparisons"].append({
                        "ci_name": ci_name,
                        "stage": stage,
                        "current": current_dur,
                        "last": last_dur,
                        "change": change
                    })
    
    return comparison
```

- [ ] **Step 4: 提交**

```bash
git add ci_analyzer.py
git commit -m "feat: add comparison logic"
```

---

### Task 6: 实现报告生成

**Files:**
- Modify: `ci_analyzer.py`

- [ ] **Step 1: 添加报告生成方法**

```python
def generate_report(self, pr_number: int, comparison: Dict) -> str:
    """生成Markdown对比报告"""
    report_lines = [
        "# CI性能对比报告",
        "",
        f"## PR #{comparison['current_pr']} vs PR #{comparison['last_pr']}",
        "",
        f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        ""
    ]
    
    # 按CI分组
    ci_groups = {}
    for item in comparison["comparisons"]:
        ci_name = item["ci_name"]
        if ci_name not in ci_groups:
            ci_groups[ci_name] = []
        ci_groups[ci_name].append(item)
    
    for ci_name, items in ci_groups.items():
        report_lines.append(f"### CI-{ci_name[:8]}...")
        report_lines.append("")
        report_lines.append("| 阶段 | PR #{} | PR #{} | 变化 |".format(
            comparison['last_pr'], comparison['current_pr']))
        report_lines.append("|------|--------|--------|------|")
        
        for item in items:
            change_str = f"+{item['change']}s" if item['change'] > 0 else f"{item['change']}s"
            report_lines.append("| {} | {:.0f}s | {:.0f}s | {} |".format(
                item['stage'], item['last'], item['current'], change_str))
        
        report_lines.append("")
    
    # 添加总结
    report_lines.append("## 总结")
    report_lines.append("")
    
    increases = [item for item in comparison["comparisons"] if item['change'] > 0]
    decreases = [item for item in comparison["comparisons"] if item['change'] < 0]
    
    if increases:
        report_lines.append("**耗时增加的阶段**:")
        for item in increases:
            report_lines.append(f"- {item['stage']}: +{item['change']}s")
    
    if decreases:
        report_lines.append("**耗时减少的阶段**:")
        for item in decreases:
            report_lines.append(f"- {item['stage']}: {item['change']}s")
    
    return "\n".join(report_lines)
```

- [ ] **Step 2: 添加保存报告方法**

```python
def save_report(self, report_content: str, pr_number: int) -> str:
    """保存报告到文件"""
    reports_dir = "reports"
    os.makedirs(reports_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    filename = f"ci_compare_{pr_number}_{timestamp}.md"
    filepath = os.path.join(reports_dir, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    logger.info(f"报告已保存: {filepath}")
    return filepath
```

- [ ] **Step 3: 添加完整的分析流程方法**

```python
def analyze_and_report(self, pr_number: int) -> Optional[str]:
    """完整的分析流程"""
    comparison = self.compare_with_last_pr(pr_number)
    
    if not comparison:
        return None
    
    report = self.generate_report(pr_number, comparison)
    filepath = self.save_report(report, pr_number)
    
    return filepath
```

- [ ] **Step 4: 提交**

```bash
git add ci_analyzer.py
git commit -m "feat: add report generation"
```

---

### Task 7: 集成到scheduled_pr_creator.py

**Files:**
- Modify: `scheduled_pr_creator.py`

- [ ] **Step 1: 导入CIAnalyzer**

在文件开头添加导入：

```python
from ci_analyzer import CIAnalyzer
```

- [ ] **Step 2: 初始化CIAnalyzer**

在 `ScheduledPRCreator.__init__` 方法中添加：

```python
def __init__(self):
    self.running = True
    self.last_run_time = None
    self.api_token = os.environ.get('GITCODE_API_TOKEN')
    if not self.api_token:
        logger.error("GITCODE_API_TOKEN环境变量未设置！")
        sys.exit(1)
    
    # 新增：初始化CI分析器
    self.ci_analyzer = CIAnalyzer(self.api_token)
    
    signal.signal(signal.SIGINT, self.signal_handler)
    signal.signal(signal.SIGTERM, self.signal_handler)
```

- [ ] **Step 3: 在execute_task中调用CI分析**

在 `execute_task` 方法末尾添加：

```python
def execute_task(self):
    try:
        timestamp = self.get_timestamp()
        branch_name = f"{CONFIG['branch_prefix']}{timestamp}"
        
        logger.info("=" * 50)
        logger.info(f"开始执行定时任务: {timestamp}")
        logger.info("=" * 50)
        
        # ... 现有的创建PR流程 ...
        
        pr_number = self.create_pr(branch_name)
        if not pr_number:
            logger.error("创建PR失败，任务中止")
            return
        
        self.add_comment(pr_number)
        
        # 新增：等待并采集CI数据
        logger.info("等待CI执行...")
        ci_links = self.ci_analyzer.wait_for_ci_links(pr_number, max_wait_minutes=30)
        
        if ci_links:
            logger.info("采集CI耗时数据...")
            self.ci_analyzer.collect_ci_data(pr_number, ci_links)
            
            logger.info("生成对比报告...")
            report_path = self.ci_analyzer.analyze_and_report(pr_number)
            if report_path:
                logger.info(f"对比报告已生成: {report_path}")
        
        self.last_run_time = datetime.now()
        logger.info(f"任务执行完成！下次运行: {(self.last_run_time + timedelta(hours=2)).strftime('%Y-%m-%d %H:00:00')}")
        
    except Exception as e:
        logger.error(f"任务执行异常: {e}")
```

- [ ] **Step 4: 提交**

```bash
git add scheduled_pr_creator.py
git commit -m "feat: integrate CIAnalyzer into scheduled PR creator"
```

---

### Task 8: 补充CI API接口（用户提供后）

**Files:**
- Modify: `ci_analyzer.py`

- [ ] **Step 1: 用户提供API接口信息**

用户在浏览器F12 Network面板找到CI耗时数据的API接口后，提供：
1. API URL模板
2. 返回JSON数据结构示例

- [ ] **Step 2: 实现_fetch_ci_data方法**

根据用户提供的API实现：

```python
# 示例（根据实际API调整）
def _fetch_ci_data(self, ci_name: str, ci_url: str) -> Dict[str, float]:
    """获取CI耗时数据"""
    import requests
    
    # TODO: 替换为用户提供的真实API URL
    api_url = f"https://www.openlibing.com/api/xxx?pipelineRunId={ci_name}"
    
    try:
        response = requests.get(api_url, timeout=30)
        data = response.json()
        
        metrics = {}
        # TODO: 根据返回JSON结构解析各阶段耗时
        # 示例：
        # for task in data.get('tasks', []):
        #     stage_name = task.get('name')
        #     if stage_name in TARGET_STAGES:
        #         metrics[stage_name] = task.get('duration', 0)
        
        return metrics
    except Exception as e:
        logger.error(f"获取CI数据失败: {e}")
        return {}
```

- [ ] **Step 3: 测试验证**

```python
if __name__ == "__main__":
    analyzer = CIAnalyzer("L34m7_U5_Nt6Ejm3ttFBxiwU")
    metrics = analyzer._fetch_ci_data("4889d31dea454edb8339333b6a08712b", "test_url")
    print(f"CI耗时数据: {metrics}")
```

- [ ] **Step 4: 提交**

```bash
git add ci_analyzer.py
git commit -m "feat: implement CI data fetching with real API"
```

---

## Self-Review

1. **Spec coverage**: 
   - CI链接获取 ✓ Task 2
   - 耗时数据解析 ✓ Task 3 (待补充API)
   - 数据存储 ✓ Task 4
   - 对比分析 ✓ Task 5
   - 报告生成 ✓ Task 6
   - 集成到主脚本 ✓ Task 7

2. **Placeholder scan**: Task 3中 `_fetch_ci_data` 待用户提供API接口后补充

3. **Type consistency**: 方法签名和返回类型一致

---

**Plan complete.** 等待用户提供CI API接口信息后，补充Task 8并开始执行。