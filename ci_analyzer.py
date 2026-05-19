#!/usr/bin/env python3
"""
CI Analyzer - CI性能追踪模块
基于PR评论数据采集CI耗时，对比分析，生成报告
"""

import os
import sqlite3
import logging
import urllib.request
import urllib.error
import json
import re
import time
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

class CIAnalyzer:
    DB_PATH = "ci_data.db"
    SUMMARY_REPORT_FILE = "reports/ci_summary.md"
    TARGET_STAGES = ["Image", "编译构建", "Smoke", "后处理阶段", "LLT", "lcov", "static-check",
                     "Compile_ARM_compiler", "Compile_ARM_executor", "Compile_ARM_dflow",
                     "Compile_X86_compiler", "Compile_X86_executor", "Compile_X86_dflow",
                     "Smoke_A900_npupool", "UT_Test", "ST_Test", "Check_Pr", "codecheck"]
    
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
                ci_url TEXT,
                category TEXT,
                stage_name TEXT,
                duration_seconds REAL,
                start_time TIMESTAMP,
                end_time TIMESTAMP,
                fetch_time TIMESTAMP,
                FOREIGN KEY (pr_number) REFERENCES pr_records(pr_number)
            )
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_ci_category ON ci_metrics(category)
        """)
        
        conn.commit()
        conn.close()
        logger.info(f"数据库初始化完成: {self.db_path}")
    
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
    
    def _extract_ci_data(self, comments: List[Dict]) -> List[Dict]:
        """从评论中提取CI数据"""
        ci_data = []
        
        for comment in comments:
            body = comment.get('body', '')
            if '流水线任务触发成功' not in body:
                continue
            
            is_ci_end = 'CI执行结束' in body
            is_ci_failed = 'CI执行失败' in body
            if not (is_ci_end or is_ci_failed):
                continue
            
            ci_name_match = re.search(r"pipelineRunId=([a-f0-9]+)", body)
            ci_name = ci_name_match.group(1) if ci_name_match else "unknown"
            
            ci_url_match = re.search(r"href='([^']+pipelineRunId=[a-f0-9]+[^']+)'", body)
            ci_url = ci_url_match.group(1) if ci_url_match else ""
            
            tasks = re.findall(r"<td><strong>([^<]+)</strong></td>", body)
            
            ci_category = self._get_ci_category(tasks)
            if is_ci_failed:
                ci_category = 'FAILED'
            
            end_time_match = re.search(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\].*CI执行", body)
            end_time_str = end_time_match.group(1) if end_time_match else None
            
            created_at = comment.get('created_at')
            
            if end_time_str and created_at:
                try:
                    end_time = datetime.strptime(end_time_str, "%Y-%m-%d %H:%M:%S")
                    start_time_str = created_at.replace('+08:00', '')
                    start_time = datetime.fromisoformat(start_time_str)
                    duration_seconds = (end_time - start_time).total_seconds()
                    
                    ci_data.append({
                        'ci_name': ci_name,
                        'ci_url': ci_url,
                        'tasks': tasks,
                        'category': ci_category,
                        'start_time': start_time.isoformat(),
                        'end_time': end_time.isoformat(),
                        'duration_seconds': duration_seconds,
                        'is_ci_failed': is_ci_failed
                    })
                except Exception as e:
                    logger.warning(f"解析时间失败: {e}")
        
        return ci_data
    
    def _get_ci_category(self, tasks: List[str]) -> str:
        """根据任务列表判断CI类别"""
        categories = []
        
        for task in tasks:
            if 'Smoke' in task:
                categories.append('Smoke')
            elif 'Test' in task or 'UT_' in task or 'ST_' in task:
                categories.append('Test')
            elif 'codecheck' in task:
                categories.append('codecheck')
        
        if categories:
            return ','.join(sorted(set(categories)))
        return 'Other'
    
    DEFAULT_TIMEOUT_DURATION_MINUTES = 90
    
    def wait_for_ci_links(self, pr_number: int, max_wait_minutes: int = 30, interval: int = 60) -> List[Dict]:
        """等待CI执行完成并获取数据
        
        Args:
            pr_number: PR编号
            max_wait_minutes: 最大等待分钟数
            interval: 检查间隔秒数
            
        Returns:
            CI数据列表，超时时返回包含默认耗时（90分钟）的数据
        """
        max_wait_seconds = max_wait_minutes * 60
        waited = 0
        
        while waited < max_wait_seconds:
            comments = self._get_pr_comments(pr_number)
            ci_data = self._extract_ci_data(comments)
            
            if ci_data:
                logger.info(f"获取到CI数据: {len(ci_data)}个")
                for ci in ci_data:
                    logger.info(f"  - {ci['ci_name']}: {ci['duration_seconds']/60:.1f}分钟, 类别: {ci['category']}, 任务: {len(ci['tasks'])}个")
                return ci_data
            
            logger.info(f"等待CI执行完成... ({waited}/{max_wait_seconds}秒)")
            time.sleep(interval)
            waited += interval
        
        logger.warning(f"等待超时({max_wait_minutes}分钟)，使用默认耗时: {self.DEFAULT_TIMEOUT_DURATION_MINUTES}分钟")
        
        default_duration_seconds = self.DEFAULT_TIMEOUT_DURATION_MINUTES * 60
        now = datetime.now()
        default_start_time = now - timedelta(seconds=default_duration_seconds)
        
        default_ci_data = [{
            'ci_name': 'timeout_default',
            'ci_url': '',
            'tasks': [],
            'category': 'Timeout',
            'start_time': default_start_time.isoformat(),
            'end_time': now.isoformat(),
            'duration_seconds': default_duration_seconds,
            'is_timeout': True
        }]
        
        logger.info(f"生成超时默认数据: {self.DEFAULT_TIMEOUT_DURATION_MINUTES}分钟")
        return default_ci_data
    
    def _get_pr_created_time(self, pr_number: int) -> Optional[str]:
        """从 GitCode API 获取 PR 真实创建时间"""
        url = f"{self.api_base_url}/repos/{self.target_repo}/pulls/{pr_number}"
        headers = {"Authorization": f"Bearer {self.api_token}"}
        
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as response:
                pr_data = json.loads(response.read().decode('utf-8'))
                created_at = pr_data.get('created_at')
                if created_at:
                    created_at_clean = created_at.replace('+08:00', '').replace('+00:00', '')
                    return created_at_clean
        except Exception as e:
            logger.warning(f"获取PR #{pr_number} 创建时间失败: {e}")
        
        return None
    
    def _save_pr_record(self, pr_number: int, ci_data: List[Dict], status: str = "collected"):
        """存储PR记录"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        ci_names = [ci['ci_name'] for ci in ci_data]
        ci_links_json = json.dumps(ci_names)
        
        real_created_at = self._get_pr_created_time(pr_number)
        created_at_to_save = real_created_at if real_created_at else datetime.now().isoformat()
        
        cursor.execute("""
            INSERT OR REPLACE INTO pr_records 
            (pr_number, created_at, ci_links, status)
            VALUES (?, ?, ?, ?)
        """, (pr_number, created_at_to_save, ci_links_json, status))
        
        conn.commit()
        conn.close()
        
        time_source = "GitCode真实时间" if real_created_at else "本地时间（API失败）"
        logger.info(f"PR记录已存储: #{pr_number}, 创建时间来源: {time_source}")
    
    def _save_ci_metrics(self, pr_number: int, ci_data: List[Dict]):
        """存储CI耗时指标"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        for ci in ci_data:
            cursor.execute("""
                INSERT INTO ci_metrics
                (pr_number, ci_name, ci_url, category, stage_name, duration_seconds, start_time, end_time, fetch_time)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (pr_number, ci['ci_name'], ci['ci_url'], ci['category'], 'total', ci['duration_seconds'], 
                  ci['start_time'], ci['end_time'], datetime.now().isoformat()))
            
            for task in ci['tasks']:
                if any(stage in task for stage in self.TARGET_STAGES):
                    cursor.execute("""
                        INSERT INTO ci_metrics
                        (pr_number, ci_name, ci_url, category, stage_name, duration_seconds, fetch_time)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (pr_number, ci['ci_name'], ci['ci_url'], ci['category'], task, 0, datetime.now().isoformat()))
        
        conn.commit()
        conn.close()
        logger.info(f"CI指标已存储: #{pr_number}, {len(ci_data)}个CI")
    
    def collect_ci_data(self, pr_number: int, ci_data: List[Dict]) -> bool:
        """采集并存储CI数据"""
        if not ci_data:
            return False
        
        self._save_pr_record(pr_number, ci_data)
        self._save_ci_metrics(pr_number, ci_data)
        return True
    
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
    
    def _get_pr_metrics(self, pr_number: int) -> Dict[str, Dict[str, float]]:
        """获取PR的所有CI指标"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT ci_name, stage_name, duration_seconds 
            FROM ci_metrics WHERE pr_number = ? AND stage_name = 'total'
        """, (pr_number,))
        
        metrics = {}
        for row in cursor.fetchall():
            ci_name, stage_name, duration = row
            if ci_name not in metrics:
                metrics[ci_name] = {}
            metrics[ci_name][stage_name] = duration
        
        conn.close()
        return metrics
    
    def _get_pr_max_duration(self, pr_number: int) -> Tuple[float, str]:
        """获取PR的最长CI耗时"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT ci_name, MAX(duration_seconds) as max_duration
            FROM ci_metrics WHERE pr_number = ? AND stage_name = 'total'
        """, (pr_number,))
        
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return result[1], result[0]
        return 0, ''
    
    def compare_with_last_pr(self, pr_number: int) -> Optional[Dict]:
        """与上一个PR对比（取最长CI耗时）"""
        last_pr = self._get_last_pr_number(pr_number)
        
        if not last_pr:
            logger.info(f"无上一个PR数据，跳过对比")
            return None
        
        current_max, current_ci = self._get_pr_max_duration(pr_number)
        last_max, last_ci = self._get_pr_max_duration(last_pr)
        
        comparison = {
            "current_pr": pr_number,
            "last_pr": last_pr,
            "current_max": current_max,
            "last_max": last_max,
            "current_ci": current_ci,
            "last_ci": last_ci,
            "change": current_max - last_max
        }
        
        return comparison
    
    def generate_report(self, pr_number: int, comparison: Dict) -> str:
        """生成Markdown对比报告"""
        change_min = comparison['change'] / 60
        change_str = f"+{change_min:.1f}分钟" if comparison['change'] > 0 else f"{change_min:.1f}分钟"
        
        current_pr_url = f"https://gitcode.com/cann/ge/merge_requests/{comparison['current_pr']}"
        last_pr_url = f"https://gitcode.com/cann/ge/merge_requests/{comparison['last_pr']}"
        
        report_lines = [
            "# CI性能对比报告",
            "",
            f"## PR对比",
            "",
            f"**当前PR**: [#{comparison['current_pr']}]({current_pr_url})",
            f"**对比PR**: [#{comparison['last_pr']}]({last_pr_url})",
            "",
            f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "**最长CI耗时对比**:",
            "",
            "| PR链接 | 最长CI耗时 | CI名称 |",
            "|--------|------------|--------|",
            "| [PR #{}]({}) | {:.1f}分钟 | `{}` |".format(
                comparison['last_pr'], last_pr_url, comparison['last_max']/60, comparison['last_ci'][:16]),
            "| [PR #{}]({}) | {:.1f}分钟 | `{}` |".format(
                comparison['current_pr'], current_pr_url, comparison['current_max']/60, comparison['current_ci'][:16]),
            "",
            f"**变化**: {change_str}",
            "",
            "## 结论",
            ""
        ]
        
        if comparison['change'] > 0:
            report_lines.append(f"⚠️ 本次PR最长CI耗时增加 **{change_min:.1f}分钟**")
        elif comparison['change'] < 0:
            report_lines.append(f"✅ 本次PR最长CI耗时减少 **{abs(change_min):.1f}分钟**")
        else:
            report_lines.append(f"⏸️ 本次PR最长CI耗时无变化")
        
        return "\n".join(report_lines)
    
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
    
    def generate_summary_report(self) -> str:
        """生成汇总报告（所有PR）"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 所有CI详情
        cursor.execute("""
            SELECT pr.pr_number, 
                   cm.duration_seconds,
                   cm.ci_name,
                   cm.ci_url,
                   cm.category,
                   pr.created_at
            FROM pr_records pr
            JOIN ci_metrics cm ON pr.pr_number = cm.pr_number
            WHERE cm.stage_name = 'total' AND pr.status = 'collected'
            ORDER BY pr.pr_number DESC, cm.duration_seconds DESC
            LIMIT 60
        """)
        
        all_records = cursor.fetchall()
        
        # 每个PR最长耗时CI
        cursor.execute("""
            SELECT pr.pr_number,
                   MAX(cm.duration_seconds) as max_duration,
                   cm.ci_name,
                   cm.ci_url,
                   cm.category,
                   pr.created_at
            FROM pr_records pr
            JOIN ci_metrics cm ON pr.pr_number = cm.pr_number
            WHERE cm.stage_name = 'total' AND pr.status = 'collected'
            GROUP BY pr.pr_number
            ORDER BY pr.pr_number DESC
            LIMIT 20
        """)
        
        max_records = cursor.fetchall()
        conn.close()
        
        report_lines = [
            "# CI性能汇总报告",
            "",
            f"**更新时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## 所有CI耗时详情",
            "",
            "| PR编号 | PR提交时间 | CI类别 | CI耗时 | CI链接 | PR链接 |",
            "|--------|------------|--------|--------|--------|--------|"
        ]
        
        for pr_number, duration, ci_name, ci_url, category, created_at in all_records:
            pr_url = f"https://gitcode.com/cann/ge/merge_requests/{pr_number}"
            duration_min = duration / 60 if duration else 0
            category_str = category or "Other"
            
            pr_number_text = f"#{pr_number}"
            created_time = created_at[:16].replace('T', ' ') if created_at else "-"
            ci_link = f"[查看]({ci_url})" if ci_url else "-"
            pr_link = f"[链接]({pr_url})"
            
            report_lines.append(
                f"| {pr_number_text} | {created_time} | {category_str} | {duration_min:.1f}分钟 | {ci_link} | {pr_link} |"
            )
        
        # 分析部分：按日期分组显示每天最长耗时PR详情
        if max_records:
            report_lines.extend([
                "",
                "## 最长耗时CI分析（每个PR最长CI）",
                ""
            ])
            
            durations = [r[1]/60 for r in max_records]
            
            if durations:
                avg = sum(durations) / len(durations)
                max_val = max(durations)
                min_val = min(durations)
                
                report_lines.extend([
                    f"- 平均耗时: **{avg:.1f}分钟**",
                    f"- 最长耗时: **{max_val:.1f}分钟**",
                    f"- 最短耗时: **{min_val:.1f}分钟**",
                    "",
                    "## 每天最长耗时PR详情",
                    ""
                ])
                
                # 按日期分组
                records_by_date = {}
                for r in max_records:
                    created_at = r[5]
                    if created_at:
                        date_str = created_at[:10]  # YYYY-MM-DD
                        if date_str not in records_by_date:
                            records_by_date[date_str] = []
                        records_by_date[date_str].append(r)
                
                # 每个日期显示最长耗时10个PR
                for date_str in sorted(records_by_date.keys(), reverse=True):
                    day_records = sorted(records_by_date[date_str], key=lambda x: x[1], reverse=True)[:10]
                    
                    if not day_records:
                        continue
                    
                    # 该日期的时间段分析
                    day_time_slots = {"凌晨(0-6点)": 0, "上午(6-12点)": 0, "下午(12-18点)": 0, "晚上(18-24点)": 0}
                    
                    report_lines.extend([
                        f"### {date_str}",
                        "",
                        "| PR编号 | PR提交时间 | CI类别 | CI耗时 | CI链接 | PR链接 |",
                        "|--------|------------|--------|--------|--------|--------|"
                    ])
                    
                    for r in day_records:
                        pr_number = r[0]
                        duration = r[1]
                        ci_url = r[3]
                        category = r[4] or "Other"
                        created_at = r[5]
                        
                        pr_url = f"https://gitcode.com/cann/ge/merge_requests/{pr_number}"
                        duration_min = duration / 60 if duration else 0
                        created_time = created_at[:16].replace('T', ' ') if created_at else "-"
                        ci_link = f"[查看]({ci_url})" if ci_url else "-"
                        pr_link = f"[链接]({pr_url})"
                        
                        # 统计时间段
                        if created_at:
                            try:
                                hour = int(created_at[11:13])
                                if hour < 6:
                                    day_time_slots["凌晨(0-6点)"] += 1
                                elif hour < 12:
                                    day_time_slots["上午(6-12点)"] += 1
                                elif hour < 18:
                                    day_time_slots["下午(12-18点)"] += 1
                                else:
                                    day_time_slots["晚上(18-24点)"] += 1
                            except:
                                pass
                        
                        report_lines.append(
                            f"| #{pr_number} | {created_time} | {category} | {duration_min:.1f}分钟 | {ci_link} | {pr_link} |"
                        )
                    
                    # 该日期的时间段分布
                    day_main_slot = max(day_time_slots, key=day_time_slots.get)
                    report_lines.extend([
                        "",
                        f"**时间段分布**: {day_main_slot}",
                        ""
                    ])
                    
                    for slot, count in day_time_slots.items():
                        if count > 0:
                            report_lines.append(f"- {slot}: {count}个PR")
                    
                    report_lines.append("")
        
        return "\n".join(report_lines)
    
    def save_summary_report(self) -> str:
        """保存汇总报告（带时间戳，不覆盖历史报告）"""
        os.makedirs("reports", exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = f"reports/ci_summary_{timestamp}.md"
        
        content = self.generate_summary_report()
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(content)
        
        # 同时保存一份latest版本，方便快速查看最新报告
        latest_file = "reports/ci_summary_latest.md"
        with open(latest_file, 'w', encoding='utf-8') as f:
            f.write(content)
        
        logger.info(f"汇总报告已保存: {report_file}")
        logger.info(f"最新报告链接: {latest_file}")
        return report_file
    
    def analyze_and_report(self, pr_number: int) -> Optional[str]:
        """分析并更新汇总报告"""
        self.save_summary_report()
        return self.SUMMARY_REPORT_FILE


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    token = os.environ.get('GITCODE_API_TOKEN', 'L34m7_U5_Nt6Ejm3ttFBxiwU')
    analyzer = CIAnalyzer(token)
    
    print("测试PR #2114 CI数据获取...")
    ci_data = analyzer.wait_for_ci_links(2114, max_wait_minutes=1, interval=10)
    if ci_data:
        print(f"获取成功: {len(ci_data)}个CI")
        for ci in ci_data:
            print(f"  {ci['ci_name']}: {ci['duration_seconds']/60:.1f}分钟")