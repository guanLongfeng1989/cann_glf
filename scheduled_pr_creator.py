#!/usr/bin/env python3
"""
Scheduled PR Creator
自动创建测试PR的定时任务脚本
"""

import os
import subprocess
import time
import json
import logging
from datetime import datetime, timedelta
import urllib.request
import urllib.error
import signal
import sys

from ci_analyzer import CIAnalyzer

# 配置
CONFIG = {
    "repo_path": os.path.dirname(os.path.abspath(__file__)),
    "upstream_remote": "origin",
    "fork_remote": "origin",
    "fork_repo": "git@gitcode.com:ling-DT/ge_0318.git",
    "target_branch": "develop",
    "branch_prefix": "timetest",
    "pr_title_prefix": "Scheduled Test Pipeline",
    "comment_text": "compile",
    "api_base_url": "https://gitcode.com/api/v5",
    "target_repo": "cann/ge",
    "check_interval": 60,
}

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('scheduled_pr_creator.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ScheduledPRCreator:
    LAST_PR_FILE = "last_pr_number.txt"
    
    def __init__(self):
        self.running = True
        self.last_run_time = None
        self.api_token = os.environ.get('GITCODE_API_TOKEN')
        if not self.api_token:
            logger.error("GITCODE_API_TOKEN环境变量未设置！")
            sys.exit(1)

        self.ci_analyzer = CIAnalyzer(self.api_token)
        self.last_pr_number = self._load_last_pr_number()

        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
    
    def _load_last_pr_number(self) -> int:
        """加载上一个PR编号"""
        try:
            if os.path.exists(self.LAST_PR_FILE):
                with open(self.LAST_PR_FILE, 'r') as f:
                    return int(f.read().strip())
        except:
            pass
        return 0
    
    def _save_last_pr_number(self, pr_number: int):
        """保存当前PR编号"""
        with open(self.LAST_PR_FILE, 'w') as f:
            f.write(str(pr_number))

    def signal_handler(self, signum, frame):
        logger.info(f"收到信号 {signum}，准备退出...")
        self.running = False

    def run_command(self, cmd, check=True):
        try:
            result = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                cwd=CONFIG['repo_path'],
                check=check
            )
            return result
        except subprocess.CalledProcessError as e:
            logger.error(f"命令执行失败: {cmd}")
            return None

    def get_timestamp(self):
        return datetime.now().strftime("%Y%m%d%H%M%S")

    def should_run(self):
        now = datetime.now()
        if self.last_run_time is None:
            logger.info("首次运行，立即执行任务")
            return True

        time_since_last_run = now - self.last_run_time
        if time_since_last_run >= timedelta(hours=2):
            if now.minute < 5:
                logger.info(f"到达执行时间: {now.strftime('%H:%M')}")
                return True

        return False

    def create_branch(self, branch_name):
        logger.info(f"创建分支: {branch_name}")
        self.run_command(f"git fetch {CONFIG['upstream_remote']} {CONFIG['target_branch']}")
        result = self.run_command(f"git branch {branch_name} {CONFIG['upstream_remote']}/{CONFIG['target_branch']}")
        if not result:
            return False
        result = self.run_command(f"git checkout -f {branch_name}")
        if not result:
            return False
        logger.info(f"分支创建成功: {branch_name}")
        return True

    def modify_file(self):
        logger.info("修改 CMakeLists.txt")
        cmake_path = os.path.join(CONFIG['repo_path'], 'CMakeLists.txt')
        try:
            with open(cmake_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            if len(lines) < 10:
                return False
            if lines[9].endswith('\n'):
                lines[9] = lines[9][:-1] + ' \n'
            else:
                lines[9] = lines[9] + ' '
            with open(cmake_path, 'w', encoding='utf-8') as f:
                f.writelines(lines)
            logger.info("CMakeLists.txt 修改成功")
            return True
        except Exception as e:
            logger.error(f"修改文件失败: {e}")
            return False

    def commit_and_push(self, branch_name):
        timestamp = self.get_timestamp()
        commit_msg = f"Scheduled Test Pipeline {timestamp}: Add space at end of line 10 in CMakeLists.txt"
        result = self.run_command(f"git add CMakeLists.txt && git commit -m \"{commit_msg}\"")
        if not result:
            return False
        result = self.run_command(f"git push -u {CONFIG['fork_remote']} {branch_name}")
        if not result:
            return False
        logger.info("代码推送成功")
        return True

    def create_pr(self, branch_name):
        timestamp = self.get_timestamp()
        title = f"{CONFIG['pr_title_prefix']} {timestamp}"
        pr_description = "# Pull Request\n\n## Description\nScheduled test pipeline: Add space at end of line 10\n\n## Change Type\n- [x] Code style update\n\n## How to Test\nNo testing required\n\n## Checklist\n- [x] Guidelines followed\n- [x] Tested\n- [x] Proper tags\n\n## Other Information\nScheduled test pipeline."

        data = {"title": title, "head": f"ling-DT/ge_0318:{branch_name}", "base": CONFIG['target_branch'], "body": pr_description}
        try:
            url = f"{CONFIG['api_base_url']}/repos/{CONFIG['target_repo']}/pulls"
            headers = {"Authorization": f"Bearer {self.api_token}", "Content-Type": "application/json"}
            req = urllib.request.Request(url, data=json.dumps(data).encode('utf-8'), headers=headers, method='POST')
            with urllib.request.urlopen(req, timeout=30) as response:
                if response.status in [200, 201]:
                    pr_data = json.loads(response.read().decode('utf-8'))
                    pr_number = pr_data.get('iid')
                    pr_url = pr_data.get('web_url')
                    logger.info(f"PR创建成功: #{pr_number} - {pr_url}")
                    return pr_number
                else:
                    logger.error(f"PR创建失败: {response.status}")
                    return None
        except Exception as e:
            logger.error(f"创建PR异常: {e}")
            return None

    def add_comment(self, pr_number):
        data = {"body": CONFIG['comment_text']}
        try:
            url = f"{CONFIG['api_base_url']}/repos/{CONFIG['target_repo']}/pulls/{pr_number}/comments"
            headers = {"Authorization": f"Bearer {self.api_token}", "Content-Type": "application/json"}
            req = urllib.request.Request(url, data=json.dumps(data).encode('utf-8'), headers=headers, method='POST')
            with urllib.request.urlopen(req, timeout=30) as response:
                if response.status in [200, 201]:
                    logger.info("评论添加成功")
                    return True
                else:
                    return False
        except Exception as e:
            logger.error(f"添加评论异常: {e}")
            return False

    def close_pr(self, pr_number: int) -> bool:
        """关闭PR"""
        try:
            url = f"{CONFIG['api_base_url']}/repos/{CONFIG['target_repo']}/pulls/{pr_number}"
            headers = {"Authorization": f"Bearer {self.api_token}", "Content-Type": "application/json"}
            data = json.dumps({"state": "closed"}).encode('utf-8')
            req = urllib.request.Request(url, data=data, headers=headers, method='PATCH')
            with urllib.request.urlopen(req, timeout=30) as response:
                if response.status in [200, 200]:
                    logger.info(f"PR #{pr_number} 已关闭")
                    return True
                else:
                    logger.error(f"关闭PR失败: {response.status}")
                    return False
        except Exception as e:
            logger.error(f"关闭PR异常: {e}")
            return False
    
    def process_last_pr(self):
        """处理上一个PR：采集CI数据并关闭"""
        if not self.last_pr_number:
            return
        
        logger.info("=" * 50)
        logger.info(f"处理上一个PR #{self.last_pr_number}")
        logger.info("=" * 50)
        
        logger.info("获取CI执行结果...")
        ci_data = self.ci_analyzer.wait_for_ci_links(self.last_pr_number, max_wait_minutes=90)
        
        if ci_data:
            logger.info("采集并存储CI耗时数据...")
            self.ci_analyzer.collect_ci_data(self.last_pr_number, ci_data)
            
            logger.info("生成对比报告...")
            report_path = self.ci_analyzer.analyze_and_report(self.last_pr_number)
            if report_path:
                logger.info(f"对比报告已生成: {report_path}")
        else:
            logger.warning(f"未能获取PR #{self.last_pr_number} 的CI数据")
        
        logger.info(f"关闭PR #{self.last_pr_number}...")
        self.close_pr(self.last_pr_number)

    def execute_task(self):
        try:
            # 先处理上一个PR
            self.process_last_pr()
            
            timestamp = self.get_timestamp()
            branch_name = f"{CONFIG['branch_prefix']}{timestamp}"

            logger.info("=" * 50)
            logger.info(f"开始执行定时任务: {timestamp}")
            logger.info("=" * 50)

            if not self.create_branch(branch_name):
                logger.error("创建分支失败，任务中止")
                return
            if not self.modify_file():
                logger.error("修改文件失败，任务中止")
                return
            if not self.commit_and_push(branch_name):
                logger.error("提交推送失败，任务中止")
                return

            pr_number = self.create_pr(branch_name)
            if not pr_number:
                logger.error("创建PR失败，任务中止")
                return

            self.add_comment(pr_number)
            
            # 记录当前PR编号，下次执行时处理
            self._save_last_pr_number(pr_number)
            self.last_pr_number = pr_number
            
            logger.info(f"PR #{pr_number} 创建完成，下次执行时采集CI数据并关闭")

            self.last_run_time = datetime.now()
            logger.info(f"任务执行完成！下次运行: {(self.last_run_time + timedelta(hours=2)).strftime('%Y-%m-%d %H:00:00')}")

        except Exception as e:
            logger.error(f"任务执行异常: {e}")

    def run(self):
        logger.info("定时PR创建器已启动")
        logger.info(f"检查间隔: {CONFIG['check_interval']}秒")
        logger.info(f"目标分支: {CONFIG['target_branch']}")
        logger.info(f"整点执行: 每2小时的00:00-00:05之间")

        if self.should_run():
            self.execute_task()

        while self.running:
            try:
                time.sleep(CONFIG['check_interval'])
                if self.should_run():
                    self.execute_task()
            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"运行时异常: {e}")
                time.sleep(60)

        logger.info("定时PR创建器已停止")


def main():
    try:
        creator = ScheduledPRCreator()
        creator.run()
    except Exception as e:
        logger.error(f"程序异常退出: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
