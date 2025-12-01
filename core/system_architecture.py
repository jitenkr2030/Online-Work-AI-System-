"""
Online Work AI System - Core Architecture
A comprehensive AI system for finding and completing online work tasks autonomously
"""

import asyncio
import logging
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path

from ..models.task_analyzer import TaskAnalyzer
from ..models.multimodal_processor import MultiModalProcessor
from ..models.earning_predictor import EarningPredictor
from ..scrapers.job_discovery import JobDiscoveryEngine
from ..executors.task_executor import TaskExecutor
from ..learning.system_optimizer import LearningSystem
from ..utils.compliance_manager import ComplianceManager
from ..utils.platform_manager import PlatformManager

@dataclass
class WorkTask:
    """Represents a discovered work task"""
    task_id: str
    platform: str
    title: str
    description: str
    requirements: List[str]
    compensation: float
    estimated_time: int  # minutes
    difficulty_level: int  # 1-5
    skills_required: List[str]
    deadline: Optional[datetime]
    task_type: str
    priority_score: float
    ai_suitable: bool
    human_approval_needed: bool
    raw_data: Dict[str, Any]

@dataclass
class ExecutionResult:
    """Result of task execution"""
    task_id: str
    success: bool
    completion_time: float
    actual_compensation: float
    quality_score: float
    client_feedback: Optional[str]
    lessons_learned: List[str]
    next_iteration_improvements: List[str]

class OnlineWorkAI:
    """
    Main AI system for autonomous online work discovery and completion
    """
    
    def __init__(self, config_path: str = "config/system_config.yaml"):
        """Initialize the Online Work AI system"""
        self.config = self._load_config(config_path)
        self.setup_logging()
        
        # Initialize core components
        self.task_analyzer = TaskAnalyzer()
        self.multimodal_processor = MultiModalProcessor()
        self.earning_predictor = EarningPredictor()
        self.job_discovery = JobDiscoveryEngine()
        self.task_executor = TaskExecutor()
        self.learning_system = LearningSystem()
        self.compliance_manager = ComplianceManager()
        self.platform_manager = PlatformManager()
        
        # System state
        self.active_tasks = {}
        self.completed_tasks = []
        self.earnings_history = []
        self.performance_metrics = {}
        
        # AI decision-making thresholds
        self.auto_approval_threshold = 0.85
        self.minimum_profit_margin = 0.3
        
        logging.info("Online Work AI System initialized successfully")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load system configuration"""
        default_config = {
            "system": {
                "name": "OnlineWorkAI",
                "version": "1.0.0",
                "max_concurrent_tasks": 5,
                "auto_approval_threshold": 0.85,
                "learning_enabled": True
            },
            "platforms": {
                "freelance": ["upwork", "fiverr", "freelancer"],
                "micros": ["mturk", "clickworker", "appen"],
                "content": ["writing", "design", "video"],
                "remote_jobs": ["remoteok", "weworkremotely", "angel_list"]
            },
            "scraping": {
                "request_delay": 2,
                "max_retries": 3,
                "user_agent_rotation": True,
                "proxy_enabled": False
            },
            "execution": {
                "auto_submit_threshold": 0.9,
                "quality_minimum": 0.8,
                "backup_submissions": True
            },
            "learning": {
                "performance_tracking": True,
                "pattern_recognition": True,
                "earnings_optimization": True
            }
        }
        
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                loaded_config = json.load(f)
                # Merge with default config
                default_config.update(loaded_config)
        
        return default_config
    
    def setup_logging(self):
        """Setup system logging"""
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_dir / "online_work_ai.log"),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    async def discover_work_opportunities(self) -> List[WorkTask]:
        """
        Discover new work opportunities across all platforms
        """
        self.logger.info("Starting work opportunity discovery...")
        
        discovered_tasks = []
        
        # Get work from all configured platforms
        for platform_category, platforms in self.config["platforms"].items():
            for platform in platforms:
                try:
                    platform_tasks = await self.job_discovery.discover_tasks(platform)
                    discovered_tasks.extend(platform_tasks)
                except Exception as e:
                    self.logger.error(f"Error discovering tasks on {platform}: {str(e)}")
        
        # Filter and rank tasks
        filtered_tasks = await self._filter_and_rank_tasks(discovered_tasks)
        
        self.logger.info(f"Discovered {len(filtered_tasks)} suitable work opportunities")
        return filtered_tasks
    
    async def _filter_and_rank_tasks(self, tasks: List[WorkTask]) -> List[WorkTask]:
        """
        Filter and rank tasks based on profitability, suitability, and compliance
        """
        suitable_tasks = []
        
        for task in tasks:
            # Check compliance requirements
            if not await self.compliance_manager.is_task_compliant(task):
                continue
            
            # Analyze task with AI
            analysis = await self.task_analyzer.analyze_task(task)
            
            # Update task with analysis results
            task.ai_suitable = analysis["suitable_for_ai"]
            task.human_approval_needed = analysis["requires_human_oversight"]
            task.priority_score = analysis["priority_score"]
            
            # Only include tasks with minimum viability
            if task.priority_score > 0.6:
                suitable_tasks.append(task)
        
        # Sort by priority score
        suitable_tasks.sort(key=lambda x: x.priority_score, reverse=True)
        
        return suitable_tasks
    
    async def autonomous_task_completion(self, task: WorkTask) -> ExecutionResult:
        """
        Autonomously complete a work task
        """
        self.logger.info(f"Starting autonomous completion of task: {task.title}")
        
        try:
            # Pre-execution checks
            if not await self._pre_execution_validation(task):
                return ExecutionResult(
                    task_id=task.task_id,
                    success=False,
                    completion_time=0,
                    actual_compensation=0,
                    quality_score=0,
                    client_feedback="Failed pre-execution validation",
                    lessons_learned=["Pre-execution validation failed"],
                    next_iteration_improvements=[]
                )
            
            # Multi-modal task processing
            processed_task = await self.multimodal_processor.process_task(task)
            
            # Execute the task
            execution_result = await self.task_executor.execute_task(processed_task)
            
            # Post-execution learning
            if self.config["system"]["learning_enabled"]:
                await self.learning_system.record_execution_result(execution_result)
            
            # Update system metrics
            await self._update_performance_metrics(execution_result)
            
            return execution_result
            
        except Exception as e:
            self.logger.error(f"Error in autonomous completion: {str(e)}")
            return ExecutionResult(
                task_id=task.task_id,
                success=False,
                completion_time=0,
                actual_compensation=0,
                quality_score=0,
                client_feedback=f"System error: {str(e)}",
                lessons_learned=[f"System error: {str(e)}"],
                next_iteration_improvements=[]
            )
    
    async def _pre_execution_validation(self, task: WorkTask) -> bool:
        """
        Validate task before execution
        """
        # Check if platform allows AI completion
        if not await self.platform_manager.allows_ai_completion(task.platform):
            return False
        
        # Check time constraints
        if task.deadline:
            time_available = (task.deadline - datetime.now()).total_seconds() / 60
            if time_available < task.estimated_time * 1.5:
                return False
        
        # Check profitability
        predicted_earnings = await self.earning_predictor.predict_earnings(task)
        if predicted_earnings < task.compensation * self.minimum_profit_margin:
            return False
        
        return True
    
    async def _update_performance_metrics(self, result: ExecutionResult):
        """Update system performance metrics"""
        # Update earnings history
        self.earnings_history.append({
            "timestamp": datetime.now(),
            "earnings": result.actual_compensation,
            "task_id": result.task_id
        })
        
        # Update performance metrics
        if "completion_rate" not in self.performance_metrics:
            self.performance_metrics["completion_rate"] = []
        self.performance_metrics["completion_rate"].append(result.success)
        
        if "quality_scores" not in self.performance_metrics:
            self.performance_metrics["quality_scores"] = []
        self.performance_metrics["quality_scores"].append(result.quality_score)
        
        # Calculate rolling averages
        self.performance_metrics["avg_quality"] = sum(
            self.performance_metrics["quality_scores"]
        ) / len(self.performance_metrics["quality_scores"])
        
        self.performance_metrics["success_rate"] = sum(
            self.performance_metrics["completion_rate"]
        ) / len(self.performance_metrics["completion_rate"])
    
    async def run_autonomous_operation(self, duration_hours: int = 24):
        """
        Run the AI system in autonomous mode for specified duration
        """
        self.logger.info(f"Starting autonomous operation for {duration_hours} hours")
        
        start_time = datetime.now()
        end_time = start_time.replace(hour=start_time.hour + duration_hours)
        
        while datetime.now() < end_time:
            try:
                # Discover new opportunities
                tasks = await self.discover_work_opportunities()
                
                # Process high-priority tasks
                for task in tasks[:self.config["system"]["max_concurrent_tasks"]]:
                    if task.priority_score > self.auto_approval_threshold:
                        # Execute autonomously
                        result = await self.autonomous_task_completion(task)
                        self.completed_tasks.append(result)
                        
                        self.logger.info(
                            f"Task completed: {task.title}, "
                            f"Success: {result.success}, "
                            f"Earnings: ${result.actual_compensation:.2f}"
                        )
                
                # Wait before next iteration
                await asyncio.sleep(300)  # 5 minutes between cycles
                
            except Exception as e:
                self.logger.error(f"Error in autonomous operation: {str(e)}")
                await asyncio.sleep(60)  # Wait 1 minute on error
        
        self.logger.info("Autonomous operation completed")
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get current system status and metrics"""
        return {
            "system_info": {
                "name": self.config["system"]["name"],
                "version": self.config["system"]["version"],
                "status": "running" if self.active_tasks else "idle"
            },
            "performance": self.performance_metrics,
            "earnings": {
                "total_earnings": sum([e["earnings"] for e in self.earnings_history]),
                "recent_earnings": sum([e["earnings"] for e in self.earnings_history[-10:]]),
                "tasks_completed": len(self.completed_tasks)
            },
            "active_tasks": len(self.active_tasks),
            "last_updated": datetime.now().isoformat()
        }
    
    async def optimize_performance(self):
        """
        Optimize system performance based on learning data
        """
        self.logger.info("Starting performance optimization...")
        
        if self.config["learning"]["performance_tracking"]:
            optimization_results = await self.learning_system.analyze_performance_patterns()
            
            # Update task selection criteria
            await self.task_analyzer.update_selection_criteria(optimization_results)
            
            # Update earning predictions
            await self.earning_predictor.update_model(optimization_results)
            
            self.logger.info("Performance optimization completed")
        
    async def emergency_shutdown(self):
        """Emergency shutdown of all operations"""
        self.logger.warning("Initiating emergency shutdown...")
        
        # Cancel all active tasks
        for task_id, task in self.active_tasks.items():
            await self.task_executor.cancel_task(task_id)
        
        # Save current state
        await self._save_system_state()
        
        self.logger.info("Emergency shutdown completed")

if __name__ == "__main__":
    # Example usage
    async def main():
        ai_system = OnlineWorkAI()
        
        # Run in autonomous mode for 1 hour as a test
        await ai_system.run_autonomous_operation(duration_hours=1)
        
        # Print system status
        status = ai_system.get_system_status()
        print(json.dumps(status, indent=2, default=str))
    
    asyncio.run(main())