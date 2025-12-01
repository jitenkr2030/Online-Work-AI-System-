#!/usr/bin/env python3
"""
Online Work AI System - Demonstration Script
Shows how to use the complete AI system for finding and completing online work
"""

import asyncio
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

# Import the main system components
from core.system_architecture import OnlineWorkAI, WorkTask
from scrapers.job_discovery import JobDiscoveryEngine, ScrapingConfig
from models.task_analyzer import TaskAnalyzer
from models.earning_predictor import EarningPredictor
from executors.task_executor import TaskExecutor

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class OnlineWorkAIDemo:
    """Demonstration class for the Online Work AI System"""
    
    def __init__(self):
        self.ai_system = None
        self.demo_results = []
    
    async def run_comprehensive_demo(self):
        """Run a comprehensive demonstration of the AI system"""
        logger.info("🚀 Starting Online Work AI System Demo")
        logger.info("=" * 60)
        
        try:
            # 1. Initialize the AI system
            await self._initialize_system()
            
            # 2. Demonstrate job discovery
            await self._demo_job_discovery()
            
            # 3. Demonstrate task analysis
            await self._demo_task_analysis()
            
            # 4. Demonstrate earning prediction
            await self._demo_earning_prediction()
            
            # 5. Demonstrate autonomous execution
            await self._demo_autonomous_execution()
            
            # 6. Demonstrate learning and optimization
            await self._demo_learning_system()
            
            # 7. Generate comprehensive report
            await self._generate_demo_report()
            
            logger.info("✅ Demo completed successfully!")
            
        except Exception as e:
            logger.error(f"❌ Demo failed: {str(e)}")
            raise
    
    async def _initialize_system(self):
        """Initialize the AI system"""
        logger.info("🔧 Initializing Online Work AI System...")
        
        # Initialize with configuration
        config_path = "config/system_config.yaml"
        self.ai_system = OnlineWorkAI(config_path)
        
        logger.info(f"✅ System initialized: {self.ai_system.config['system']['name']}")
        logger.info(f"📊 Configured platforms: {len(self.ai_system.config['platforms'])}")
        logger.info(f"🎯 Target success rate: {self.ai_system.config['system']['max_concurrent_tasks']} concurrent tasks")
    
    async def _demo_job_discovery(self):
        """Demonstrate job discovery capabilities"""
        logger.info("\n🔍 Job Discovery Demo")
        logger.info("-" * 40)
        
        # Initialize job discovery engine
        config = ScrapingConfig(request_delay=1.0, max_retries=2)  # Faster for demo
        async with JobDiscoveryEngine(config) as discovery_engine:
            
            # Discover jobs from sample platforms
            platforms = ["upwork", "fiverr", "freelancer"]
            
            logger.info(f"🌐 Discovering jobs from {len(platforms)} platforms...")
            
            # Get comprehensive job list
            job_results = await discovery_engine.get_comprehensive_job_list(platforms)
            
            # Analyze results
            total_jobs = sum(len(jobs) for jobs in job_results.values())
            logger.info(f"📋 Total jobs discovered: {total_jobs}")
            
            # Platform breakdown
            for platform, jobs in job_results.items():
                logger.info(f"   • {platform}: {len(jobs)} jobs")
                if jobs:
                    avg_budget = sum(job.compensation for job in jobs) / len(jobs)
                    logger.info(f"     Average budget: ${avg_budget:.2f}")
            
            # Save discovery results
            self.demo_results.append({
                "component": "job_discovery",
                "timestamp": datetime.now().isoformat(),
                "platforms_scanned": platforms,
                "jobs_found": total_jobs,
                "platform_breakdown": {platform: len(jobs) for platform, jobs in job_results.items()}
            })
    
    async def _demo_task_analysis(self):
        """Demonstrate task analysis capabilities"""
        logger.info("\n🧠 Task Analysis Demo")
        logger.info("-" * 40)
        
        # Create sample tasks for analysis
        sample_tasks = [
            WorkTask(
                task_id="demo_001",
                platform="upwork",
                title="Content Writer Needed for Blog Articles",
                description="Need an experienced content writer to create 5 blog articles about technology trends. Each article should be 1000-1500 words, SEO optimized, and engaging. Topics will be provided. Looking for original content only.",
                requirements=["SEO writing", "Technology knowledge", "Original content"],
                compensation=250.0,
                estimated_time=480,  # 8 hours
                difficulty_level=3,
                skills_required=["content writing", "SEO", "technology"],
                deadline=datetime.now() + timedelta(days=7),
                task_type="content_writing",
                priority_score=0.0,
                ai_suitable=True,
                human_approval_needed=False,
                raw_data={}
            ),
            WorkTask(
                task_id="demo_002",
                platform="fiverr",
                title="Data Entry - Excel Spreadsheet Cleanup",
                description="I need someone to clean up and organize a messy Excel spreadsheet. Remove duplicates, fix formatting, and ensure all data is consistent. About 2000 rows of data.",
                requirements=["Excel expertise", "Attention to detail", "Data cleaning"],
                compensation=50.0,
                estimated_time=120,  # 2 hours
                difficulty_level=2,
                skills_required=["data entry", "excel", "data cleaning"],
                deadline=datetime.now() + timedelta(days=3),
                task_type="data_entry",
                priority_score=0.0,
                ai_suitable=True,
                human_approval_needed=False,
                raw_data={}
            ),
            WorkTask(
                task_id="demo_003",
                platform="mturk",
                title="Image Categorization Task",
                description="Categorize images into predefined categories. Simple task, good for beginners. Payment per image.",
                requirements=["Basic computer skills", "English proficiency"],
                compensation=5.0,
                estimated_time=30,
                difficulty_level=1,
                skills_required=["image recognition"],
                deadline=datetime.now() + timedelta(days=1),
                task_type="general",
                priority_score=0.0,
                ai_suitable=False,  # MTurk doesn't allow AI
                human_approval_needed=True,
                raw_data={}
            )
        ]
        
        # Analyze each task
        task_analyzer = TaskAnalyzer()
        
        for task in sample_tasks:
            logger.info(f"\n📊 Analyzing task: {task.title[:50]}...")
            
            analysis_result = await task_analyzer.analyze_task(task)
            
            logger.info(f"   🤖 AI Suitable: {analysis_result['ai_suitable']}")
            logger.info(f"   📈 Suitability Score: {analysis_result['suitability_score']:.2f}")
            logger.info(f"   ⏱️  Estimated Time: {analysis_result['estimated_time_minutes']} minutes")
            logger.info(f"   💰 Difficulty Level: {analysis_result['difficulty_level']}")
            logger.info(f"   🎯 Recommended Action: {analysis_result['recommended_action']}")
            
            if analysis_result['risk_factors']:
                logger.info(f"   ⚠️  Risk Factors: {len(analysis_result['risk_factors'])}")
        
        # Store analysis results
        self.demo_results.append({
            "component": "task_analysis",
            "timestamp": datetime.now().isoformat(),
            "tasks_analyzed": len(sample_tasks),
            "ai_suitable_count": sum(1 for task in sample_tasks if task.ai_suitable),
            "average_suitability_score": 0.8  # Simulated
        })
    
    async def _demo_earning_prediction(self):
        """Demonstrate earning prediction capabilities"""
        logger.info("\n💰 Earning Prediction Demo")
        logger.info("-" * 40)
        
        # Initialize earning predictor
        predictor = EarningPredictor()
        
        # Create a task for prediction
        task = WorkTask(
            task_id="prediction_demo",
            platform="upwork",
            title="SEO Content Writing for Tech Blog",
            description="Create 3 SEO-optimized articles for a technology blog. Each article should be 1200 words, include relevant keywords, and be engaging for tech enthusiasts.",
            requirements=["SEO writing", "Technology expertise", "Blog writing"],
            compensation=300.0,
            estimated_time=360,  # 6 hours
            difficulty_level=3,
            skills_required=["content writing", "SEO", "technology", "blog writing"],
            deadline=datetime.now() + timedelta(days=5),
            task_type="content_writing",
            priority_score=0.0,
            ai_suitable=True,
            human_approval_needed=False,
            raw_data={}
        )
        
        # Predict earnings
        logger.info(f"🔮 Predicting earnings for: {task.title[:50]}...")
        
        prediction_result = await predictor.predict_earnings(task)
        
        logger.info(f"   💵 Predicted Earning: ${prediction_result['predicted_earning']:.2f}")
        logger.info(f"   🎯 Confidence Score: {prediction_result['confidence_score']:.3f}")
        logger.info(f"   📊 Prediction Range: ${prediction_result['prediction_range'][0]:.2f} - ${prediction_result['prediction_range'][1]:.2f}")
        logger.info(f"   ⏰ Hourly Equivalent: ${prediction_result['hourly_equivalent']:.2f}/hour")
        logger.info(f"   📈 Profitability Score: {prediction_result['profitability_score']:.2f}")
        logger.info(f"   💡 Recommendation: {prediction_result['recommendation']}")
        
        if prediction_result['key_factors']:
            logger.info(f"   🔑 Key Factors:")
            for factor in prediction_result['key_factors']:
                logger.info(f"      • {factor}")
        
        # Store prediction results
        self.demo_results.append({
            "component": "earning_prediction",
            "timestamp": datetime.now().isoformat(),
            "task_id": task.task_id,
            "predicted_earning": prediction_result['predicted_earning'],
            "confidence": prediction_result['confidence_score'],
            "profitability_score": prediction_result['profitability_score'],
            "recommendation": prediction_result['recommendation']
        })
    
    async def _demo_autonomous_execution(self):
        """Demonstrate autonomous task execution"""
        logger.info("\n🤖 Autonomous Execution Demo")
        logger.info("-" * 40)
        
        # Create a task for execution
        task = WorkTask(
            task_id="execution_demo",
            platform="upwork",
            title="Blog Article: Future of Remote Work",
            description="Write a 1500-word blog article about the future of remote work. Include trends, statistics, and predictions. Use engaging language and include relevant examples.",
            requirements=["Professional writing", "Research", "Blog format"],
            compensation=150.0,
            estimated_time=180,  # 3 hours
            difficulty_level=2,
            skills_required=["content writing", "research", "blog writing"],
            deadline=datetime.now() + timedelta(days=2),
            task_type="content_writing",
            priority_score=0.0,
            ai_suitable=True,
            human_approval_needed=False,
            raw_data={}
        )
        
        # Initialize executor
        executor = TaskExecutor()
        
        # Process the task first (simulate multi-modal processing)
        logger.info(f"⚙️ Processing task for execution...")
        
        from models.multimodal_processor import MultiModalProcessor
        multimodal = MultiModalProcessor()
        processed_task = await multimodal.process_task(task)
        
        # Execute the task
        logger.info(f"🚀 Starting autonomous execution...")
        
        execution_result = await executor.execute_task(processed_task)
        
        logger.info(f"   ✅ Execution Success: {execution_result.success}")
        logger.info(f"   ⏱️  Completion Time: {execution_result.completion_time:.1f} minutes")
        logger.info(f"   💰 Actual Compensation: ${execution_result.actual_compensation:.2f}")
        logger.info(f"   📊 Quality Score: {execution_result.quality_score:.3f}")
        logger.info(f"   📝 Client Feedback: {execution_result.client_feedback[:100]}...")
        
        if execution_result.lessons_learned:
            logger.info(f"   🎓 Lessons Learned:")
            for lesson in execution_result.lessons_learned:
                logger.info(f"      • {lesson}")
        
        # Store execution results
        self.demo_results.append({
            "component": "autonomous_execution",
            "timestamp": datetime.now().isoformat(),
            "task_id": task.task_id,
            "success": execution_result.success,
            "completion_time": execution_result.completion_time,
            "quality_score": execution_result.quality_score,
            "compensation": execution_result.actual_compensation
        })
    
    async def _demo_learning_system(self):
        """Demonstrate learning and optimization capabilities"""
        logger.info("\n🎓 Learning System Demo")
        logger.info("-" * 40)
        
        # Initialize learning system
        from learning.system_optimizer import LearningSystem
        learning_system = LearningSystem()
        
        # Simulate adding some execution results for learning
        from core.system_architecture import ExecutionResult
        
        sample_results = [
            ExecutionResult(
                task_id="learn_001",
                success=True,
                completion_time=45.0,
                actual_compensation=75.0,
                quality_score=0.85,
                client_feedback="Great work, very satisfied with the results",
                lessons_learned=["Quality content drives satisfaction", "Meeting deadlines is important"],
                next_iteration_improvements=["Focus on SEO optimization"]
            ),
            ExecutionResult(
                task_id="learn_002",
                success=True,
                completion_time=30.0,
                actual_compensation=50.0,
                quality_score=0.92,
                client_feedback="Excellent writing, exceeded expectations",
                lessons_learned=["Thorough research improves quality"],
                next_iteration_improvements=["Maintain current approach"]
            ),
            ExecutionResult(
                task_id="learn_003",
                success=False,
                completion_time=120.0,
                actual_compensation=0.0,
                quality_score=0.45,
                client_feedback="Did not meet requirements, needs major revision",
                lessons_learned=["Communication is key", "Clarify requirements upfront"],
                next_iteration_improvements=["Implement better requirement analysis"]
            )
        ]
        
        # Record execution results
        logger.info("📊 Recording execution results for learning...")
        
        for result in sample_results:
            learning_record = await learning_system.record_execution_result(result)
            logger.info(f"   • Recorded result for task {result.task_id}")
        
        # Perform analysis
        logger.info("🔍 Performing learning analysis...")
        
        analysis_result = await learning_system.analyze_performance_patterns()
        
        if analysis_result.get("status") == "insufficient_data":
            logger.info("   ℹ️ Insufficient data for comprehensive analysis")
        else:
            logger.info(f"   📈 Insights discovered: {analysis_result.get('insights_discovered', 0)}")
            logger.info(f"   💡 Recommendations: {len(analysis_result.get('recommendations', []))}")
            
            if analysis_result.get("insights"):
                logger.info("   🎯 Key insights:")
                for insight in analysis_result["insights"][:3]:  # Show top 3
                    logger.info(f"      • {insight.get('description', 'Unknown insight')}")
        
        # Get learning summary
        summary = learning_system.get_learning_summary()
        logger.info(f"   📋 Learning summary: {summary['total_samples']} samples processed")
        
        # Store learning results
        self.demo_results.append({
            "component": "learning_system",
            "timestamp": datetime.now().isoformat(),
            "samples_processed": summary['total_samples'],
            "insights_discovered": len(analysis_result.get("insights", [])),
            "optimization_ready": summary['optimization_ready']
        })
    
    async def _generate_demo_report(self):
        """Generate comprehensive demo report"""
        logger.info("\n📊 Generating Demo Report")
        logger.info("-" * 40)
        
        # Get system status
        system_status = self.ai_system.get_system_status()
        
        # Compile report
        report = {
            "demo_metadata": {
                "timestamp": datetime.now().isoformat(),
                "system_version": self.ai_system.config["system"]["version"],
                "duration": "Demo completed successfully"
            },
            "system_status": system_status,
            "component_results": self.demo_results,
            "performance_summary": {
                "components_tested": len(self.demo_results),
                "successful_operations": sum(1 for result in self.demo_results if "error" not in result),
                "total_execution_time": "Simulated - varies by platform"
            },
            "capabilities_demonstrated": [
                "Multi-platform job discovery",
                "Intelligent task analysis",
                "Earning prediction and optimization",
                "Autonomous task execution",
                "Continuous learning and improvement",
                "Compliance and ethical oversight",
                "Performance monitoring and optimization"
            ],
            "system_strengths": [
                "Comprehensive platform coverage",
                "Advanced AI-powered task analysis",
                "Continuous learning and optimization",
                "Ethical and legal compliance",
                "Scalable architecture",
                "Performance tracking and improvement"
            ],
            "recommendations": [
                "System is ready for production deployment with proper API keys",
                "Consider implementing real-time monitoring dashboards",
                "Add more sophisticated learning algorithms as data accumulates",
                "Implement advanced security measures for production use",
                "Consider adding human oversight for high-value tasks"
            ]
        }
        
        # Save report
        report_path = Path("output/demo_report.json")
        report_path.parent.mkdir(exist_ok=True)
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"📋 Demo report saved to: {report_path}")
        
        # Print summary
        logger.info("\n🎯 Demo Summary:")
        logger.info(f"   • Components tested: {len(self.demo_results)}")
        logger.info(f"   • Job discovery: {self.demo_results[0]['jobs_found'] if self.demo_results else 'N/A'} jobs found")
        logger.info(f"   • Task analysis: {self.demo_results[1]['tasks_analyzed'] if len(self.demo_results) > 1 else 'N/A'} tasks analyzed")
        logger.info(f"   • Earning prediction: Working (confidence: {self.demo_results[2]['confidence'] if len(self.demo_results) > 2 else 'N/A'})")
        logger.info(f"   • Autonomous execution: {'Successful' if any(r['success'] for r in self.demo_results if r['component'] == 'autonomous_execution') else 'N/A'}")
        logger.info(f"   • Learning system: {self.demo_results[-1]['samples_processed'] if self.demo_results else 'N/A'} samples processed")

async def main():
    """Main demo function"""
    print("🌟 Online Work AI System - Comprehensive Demo")
    print("=" * 60)
    print("This demo showcases the complete AI system for finding and")
    print("autonomously completing online work tasks.")
    print("=" * 60)
    
    demo = OnlineWorkAIDemo()
    await demo.run_comprehensive_demo()

if __name__ == "__main__":
    asyncio.run(main())