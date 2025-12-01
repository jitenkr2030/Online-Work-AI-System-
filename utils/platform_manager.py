"""
Platform Manager - Handles platform-specific operations and requirements
Manages interactions with different online work platforms
"""

import asyncio
import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
from pathlib import Path
import re

@dataclass
class PlatformCapability:
    """Platform capability definition"""
    platform_name: str
    ai_allowed: bool
    disclosure_required: bool
    max_automation: float
    rate_limits: Dict[str, int]  # requests per minute/hour
    authentication_required: bool
    special_requirements: List[str]
    prohibited_content: List[str]
    payout_methods: List[str]

@dataclass
class PlatformAction:
    """Action to perform on a platform"""
    action_type: str  # "apply", "submit", "communicate", "withdraw"
    task_id: str
    platform: str
    required_params: Dict[str, Any]
    priority: int
    deadline: Optional[datetime]

class PlatformManager:
    """
    Comprehensive platform management system for online work platforms
    """
    
    def __init__(self, config_path: Optional[str] = None):
        self.logger = logging.getLogger(__name__)
        
        # Load platform configurations
        self.platform_configs = self._initialize_platform_configs()
        
        # Platform capabilities database
        self.platform_capabilities = self._load_platform_capabilities()
        
        # Authentication tokens (encrypted storage would be needed in production)
        self.auth_tokens = {}
        
        # Rate limiting
        self.rate_limiters = {}
        self._initialize_rate_limiters()
        
        # Platform statistics
        self.platform_stats = {
            "requests_made": {},
            "success_rate": {},
            "average_response_time": {},
            "last_activity": {}
        }
        
        # Action queue
        self.action_queue = []
        self.processing_queue = False
        
        self.logger.info("Platform Manager initialized successfully")
    
    def _initialize_platform_configs(self) -> Dict[str, Any]:
        """Initialize platform-specific configurations"""
        return {
            "upwork": {
                "base_url": "https://www.upwork.com",
                "api_version": "v2",
                "rate_limits": {
                    "requests_per_hour": 1000,
                    "requests_per_minute": 100
                },
                "endpoints": {
                    "job_search": "/api/v3/proxy/jobs/",
                    "job_apply": "/api/v3/proxy/proposals/",
                    "profile": "/api/v3/proxy/profiles/self/",
                    "transactions": "/api/v3/proxy/transactions/"
                },
                "required_fields": ["title", "description", "budget", "skills"],
                "disclosure_required": True,
                "max_ai_involvement": 0.8
            },
            "fiverr": {
                "base_url": "https://www.fiverr.com",
                "rate_limits": {
                    "requests_per_hour": 2000,
                    "requests_per_minute": 200
                },
                "endpoints": {
                    "gig_search": "/api/v1/gigs/search",
                    "order_create": "/api/v1/orders/",
                    "user_profile": "/api/v1/users/current"
                },
                "required_fields": ["title", "description", "price", "category"],
                "disclosure_required": True,
                "max_ai_involvement": 0.7
            },
            "freelancer": {
                "base_url": "https://www.freelancer.com",
                "api_version": "v1",
                "rate_limits": {
                    "requests_per_hour": 1500,
                    "requests_per_minute": 150
                },
                "endpoints": {
                    "project_search": "/api/v1/projects/0/",
                    "bid_create": "/api/v1/projects/[id]/bids/",
                    "user_info": "/api/v1/users/"
                },
                "required_fields": ["title", "description", "budget", "skills"],
                "disclosure_required": True,
                "max_ai_involvement": 0.75
            },
            "mturk": {
                "base_url": "https://mturk.com",
                "api_version": "v1",
                "rate_limits": {
                    "requests_per_hour": 500,
                    "requests_per_minute": 50
                },
                "endpoints": {
                    "hit_search": "/mturk/browseaccept",
                    "assignment_submit": "/mturk/continue"
                },
                "required_fields": ["title", "description", "reward"],
                "disclosure_required": False,
                "max_ai_involvement": 0.0  # No AI allowed
            },
            "remoteok": {
                "base_url": "https://remoteok.io",
                "rate_limits": {
                    "requests_per_hour": 300,
                    "requests_per_minute": 30
                },
                "endpoints": {
                    "job_search": "/remote-dev-jobs"
                },
                "required_fields": ["title", "company", "location", "salary"],
                "disclosure_required": False,
                "max_ai_involvement": 1.0
            }
        }
    
    def _load_platform_capabilities(self) -> Dict[str, PlatformCapability]:
        """Load platform capabilities"""
        return {
            "upwork": PlatformCapability(
                platform_name="upwork",
                ai_allowed=True,
                disclosure_required=True,
                max_automation=0.8,
                rate_limits={"requests_per_hour": 1000, "requests_per_minute": 100},
                authentication_required=True,
                special_requirements=["profile_verification", "english_proficiency"],
                prohibited_content=["adult_content", "illegal_services", "trademark_infringement"],
                payout_methods=["paypal", "bank_transfer", "payoneer"]
            ),
            "fiverr": PlatformCapability(
                platform_name="fiverr",
                ai_allowed=True,
                disclosure_required=True,
                max_automation=0.7,
                rate_limits={"requests_per_hour": 2000, "requests_per_minute": 200},
                authentication_required=True,
                special_requirements=["seller_verification", "portfolio_required"],
                prohibited_content=["counterfeit_services", "duplicate_content", "fake_reviews"],
                payout_methods=["paypal", "bank_transfer", "fiverr_revenue_card"]
            ),
            "freelancer": PlatformCapability(
                platform_name="freelancer",
                ai_allowed=True,
                disclosure_required=True,
                max_automation=0.75,
                rate_limits={"requests_per_hour": 1500, "requests_per_minute": 150},
                authentication_required=True,
                special_requirements=["contest_requirements", "bid_deposit"],
                prohibited_content=["plagiarism", "spam_bids", "fake_profiles"],
                payout_methods=["paypal", "skrill", "bank_transfer"]
            ),
            "mturk": PlatformCapability(
                platform_name="mturk",
                ai_allowed=False,
                disclosure_required=False,
                max_automation=0.0,
                rate_limits={"requests_per_hour": 500, "requests_per_minute": 50},
                authentication_required=True,
                special_requirements=["human_verification", "ssn_verification"],
                prohibited_content=["automated_completion", "bot_usage", "duplicate_submissions"],
                payout_methods=["amazon_payments", "bank_transfer"]
            ),
            "remoteok": PlatformCapability(
                platform_name="remoteok",
                ai_allowed=True,
                disclosure_required=False,
                max_automation=1.0,
                rate_limits={"requests_per_hour": 300, "requests_per_minute": 30},
                authentication_required=False,
                special_requirements=["remote_work_only"],
                prohibited_content=["onsite_jobs", "fake_companies"],
                payout_methods=["various"]  # Depends on employer
            )
        }
    
    def _initialize_rate_limiters(self):
        """Initialize rate limiters for each platform"""
        for platform in self.platform_configs:
            self.rate_limiters[platform] = {
                "last_request": datetime.now(),
                "request_count": 0,
                "window_start": datetime.now()
            }
    
    async def supports_ai_execution(self, platform: str) -> bool:
        """Check if platform supports AI execution"""
        platform = platform.lower()
        capability = self.platform_capabilities.get(platform)
        
        if not capability:
            self.logger.warning(f"Unknown platform: {platform}")
            return False
        
        return capability.ai_allowed
    
    async def check_rate_limit(self, platform: str) -> bool:
        """Check if request is within rate limits"""
        platform = platform.lower()
        
        if platform not in self.rate_limiters:
            return True
        
        limiter = self.rate_limiters[platform]
        now = datetime.now()
        
        # Reset counter every hour
        if (now - limiter["window_start"]).total_seconds() > 3600:
            limiter["request_count"] = 0
            limiter["window_start"] = now
        
        # Get rate limits for platform
        platform_config = self.platform_configs.get(platform, {})
        rate_limits = platform_config.get("rate_limits", {})
        
        hourly_limit = rate_limits.get("requests_per_hour", 1000)
        minute_limit = rate_limits.get("requests_per_minute", 100)
        
        # Check hourly limit
        if limiter["request_count"] >= hourly_limit:
            self.logger.warning(f"Rate limit exceeded for {platform} (hourly)")
            return False
        
        # Check minute limit (simplified)
        minute_ago = now - timedelta(minutes=1)
        # In a real implementation, you'd track requests per minute more precisely
        if limiter["request_count"] >= minute_limit:
            self.logger.warning(f"Rate limit exceeded for {platform} (minute)")
            return False
        
        return True
    
    async def register_action(self, action: PlatformAction):
        """Register an action for platform execution"""
        self.action_queue.append(action)
        self.action_queue.sort(key=lambda x: (x.priority, x.deadline or datetime.max))
        
        # Start processing queue if not already running
        if not self.processing_queue:
            asyncio.create_task(self._process_action_queue())
    
    async def _process_action_queue(self):
        """Process queued actions"""
        self.processing_queue = True
        self.logger.info("Started processing action queue")
        
        try:
            while self.action_queue:
                # Get next action
                action = self.action_queue[0]
                
                # Check if ready to process
                if action.deadline and datetime.now() > action.deadline:
                    self.logger.warning(f"Action {action.action_type} missed deadline, skipping")
                    self.action_queue.pop(0)
                    continue
                
                # Check rate limits
                if not await self.check_rate_limit(action.platform):
                    # Wait and retry
                    await asyncio.sleep(60)  # Wait 1 minute
                    continue
                
                # Process action
                success = await self._execute_action(action)
                
                # Remove from queue if successful
                if success:
                    self.action_queue.pop(0)
                    self.logger.info(f"Successfully processed {action.action_type} action")
                else:
                    # Retry later
                    await asyncio.sleep(30)  # Wait 30 seconds before retry
                
                # Add delay between actions
                await asyncio.sleep(2)
        
        except Exception as e:
            self.logger.error(f"Error processing action queue: {str(e)}")
        
        finally:
            self.processing_queue = False
            self.logger.info("Finished processing action queue")
    
    async def _execute_action(self, action: PlatformAction) -> bool:
        """Execute a single action"""
        try:
            platform = action.platform.lower()
            
            if action.action_type == "apply":
                return await self._apply_to_job(action)
            elif action.action_type == "submit":
                return await self._submit_work(action)
            elif action.action_type == "communicate":
                return await self._communicate_with_client(action)
            elif action.action_type == "withdraw":
                return await self._withdraw_application(action)
            else:
                self.logger.error(f"Unknown action type: {action.action_type}")
                return False
        
        except Exception as e:
            self.logger.error(f"Error executing {action.action_type} action: {str(e)}")
            return False
    
    async def _apply_to_job(self, action: PlatformAction) -> bool:
        """Apply to a job on the platform"""
        platform = action.platform.lower()
        params = action.required_params
        
        # Simulate job application (in real implementation, would use actual APIs)
        self.logger.info(f"Applying to job on {platform}: {params.get('job_title', 'Unknown')}")
        
        # Update statistics
        await self._update_platform_stats(platform, "application", True)
        
        return True
    
    async def _submit_work(self, action: PlatformAction) -> bool:
        """Submit completed work"""
        platform = action.platform.lower()
        params = action.required_params
        
        # Simulate work submission
        self.logger.info(f"Submitting work on {platform}: {params.get('task_title', 'Unknown')}")
        
        # Update statistics
        await self._update_platform_stats(platform, "submission", True)
        
        return True
    
    async def _communicate_with_client(self, action: PlatformAction) -> bool:
        """Communicate with client"""
        platform = action.platform.lower()
        params = action.required_params
        
        # Simulate communication
        self.logger.info(f"Sending message on {platform}")
        
        # Update statistics
        await self._update_platform_stats(platform, "communication", True)
        
        return True
    
    async def _withdraw_application(self, action: PlatformAction) -> bool:
        """Withdraw application"""
        platform = action.platform.lower()
        
        # Simulate withdrawal
        self.logger.info(f"Withdrawing application on {platform}")
        
        # Update statistics
        await self._update_platform_stats(platform, "withdrawal", True)
        
        return True
    
    async def _update_platform_stats(self, platform: str, action_type: str, success: bool):
        """Update platform statistics"""
        if platform not in self.platform_stats["requests_made"]:
            self.platform_stats["requests_made"][platform] = 0
            self.platform_stats["success_rate"][platform] = 1.0
            self.platform_stats["average_response_time"][platform] = 0.0
            self.platform_stats["last_activity"][platform] = datetime.now()
        
        self.platform_stats["requests_made"][platform] += 1
        self.platform_stats["last_activity"][platform] = datetime.now()
        
        # Update success rate (simplified)
        # In real implementation, track actual successes vs failures
        if success:
            # Simulate high success rate for AI system
            current_rate = self.platform_stats["success_rate"][platform]
            self.platform_stats["success_rate"][platform] = (current_rate * 0.9) + 0.1
        else:
            current_rate = self.platform_stats["success_rate"][platform]
            self.platform_stats["success_rate"][platform] = current_rate * 0.9
    
    async def get_platform_compliance_requirements(self, platform: str) -> Dict[str, Any]:
        """Get compliance requirements for platform"""
        platform = platform.lower()
        capability = self.platform_capabilities.get(platform)
        
        if not capability:
            return {"error": f"Platform {platform} not found"}
        
        return {
            "ai_allowed": capability.ai_allowed,
            "disclosure_required": capability.disclosure_required,
            "max_automation": capability.max_automation,
            "authentication_required": capability.authentication_required,
            "special_requirements": capability.special_requirements,
            "prohibited_content": capability.prohibited_content
        }
    
    async def validate_job_application(self, platform: str, job_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate job application requirements"""
        platform = platform.lower()
        platform_config = self.platform_configs.get(platform)
        
        if not platform_config:
            return {"valid": False, "error": f"Platform {platform} not configured"}
        
        validation_result = {
            "valid": True,
            "missing_fields": [],
            "warnings": [],
            "recommendations": []
        }
        
        # Check required fields
        required_fields = platform_config.get("required_fields", [])
        for field in required_fields:
            if field not in job_data or not job_data[field]:
                validation_result["missing_fields"].append(field)
                validation_result["valid"] = False
        
        # Check content restrictions
        prohibited_content = self.platform_capabilities.get(platform)
        if prohibited_content:
            content_text = f"{job_data.get('title', '')} {job_data.get('description', '')}".lower()
            
            for prohibited in prohibited_content.prohibited_content:
                if prohibited.replace('_', ' ') in content_text:
                    validation_result["warnings"].append(f"Content may violate {platform} policies: {prohibited}")
        
        # Generate recommendations
        if validation_result["missing_fields"]:
            validation_result["recommendations"].append(f"Complete missing fields: {', '.join(validation_result['missing_fields'])}")
        
        if validation_result["warnings"]:
            validation_result["recommendations"].append("Review content to ensure platform compliance")
        
        return validation_result
    
    async def allows_ai_completion(self, platform: str) -> bool:
        """Check if platform allows AI completion"""
        platform = platform.lower()
        capability = self.platform_capabilities.get(platform)
        
        if not capability:
            return False
        
        return capability.ai_allowed
    
    async def get_required_disclosure(self, platform: str, task_type: str = "general") -> Optional[str]:
        """Get required disclosure text for platform"""
        platform = platform.lower()
        capability = self.platform_capabilities.get(platform)
        
        if not capability or not capability.disclosure_required:
            return None
        
        # Platform-specific disclosure templates
        disclosure_templates = {
            "upwork": "This work was completed with AI assistance and human oversight.",
            "fiverr": "AI tools were used in the delivery of this service.",
            "freelancer": "This project utilized AI assistance for enhanced efficiency."
        }
        
        return disclosure_templates.get(platform, "AI assistance was used in completing this work.")
    
    async def estimate_processing_time(self, platform: str, action_type: str) -> float:
        """Estimate processing time for platform action"""
        platform = platform.lower()
        
        # Platform-specific processing times (in seconds)
        processing_times = {
            "upwork": {
                "application": 30,
                "submission": 45,
                "communication": 15,
                "withdrawal": 20
            },
            "fiverr": {
                "application": 20,  # Usually instant for gigs
                "submission": 60,
                "communication": 10,
                "withdrawal": 30
            },
            "freelancer": {
                "application": 40,
                "submission": 50,
                "communication": 20,
                "withdrawal": 25
            },
            "mturk": {
                "application": 10,  # Usually instant
                "submission": 30,
                "communication": 15,
                "withdrawal": 15
            },
            "remoteok": {
                "application": 120,  # Usually application process
                "submission": 90,
                "communication": 30,
                "withdrawal": 60
            }
        }
        
        platform_times = processing_times.get(platform, {})
        return platform_times.get(action_type, 30)  # Default 30 seconds
    
    async def monitor_platform_health(self) -> Dict[str, Any]:
        """Monitor platform health and availability"""
        health_report = {
            "timestamp": datetime.now(),
            "platforms": {},
            "overall_status": "healthy",
            "issues": []
        }
        
        for platform in self.platform_configs:
            platform_health = await self._check_platform_health(platform)
            health_report["platforms"][platform] = platform_health
            
            if platform_health["status"] != "healthy":
                health_report["issues"].append(f"{platform}: {platform_health['issues']}")
        
        # Determine overall status
        if health_report["issues"]:
            health_report["overall_status"] = "degraded"
        
        return health_report
    
    async def _check_platform_health(self, platform: str) -> Dict[str, Any]:
        """Check health of individual platform"""
        platform = platform.lower()
        
        # Get recent activity
        last_activity = self.platform_stats["last_activity"].get(platform)
        now = datetime.now()
        
        if not last_activity:
            return {
                "status": "unknown",
                "last_activity": None,
                "issues": ["No recent activity"]
            }
        
        # Check for inactivity
        inactivity_duration = (now - last_activity).total_seconds()
        
        if inactivity_duration > 3600:  # 1 hour
            return {
                "status": "inactive",
                "last_activity": last_activity.isoformat(),
                "issues": ["Platform inactive for over 1 hour"]
            }
        
        # Check success rate
        success_rate = self.platform_stats["success_rate"].get(platform, 1.0)
        
        if success_rate < 0.8:
            return {
                "status": "degraded",
                "last_activity": last_activity.isoformat(),
                "success_rate": success_rate,
                "issues": ["Low success rate"]
            }
        
        return {
            "status": "healthy",
            "last_activity": last_activity.isoformat(),
            "success_rate": success_rate
        }
    
    async def optimize_platform_strategy(self, platform: str, performance_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate platform-specific optimization strategy"""
        platform = platform.lower()
        
        strategy = {
            "platform": platform,
            "recommendations": [],
            "priority_actions": [],
            "expected_improvements": {}
        }
        
        # Analyze performance data
        success_rate = performance_data.get("success_rate", 0.5)
        avg_response_time = performance_data.get("avg_response_time", 60)
        task_completion_rate = performance_data.get("task_completion_rate", 0.5)
        
        # Generate recommendations based on performance
        if success_rate < 0.7:
            strategy["recommendations"].append("Improve task selection criteria")
            strategy["priority_actions"].append("Review and enhance quality assurance processes")
            strategy["expected_improvements"]["success_rate"] = "Increase by 15-25%"
        
        if avg_response_time > 120:  # 2 minutes
            strategy["recommendations"].append("Optimize response automation")
            strategy["priority_actions"].append("Implement faster communication templates")
            strategy["expected_improvements"]["response_time"] = "Reduce by 30-40%"
        
        if task_completion_rate < 0.6:
            strategy["recommendations"].append("Focus on task types with higher completion rates")
            strategy["priority_actions"].append("Analyze failed completions for patterns")
            strategy["expected_improvements"]["completion_rate"] = "Increase by 20-30%"
        
        # Platform-specific optimizations
        platform_optimizations = {
            "upwork": [
                "Build stronger profile reputation",
                "Focus on long-term client relationships",
                "Leverage Upwork tests for skill verification"
            ],
            "fiverr": [
                "Create compelling gig descriptions",
                "Focus on fast delivery times",
                "Build strong portfolio with samples"
            ],
            "freelancer": [
                "Participate in contests to build reputation",
                "Focus on competitive pricing initially",
                "Maintain high completion rates"
            ]
        }
        
        platform_specific = platform_optimizations.get(platform, [])
        strategy["recommendations"].extend(platform_specific)
        
        return strategy
    
    def get_platform_summary(self) -> Dict[str, Any]:
        """Get comprehensive platform management summary"""
        return {
            "configured_platforms": list(self.platform_configs.keys()),
            "supported_platforms": [cap.platform_name for cap in self.platform_capabilities.values()],
            "statistics": self.platform_stats,
            "queue_status": {
                "actions_in_queue": len(self.action_queue),
                "processing": self.processing_queue
            },
            "rate_limiting": {
                platform: {
                    "requests_made": self.rate_limiters[platform]["request_count"],
                    "window_reset": self.rate_limiters[platform]["window_start"].isoformat()
                }
                for platform in self.rate_limiters
            },
            "system_status": "operational"
        }