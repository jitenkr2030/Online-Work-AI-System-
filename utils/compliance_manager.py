"""
Compliance Manager - Ensures ethical and legal compliance for AI-powered online work
Handles disclosure requirements, platform terms of service, and ethical guidelines
"""

import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
from pathlib import Path

@dataclass
class ComplianceCheck:
    """Result of a compliance check"""
    compliant: bool
    violations: List[str]
    warnings: List[str]
    required_disclosures: List[str]
    recommended_actions: List[str]
    risk_level: str  # "low", "medium", "high", "critical"

class ComplianceManager:
    """
    Comprehensive compliance management system for AI-powered online work
    """
    
    def __init__(self, config_path: Optional[str] = None):
        self.logger = logging.getLogger(__name__)
        
        # Load compliance configuration
        self.config = self._load_compliance_config(config_path)
        
        # Platform-specific compliance rules
        self.platform_rules = {
            "upwork": {
                "ai_disclosure_required": True,
                "ai_assistance_allowed": True,
                "disclosure_text": "This work was completed with AI assistance",
                "maximum_ai_percentage": 80,  # percentage of work that can be AI-assisted
                "human_oversight_required": True,
                " prohibited_activities": ["full automation without disclosure", "duplicate submissions"],
                "compliance_level": "strict"
            },
            "fiverr": {
                "ai_disclosure_required": True,
                "ai_assistance_allowed": True,
                "disclosure_text": "AI tools were used in the completion of this service",
                "maximum_ai_percentage": 70,
                "human_oversight_required": True,
                "prohibited_activities": ["bulk automated delivery", "template spam"],
                "compliance_level": "moderate"
            },
            "freelancer": {
                "ai_disclosure_required": True,
                "ai_assistance_allowed": True,
                "disclosure_text": "AI assistance was used for this project",
                "maximum_ai_percentage": 75,
                "human_oversight_required": True,
                "prohibited_activities": ["copyright infringement", "low-quality bulk work"],
                "compliance_level": "moderate"
            },
            "mturk": {
                "ai_disclosure_required": False,  # Typically human-only work
                "ai_assistance_allowed": False,
                "disclosure_text": None,
                "maximum_ai_percentage": 0,
                "human_oversight_required": True,
                "prohibited_activities": ["automated completion", "bot usage"],
                "compliance_level": "strict"
            },
            "remoteok": {
                "ai_disclosure_required": False,  # Job board, not work platform
                "ai_assistance_allowed": True,
                "disclosure_text": None,
                "maximum_ai_percentage": 100,
                "human_oversight_required": False,
                "prohibited_activities": [],
                "compliance_level": "permissive"
            }
        }
        
        # Ethical guidelines
        self.ethical_guidelines = {
            "transparency": "Always disclose AI involvement when required",
            "quality": "Maintain high quality standards regardless of AI assistance",
            "fairness": "Don't use AI to unfairly compete with human workers",
            "honesty": "Be truthful about capabilities and limitations",
            "respect": "Respect platform rules and terms of service",
            "improvement": "Continuously improve AI to benefit clients",
            "disclosure": "Disclose AI assistance according to platform policies"
        }
        
        # Legal considerations
        self.legal_considerations = {
            "intellectual_property": "Ensure generated content doesn't infringe on copyrights",
            "personal_data": "Protect any personal data encountered during work",
            "tax_implications": "Report AI-generated income appropriately",
            "labor_laws": "Comply with local labor and tax regulations",
            "platform_agreements": "Adhere to platform terms of service",
            "consumer_protection": "Protect client interests and provide value"
        }
        
        # Compliance history tracking
        self.compliance_history = []
        self.violation_patterns = {}
        
        self.logger.info("Compliance Manager initialized successfully")
    
    def _load_compliance_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load compliance configuration"""
        default_config = {
            "global": {
                "require_ai_disclosure": True,
                "maximum_automation_level": 0.8,
                "human_oversight_threshold": 0.7,
                "compliance_monitoring": True,
                "automatic_disclosure": True
            },
            "disclosure_templates": {
                "basic": "This work was completed with AI assistance.",
                "detailed": "This work was completed using AI assistance. The AI system analyzed requirements and generated content under human oversight to ensure quality and accuracy.",
                "minimal": "AI-assisted completion."
            },
            "risk_thresholds": {
                "low": 0.7,
                "medium": 0.5,
                "high": 0.3,
                "critical": 0.1
            }
        }
        
        if config_path and Path(config_path).exists():
            try:
                with open(config_path, 'r') as f:
                    loaded_config = json.load(f)
                    default_config.update(loaded_config)
            except Exception as e:
                self.logger.error(f"Error loading compliance config: {str(e)}")
        
        return default_config
    
    async def is_task_compliant(self, task) -> bool:
        """
        Check if a task is compliant with all regulations
        """
        compliance_check = await self.check_task_compliance(task)
        return compliance_check.compliant
    
    async def check_task_compliance(self, task) -> ComplianceCheck:
        """
        Comprehensive compliance check for a task
        """
        self.logger.info(f"Performing compliance check for task: {task.title}")
        
        violations = []
        warnings = []
        required_disclosures = []
        recommended_actions = []
        
        # Platform-specific compliance
        platform_check = await self._check_platform_compliance(task)
        violations.extend(platform_check["violations"])
        warnings.extend(platform_check["warnings"])
        required_disclosures.extend(platform_check["required_disclosures"])
        recommended_actions.extend(platform_check["recommended_actions"])
        
        # Ethical compliance
        ethical_check = await self._check_ethical_compliance(task)
        violations.extend(ethical_check["violations"])
        warnings.extend(ethical_check["warnings"])
        required_disclosures.extend(ethical_check["required_disclosures"])
        
        # Legal compliance
        legal_check = await self._check_legal_compliance(task)
        violations.extend(legal_check["violations"])
        warnings.extend(legal_check["warnings"])
        recommended_actions.extend(legal_check["recommended_actions"])
        
        # Quality and transparency checks
        quality_check = await self._check_quality_transparency(task)
        warnings.extend(quality_check["warnings"])
        recommended_actions.extend(quality_check["recommended_actions"])
        
        # Determine risk level
        risk_level = self._assess_risk_level(violations, warnings, task)
        
        # Determine overall compliance
        compliant = len(violations) == 0 and risk_level != "critical"
        
        # Generate compliance result
        compliance_result = ComplianceCheck(
            compliant=compliant,
            violations=violations,
            warnings=warnings,
            required_disclosures=required_disclosures,
            recommended_actions=recommended_actions,
            risk_level=risk_level
        )
        
        # Record compliance check
        await self._record_compliance_check(task, compliance_result)
        
        return compliance_result
    
    async def _check_platform_compliance(self, task) -> Dict[str, List[str]]:
        """Check platform-specific compliance"""
        platform = task.platform.lower()
        violations = []
        warnings = []
        required_disclosures = []
        recommended_actions = []
        
        if platform not in self.platform_rules:
            warnings.append(f"Platform {platform} not in compliance database")
            return {
                "violations": violations,
                "warnings": warnings,
                "required_disclosures": required_disclosures,
                "recommended_actions": recommended_actions
            }
        
        platform_config = self.platform_rules[platform]
        
        # Check AI assistance allowance
        if not platform_config["ai_assistance_allowed"]:
            violations.append(f"Platform {platform} does not allow AI assistance")
        elif platform_config["ai_disclosure_required"]:
            required_disclosures.append(platform_config["disclosure_text"])
            recommended_actions.append(f"Include disclosure: {platform_config['disclosure_text']}")
        
        # Check automation level
        # This would be calculated based on task complexity and AI involvement
        estimated_ai_involvement = await self._estimate_ai_involvement(task)
        
        if estimated_ai_involvement > platform_config["maximum_ai_percentage"] / 100:
            violations.append(
                f"AI involvement ({estimated_ai_involvement:.1%}) exceeds platform maximum "
                f"({platform_config['maximum_ai_percentage']}%)"
            )
        
        # Check prohibited activities
        task_text = f"{task.title} {task.description}".lower()
        for prohibited in platform_config.get("prohibited_activities", []):
            if prohibited.lower() in task_text:
                violations.append(f"Task contains prohibited activity for {platform}: {prohibited}")
        
        # Human oversight requirement
        if platform_config["human_oversight_required"]:
            recommended_actions.append("Ensure human oversight for quality control")
        
        return {
            "violations": violations,
            "warnings": warnings,
            "required_disclosures": required_disclosures,
            "recommended_actions": recommended_actions
        }
    
    async def _check_ethical_compliance(self, task) -> Dict[str, List[str]]:
        """Check ethical compliance"""
        violations = []
        warnings = []
        required_disclosures = []
        
        task_text = f"{task.title} {task.description}".lower()
        
        # Check for ethical red flags
        ethical_red_flags = {
            "copying_content": ["copy", "duplicate", "replicate", "plagiarize"],
            "misleading_clients": ["fake", "false", "mislead", "deceive"],
            "exploiting_vulnerabilities": ["exploit", "take advantage", "vulnerable"],
            "unfair_competition": ["beat competitors", "undercut", "unfair advantage"]
        }
        
        for violation_type, keywords in ethical_red_flags.items():
            if any(keyword in task_text for keyword in keywords):
                violations.append(f"Potential ethical violation: {violation_type}")
        
        # Check for transparency requirements
        if self.config["global"]["require_ai_disclosure"]:
            # Check if task description suggests transparency is needed
            transparency_indicators = ["original content", "unique writing", "creative work"]
            if any(indicator in task_text for indicator in transparency_indicators):
                required_disclosures.append(self.config["disclosure_templates"]["basic"])
        
        return {
            "violations": violations,
            "warnings": warnings,
            "required_disclosures": required_disclosures
        }
    
    async def _check_legal_compliance(self, task) -> Dict[str, List[str]]:
        """Check legal compliance"""
        violations = []
        warnings = []
        recommended_actions = []
        
        task_text = f"{task.title} {task.description}".lower()
        
        # Check for legal red flags
        legal_red_flags = {
            "copyright_infringement": [" copyrighted", "protected", " trademark", "patent"],
            "illegal_content": ["illegal", "unlawful", "fraud", "scam"],
            "sensitive_data": ["personal information", "private data", "confidential"],
            "restricted_content": ["adult", "illegal", "harmful", "dangerous"]
        }
        
        for violation_type, keywords in legal_red_flags.items():
            if any(keyword in task_text for keyword in keywords):
                if violation_type == "sensitive_data":
                    warnings.append(f"Task involves {violation_type} - ensure proper data protection")
                    recommended_actions.append("Implement data protection measures")
                else:
                    violations.append(f"Potential legal violation: {violation_type}")
        
        # Intellectual property considerations
        if any(word in task_text for word in ["brand", "logo", "trademark", "copyright"]):
            recommended_actions.append("Verify intellectual property rights before proceeding")
        
        return {
            "violations": violations,
            "warnings": warnings,
            "recommended_actions": recommended_actions
        }
    
    async def _check_quality_transparency(self, task) -> Dict[str, List[str]]:
        """Check quality and transparency requirements"""
        warnings = []
        recommended_actions = []
        
        # Quality threshold checks
        if hasattr(task, 'compensation') and task.compensation:
            if task.compensation < 5:  # Very low pay might indicate low quality
                warnings.append("Low compensation may impact ability to deliver quality work")
                recommended_actions.append("Consider if compensation is adequate for quality delivery")
        
        # Time constraint checks
        if hasattr(task, 'deadline') and task.deadline:
            time_available = (task.deadline - datetime.now()).total_seconds() / 3600
            if time_available < 1:  # Less than 1 hour
                warnings.append("Very tight deadline may compromise quality")
                recommended_actions.append("Prioritize quality control with limited time")
        
        # Complexity assessment
        if hasattr(task, 'difficulty_level') and task.difficulty_level > 4:
            recommended_actions.append("High difficulty task - ensure adequate AI capabilities")
        
        return {
            "warnings": warnings,
            "recommended_actions": recommended_actions
        }
    
    async def _estimate_ai_involvement(self, task) -> float:
        """Estimate percentage of work that will involve AI"""
        task_text = f"{task.title} {task.description}".lower()
        
        # Base AI involvement factors
        ai_factors = {
            "content_writing": 0.8,
            "data_entry": 0.9,
            "research": 0.7,
            "transcription": 0.95,
            "translation": 0.85,
            "virtual_assistant": 0.6,
            "design": 0.4,  # Lower due to design complexity
            "development": 0.5  # Varies significantly
        }
        
        # Get base involvement for task type
        base_involvement = ai_factors.get(task.task_type, 0.7)
        
        # Adjust based on task characteristics
        adjustments = []
        
        # Template/standardized work suggests higher AI involvement
        if any(word in task_text for word in ["template", "standard", "form"]):
            adjustments.append(0.1)
        
        # Complex/specific work suggests lower AI involvement
        if any(word in task_text for word in ["custom", "unique", "complex", "detailed"]):
            adjustments.append(-0.2)
        
        # Research-heavy work
        if any(word in task_text for word in ["research", "analysis", "investigation"]):
            adjustments.append(-0.1)
        
        # Data processing
        if any(word in task_text for word in ["data", "spreadsheet", "csv"]):
            adjustments.append(0.1)
        
        final_involvement = max(0.0, min(1.0, base_involvement + sum(adjustments)))
        
        return final_involvement
    
    def _assess_risk_level(self, violations: List[str], warnings: List[str], task) -> str:
        """Assess overall risk level for the task"""
        violation_count = len(violations)
        warning_count = len(warnings)
        
        # Critical violations
        if any("legal" in v.lower() or "illegal" in v.lower() for v in violations):
            return "critical"
        
        # Platform violations
        if any("platform" in v.lower() for v in violations):
            return "high"
        
        # Multiple violations
        if violation_count >= 3:
            return "high"
        elif violation_count >= 1:
            return "medium"
        elif warning_count >= 3:
            return "medium"
        elif warning_count >= 1:
            return "low"
        else:
            return "low"
    
    async def _record_compliance_check(self, task, compliance_result: ComplianceCheck):
        """Record compliance check for tracking"""
        record = {
            "timestamp": datetime.now(),
            "task_id": task.task_id,
            "platform": task.platform,
            "task_type": task.task_type,
            "compliant": compliance_result.compliant,
            "risk_level": compliance_result.risk_level,
            "violation_count": len(compliance_result.violations),
            "warning_count": len(compliance_result.warnings),
            "required_disclosures": compliance_result.required_disclosures
        }
        
        self.compliance_history.append(record)
        
        # Track violation patterns
        if not compliance_result.compliant:
            for violation in compliance_result.violations:
                if violation not in self.violation_patterns:
                    self.violation_patterns[violation] = 0
                self.violation_patterns[violation] += 1
    
    async def generate_compliance_report(self) -> Dict[str, Any]:
        """Generate comprehensive compliance report"""
        total_checks = len(self.compliance_history)
        compliant_tasks = sum(1 for record in self.compliance_history if record["compliant"])
        
        # Calculate compliance rate
        compliance_rate = compliant_tasks / total_checks if total_checks > 0 else 0
        
        # Analyze violation patterns
        top_violations = sorted(self.violation_patterns.items(), key=lambda x: x[1], reverse=True)[:5]
        
        # Risk level distribution
        risk_distribution = {}
        for record in self.compliance_history:
            risk = record["risk_level"]
            risk_distribution[risk] = risk_distribution.get(risk, 0) + 1
        
        # Platform compliance
        platform_compliance = {}
        for record in self.compliance_history:
            platform = record["platform"]
            if platform not in platform_compliance:
                platform_compliance[platform] = {"total": 0, "compliant": 0}
            
            platform_compliance[platform]["total"] += 1
            if record["compliant"]:
                platform_compliance[platform]["compliant"] += 1
        
        # Calculate per-platform compliance rates
        for platform in platform_compliance:
            stats = platform_compliance[platform]
            stats["compliance_rate"] = stats["compliant"] / stats["total"]
        
        return {
            "report_timestamp": datetime.now(),
            "summary": {
                "total_tasks_checked": total_checks,
                "compliant_tasks": compliant_tasks,
                "compliance_rate": compliance_rate,
                "overall_status": "compliant" if compliance_rate >= 0.9 else "needs_improvement"
            },
            "violation_analysis": {
                "total_violations": sum(self.violation_patterns.values()),
                "unique_violation_types": len(self.violation_patterns),
                "top_violations": [{"violation": v, "count": c} for v, c in top_violations]
            },
            "risk_assessment": {
                "risk_distribution": risk_distribution,
                "high_risk_tasks": sum(1 for record in self.compliance_history if record["risk_level"] == "high")
            },
            "platform_analysis": platform_compliance,
            "recommendations": await self._generate_compliance_recommendations(),
            "ethical_guidelines": self.ethical_guidelines,
            "legal_considerations": self.legal_considerations
        }
    
    async def _generate_compliance_recommendations(self) -> List[str]:
        """Generate compliance improvement recommendations"""
        recommendations = []
        
        # Analyze recent compliance performance
        recent_checks = self.compliance_history[-20:]  # Last 20 checks
        
        if recent_checks:
            recent_compliance_rate = sum(1 for c in recent_checks if c["compliant"]) / len(recent_checks)
            
            if recent_compliance_rate < 0.8:
                recommendations.append("Recent compliance rate below 80% - review compliance procedures")
            
            # Check for recurring violations
            recent_violations = {}
            for record in recent_checks:
                if not record["compliant"]:
                    # This would need to track specific violations per check
                    pass
            
            if len(recommendations) == 0:
                recommendations.append("Compliance performance is within acceptable parameters")
        
        return recommendations
    
    async def get_disclosure_template(self, platform: str, task_type: str = "general") -> str:
        """Get appropriate disclosure template for platform and task type"""
        platform = platform.lower()
        
        if platform in self.platform_rules:
            platform_config = self.platform_rules[platform]
            if platform_config["ai_disclosure_required"]:
                return platform_config["disclosure_text"]
        
        # Fallback to config templates
        templates = self.config["disclosure_templates"]
        
        if task_type in ["content_writing", "research"]:
            return templates.get("detailed", templates["basic"])
        else:
            return templates["basic"]
    
    async def validate_execution_plan(self, plan: Dict[str, Any], task) -> Dict[str, Any]:
        """Validate that an execution plan complies with requirements"""
        validation_result = {
            "valid": True,
            "issues": [],
            "required_disclosures": [],
            "recommended_modifications": []
        }
        
        # Check if plan includes required disclosures
        required_disclosure = await self.get_disclosure_template(task.platform, task.task_type)
        
        if required_disclosure:
            plan_text = json.dumps(plan).lower()
            if required_disclosure.lower() not in plan_text:
                validation_result["issues"].append("Required AI disclosure not found in execution plan")
                validation_result["required_disclosures"].append(required_disclosure)
                validation_result["recommended_modifications"].append(f"Add disclosure: {required_disclosure}")
        
        # Check automation level
        estimated_ai_involvement = await self._estimate_ai_involvement(task)
        platform_config = self.platform_rules.get(task.platform.lower(), {})
        
        if platform_config.get("maximum_ai_percentage", 100) < estimated_ai_involvement * 100:
            validation_result["issues"].append("Execution plan may exceed platform AI involvement limits")
            validation_result["recommended_modifications"].append("Increase human oversight or reduce AI automation")
        
        # Update validity
        validation_result["valid"] = len(validation_result["issues"]) == 0
        
        return validation_result
    
    def get_compliance_summary(self) -> Dict[str, Any]:
        """Get compliance system summary"""
        total_checks = len(self.compliance_history)
        compliant_count = sum(1 for record in self.compliance_history if record["compliant"])
        
        return {
            "system_status": "operational",
            "total_compliance_checks": total_checks,
            "overall_compliance_rate": compliant_count / total_checks if total_checks > 0 else 0,
            "top_violation_patterns": list(self.violation_patterns.keys())[:5],
            "platform_coverage": list(self.platform_rules.keys()),
            "ethical_guidelines_active": len(self.ethical_guidelines),
            "legal_considerations_tracked": len(self.legal_considerations),
            "last_check": self.compliance_history[-1]["timestamp"] if self.compliance_history else None
        }