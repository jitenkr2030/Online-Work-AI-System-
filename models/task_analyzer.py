"""
Task Analyzer - AI system for analyzing and understanding work tasks
Determines suitability for AI completion and estimates execution requirements
"""

import re
import json
from typing import Dict, List, Any, Tuple
from datetime import datetime
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import logging

class TaskAnalyzer:
    """
    Advanced AI system for analyzing work tasks and determining AI suitability
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # AI suitability indicators
        self.ai_friendly_keywords = [
            "data entry", "copy paste", "content writing", "blog post",
            "article writing", "web research", "online research", "data collection",
            "social media content", "product descriptions", "image editing",
            "video editing", "transcription", "translation", "proofreading",
            "seo writing", "email writing", "newsletter writing", "script writing",
            "content creation", "research assistant", "virtual assistant",
            "admin support", "customer service", "technical writing",
            "resume writing", "cover letter", "business writing"
        ]
        
        self.human_required_keywords = [
            "in-person meeting", "phone call", "video call", "live presentation",
            "physical delivery", "hand delivery", "site visit", "field work",
            "face-to-face", "personal interaction", "real-time response",
            "immediate availability", "live chat support"
        ]
        
        # Difficulty assessment keywords
        self.difficulty_indicators = {
            "beginner": ["simple", "easy", "basic", "entry level", "no experience"],
            "intermediate": ["some experience", "intermediate", "moderate", "moderate skills"],
            "advanced": ["expert", "advanced", "complex", "specialized", "professional"],
            "expert": ["phd", "doctorate", "10+ years", "senior level", "architect"]
        }
        
        # Compensation analysis patterns
        self.compensation_patterns = {
            "fixed_price": r"\$(\d+(?:\.\d{2})?)",
            "hourly": r"(\d+(?:\.\d{2})?)\s*\$/hour",
            "daily": r"(\d+(?:\.\d{2})?)\s*\$/day",
            "project": r"project.*?\$(\d+(?:\.\d{2})?)"
        }
        
        # Initialize ML models
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.suitability_classifier = RandomForestClassifier(n_estimators=100)
        self.difficulty_classifier = RandomForestClassifier(n_estimators=100)
        self.scaler = StandardScaler()
        
        # Task type classification
        self.task_types = [
            "data_entry", "content_writing", "design", "development",
            "research", "translation", "transcription", "virtual_assistant",
            "social_media", "seo", "customer_service", "admin", "other"
        ]
        
        # Performance tracking
        self.analysis_history = []
        
    async def analyze_task(self, task) -> Dict[str, Any]:
        """
        Comprehensive analysis of a work task
        """
        analysis_start = datetime.now()
        
        # Extract text content for analysis
        task_text = self._extract_task_text(task)
        
        # Core analysis components
        suitability_score = await self._assess_ai_suitability(task_text, task)
        difficulty_level = await self._assess_difficulty(task_text, task)
        time_estimate = await self._estimate_completion_time(task_text, task)
        skill_requirements = await self._identify_skills_required(task_text, task)
        compensation_analysis = await self._analyze_compensation(task, task_text)
        
        # Risk assessment
        risk_factors = await self._assess_risk_factors(task, task_text)
        
        # Platform-specific considerations
        platform_compliance = await self._check_platform_compliance(task.platform)
        
        # Generate recommendation
        recommendation = await self._generate_recommendation(
            suitability_score, difficulty_level, risk_factors, platform_compliance
        )
        
        analysis_result = {
            "task_id": task.task_id,
            "analysis_timestamp": analysis_start,
            "processing_time": (datetime.now() - analysis_start).total_seconds(),
            
            # Suitability Analysis
            "ai_suitable": suitability_score["suitable"],
            "suitability_score": suitability_score["score"],
            "suitability_reasons": suitability_score["reasons"],
            
            # Complexity Assessment
            "difficulty_level": difficulty_level["level"],
            "difficulty_score": difficulty_level["score"],
            "complexity_factors": difficulty_level["factors"],
            
            # Time and Resource Estimates
            "estimated_time_minutes": time_estimate["minutes"],
            "time_confidence": time_estimate["confidence"],
            "time_factors": time_estimate["factors"],
            
            # Skills and Requirements
            "skills_required": skill_requirements["skills"],
            "skill_confidence": skill_requirements["confidence"],
            "missing_skills": skill_requirements["missing"],
            
            # Financial Analysis
            "compensation_type": compensation_analysis["type"],
            "hourly_rate_estimate": compensation_analysis["hourly_rate"],
            "profitability_score": compensation_analysis["profitability"],
            "market_comparison": compensation_analysis["market_position"],
            
            # Risk and Compliance
            "risk_factors": risk_factors,
            "platform_compliant": platform_compliance["compliant"],
            "compliance_issues": platform_compliance["issues"],
            
            # Final Recommendation
            "priority_score": recommendation["priority_score"],
            "recommended_action": recommendation["action"],
            "requires_human_oversight": recommendation["human_oversight"],
            "auto_execution_recommended": recommendation["auto_execute"],
            "explanation": recommendation["explanation"]
        }
        
        # Store analysis for learning
        self.analysis_history.append(analysis_result)
        
        return analysis_result
    
    def _extract_task_text(self, task) -> str:
        """Extract and combine all text content for analysis"""
        text_parts = [
            task.title,
            task.description,
            " ".join(task.requirements),
            task.task_type,
            " ".join(task.skills_required)
        ]
        return " ".join(filter(None, text_parts)).lower()
    
    async def _assess_ai_suitability(self, task_text: str, task) -> Dict[str, Any]:
        """Assess if the task is suitable for AI completion"""
        score = 0.0
        reasons = []
        
        # Check for AI-friendly keywords
        ai_friendly_matches = sum(1 for keyword in self.ai_friendly_keywords 
                                 if keyword in task_text)
        ai_score = ai_friendly_matches / len(self.ai_friendly_keywords)
        score += ai_score * 0.3
        
        if ai_friendly_matches > 0:
            reasons.append(f"Contains {ai_friendly_matches} AI-friendly keywords")
        
        # Check for human-required elements
        human_required_matches = sum(1 for keyword in self.human_required_keywords 
                                   if keyword in task_text)
        if human_required_matches > 0:
            score -= (human_required_matches / len(self.human_required_keywords)) * 0.4
            reasons.append(f"Contains {human_required_matches} human-required indicators")
        
        # Task type analysis
        if task.task_type in ["data_entry", "content_writing", "research", "transcription"]:
            score += 0.2
            reasons.append("Task type well-suited for AI")
        
        # Check for specific skills that AI can handle
        ai_skills = ["writing", "research", "data analysis", "content creation", 
                    "transcription", "translation", "proofreading"]
        skill_matches = sum(1 for skill in ai_skills if skill in task_text)
        score += (skill_matches / len(ai_skills)) * 0.2
        
        if skill_matches > 0:
            reasons.append(f"AI-compatible skills identified: {skill_matches}")
        
        # Platform considerations
        if task.platform in ["upwork", "fiverr", "freelancer"]:
            # These platforms generally allow AI assistance
            score += 0.1
            reasons.append("Platform allows AI assistance")
        
        # Normalize score to 0-1 range
        score = max(0, min(1, score))
        
        suitable = score > 0.6  # Threshold for AI suitability
        
        return {
            "suitable": suitable,
            "score": score,
            "reasons": reasons
        }
    
    async def _assess_difficulty(self, task_text: str, task) -> Dict[str, Any]:
        """Assess task difficulty level"""
        score = 0.0
        factors = []
        
        # Keyword-based difficulty assessment
        for level, keywords in self.difficulty_indicators.items():
            matches = sum(1 for keyword in keywords if keyword in task_text)
            if matches > 0:
                level_scores = {"beginner": 1, "intermediate": 2, "advanced": 3, "expert": 4}
                score = level_scores[level]
                factors.append(f"{level} keywords found: {matches}")
        
        # Compensation-based difficulty (higher pay often = higher difficulty)
        if hasattr(task, 'compensation') and task.compensation:
            if task.compensation > 100:  # High-paying tasks tend to be more difficult
                score += 0.5
                factors.append("High compensation indicates advanced difficulty")
            elif task.compensation < 20:  # Low pay often = simple tasks
                score -= 0.3
                factors.append("Low compensation suggests basic difficulty")
        
        # Time estimate factors
        if hasattr(task, 'estimated_time') and task.estimated_time:
            if task.estimated_time > 480:  # 8+ hours suggests high difficulty
                score += 0.7
            elif task.estimated_time < 60:  # Under 1 hour suggests low difficulty
                score -= 0.4
        
        # Normalize and classify
        score = max(1, min(5, score))
        
        if score <= 1.5:
            level = "beginner"
        elif score <= 2.5:
            level = "intermediate"
        elif score <= 3.5:
            level = "advanced"
        else:
            level = "expert"
        
        return {
            "level": level,
            "score": score,
            "factors": factors
        }
    
    async def _estimate_completion_time(self, task_text: str, task) -> Dict[str, Any]:
        """Estimate task completion time"""
        factors = []
        
        # Base time from task estimate if available
        if hasattr(task, 'estimated_time') and task.estimated_time:
            base_time = task.estimated_time
            factors.append(f"Platform estimate: {base_time} minutes")
        else:
            base_time = 120  # Default 2 hours
        
        # Adjust based on task characteristics
        time_multiplier = 1.0
        
        # Content writing tasks
        if any(word in task_text for word in ["article", "blog", "content", "writing"]):
            word_count_indicators = re.findall(r'(\d+)\s*words?', task_text)
            if word_count_indicators:
                target_words = int(word_count_indicators[0])
                # Estimate: 100-200 words per minute for AI
                ai_writing_speed = 150  # words per minute
                estimated_time = target_words / ai_writing_speed * 60  # convert to minutes
                time_multiplier = estimated_time / base_time
                factors.append(f"Writing task: {target_words} words = {estimated_time:.0f} minutes")
        
        # Data entry tasks
        elif any(word in task_text for word in ["data entry", "csv", "excel", "spreadsheet"]):
            # Estimate based on data points
            data_indicators = re.findall(r'(\d+)\s*(records?|entries?|rows?)', task_text)
            if data_indicators:
                records = int(data_indicators[0])
                ai_data_speed = 1000  # records per hour
                estimated_time = (records / ai_data_speed) * 60
                time_multiplier = estimated_time / base_time
                factors.append(f"Data entry: {records} records = {estimated_time:.0f} minutes")
        
        # Research tasks
        elif any(word in task_text for word in ["research", "investigation", "analysis"]):
            time_multiplier *= 1.5
            factors.append("Research complexity factor applied")
        
        # Final time calculation
        estimated_minutes = base_time * time_multiplier
        
        return {
            "minutes": estimated_minutes,
            "confidence": 0.7,  # Moderate confidence in AI estimates
            "factors": factors
        }
    
    async def _identify_skills_required(self, task_text: str, task) -> Dict[str, Any]:
        """Identify required skills for the task"""
        skills = []
        confidence = 0.0
        
        # Define skill categories and their indicators
        skill_categories = {
            "writing": ["writing", "content", "article", "blog", "copywriting"],
            "research": ["research", "investigation", "analysis", "data collection"],
            "design": ["design", "graphic", "visual", "branding", "logo"],
            "development": ["coding", "programming", "development", "website", "app"],
            "data_analysis": ["data", "excel", "spreadsheet", "analytics", "statistics"],
            "social_media": ["social media", "facebook", "twitter", "instagram", "marketing"],
            "translation": ["translation", "language", "bilingual"],
            "transcription": ["transcription", "audio", "video", "speech"]
        }
        
        for skill, keywords in skill_categories.items():
            if any(keyword in task_text for keyword in keywords):
                skills.append(skill)
        
        # Check platform-specific requirements
        if hasattr(task, 'requirements') and task.requirements:
            for req in task.requirements:
                if req.lower() not in task_text:
                    skills.append(req.lower())
        
        # Calculate confidence based on skill clarity
        confidence = min(1.0, len(skills) * 0.2)
        
        return {
            "skills": skills,
            "confidence": confidence,
            "missing": []  # Could be expanded to identify gaps
        }
    
    async def _analyze_compensation(self, task, task_text: str) -> Dict[str, Any]:
        """Analyze compensation and profitability"""
        compensation_type = "unknown"
        hourly_rate = 0.0
        profitability = 0.0
        
        # Extract compensation information
        if hasattr(task, 'compensation') and task.compensation:
            # Extract compensation type from description
            for comp_type, pattern in self.compensation_patterns.items():
                if re.search(pattern, task_text.lower()):
                    compensation_type = comp_type
                    break
            
            # Calculate hourly rate if possible
            if hasattr(task, 'estimated_time') and task.estimated_time:
                hourly_rate = task.compensation / (task.estimated_time / 60)
            else:
                hourly_rate = task.compensation / 2  # Assume 2 hours if unknown
            
            # Assess profitability (higher hourly rate = more profitable)
            if hourly_rate >= 50:
                profitability = 1.0
            elif hourly_rate >= 25:
                profitability = 0.8
            elif hourly_rate >= 15:
                profitability = 0.6
            elif hourly_rate >= 10:
                profitability = 0.4
            else:
                profitability = 0.2
        
        return {
            "type": compensation_type,
            "hourly_rate": hourly_rate,
            "profitability": profitability,
            "market_position": "above_average" if profitability > 0.6 else "average"
        }
    
    async def _assess_risk_factors(self, task, task_text: str) -> List[Dict[str, Any]]:
        """Assess risk factors for task execution"""
        risks = []
        
        # Check for deadline pressure
        if hasattr(task, 'deadline') and task.deadline:
            time_to_deadline = (task.deadline - datetime.now()).total_seconds() / 3600
            if time_to_deadline < 24:  # Less than 24 hours
                risks.append({
                    "type": "time_pressure",
                    "severity": "high" if time_to_deadline < 4 else "medium",
                    "description": f"Deadline in {time_to_deadline:.1f} hours"
                })
        
        # Check for ambiguous requirements
        ambiguous_keywords = ["vague", "unclear", "subjective", "creative", "opinion"]
        if any(keyword in task_text for keyword in ambiguous_keywords):
            risks.append({
                "type": "ambiguous_requirements",
                "severity": "medium",
                "description": "Requirements may be subjective or unclear"
            })
        
        # Check for revision-heavy work
        if "revisions" in task_text or "multiple iterations" in task_text:
            risks.append({
                "type": "revision_risk",
                "severity": "high",
                "description": "Task involves multiple revisions"
            })
        
        # Check platform-specific risks
        platform_risks = {
            "upwork": "Platform competition from human workers",
            "fiverr": "Price competition and quantity focus",
            "mturk": "Low-paying microtasks with high rejection rate"
        }
        
        if task.platform in platform_risks:
            risks.append({
                "type": "platform_risk",
                "severity": "low",
                "description": platform_risks[task.platform]
            })
        
        return risks
    
    async def _check_platform_compliance(self, platform: str) -> Dict[str, Any]:
        """Check platform compliance requirements"""
        compliance_info = {
            "upwork": {
                "compliant": True,
                "issues": [],
                "notes": "AI assistance allowed with disclosure"
            },
            "fiverr": {
                "compliant": True,
                "issues": [],
                "notes": "AI tools permitted for service delivery"
            },
            "freelancer": {
                "compliant": True,
                "issues": [],
                "notes": "AI assistance allowed"
            },
            "mturk": {
                "compliant": False,
                "issues": ["Requires human verification"],
                "notes": "Automated tasks may be rejected"
            }
        }
        
        if platform in compliance_info:
            return compliance_info[platform]
        else:
            return {
                "compliant": True,
                "issues": [],
                "notes": f"Platform {platform} compliance not specifically configured"
            }
    
    async def _generate_recommendation(self, suitability_score: float, difficulty_level: Dict, 
                                     risk_factors: List[Dict], platform_compliance: Dict) -> Dict[str, Any]:
        """Generate final recommendation for task execution"""
        
        # Calculate priority score
        priority_score = suitability_score["score"]
        
        # Adjust for difficulty (prefer moderate difficulty)
        difficulty_penalty = 0
        if difficulty_level["level"] == "expert":
            difficulty_penalty = 0.3
        elif difficulty_level["level"] == "advanced":
            difficulty_penalty = 0.1
        elif difficulty_level["level"] == "beginner":
            difficulty_penalty = 0.05
        
        priority_score -= difficulty_penalty
        
        # Adjust for risks
        high_risk_count = sum(1 for risk in risk_factors if risk["severity"] == "high")
        priority_score -= high_risk_count * 0.15
        
        medium_risk_count = sum(1 for risk in risk_factors if risk["severity"] == "medium")
        priority_score -= medium_risk_count * 0.08
        
        # Check compliance
        if not platform_compliance["compliant"]:
            priority_score = 0
            compliance_note = "Platform does not allow AI completion"
        else:
            compliance_note = platform_compliance["notes"]
        
        # Determine recommended actions
        if priority_score >= 0.8:
            recommended_action = "execute_immediately"
            auto_execute = True
            human_oversight = False
            explanation = "High-suitability task recommended for immediate autonomous execution"
        elif priority_score >= 0.6:
            recommended_action = "execute_with_monitoring"
            auto_execute = True
            human_oversight = True
            explanation = "Good suitability task recommended for execution with monitoring"
        elif priority_score >= 0.4:
            recommended_action = "review_required"
            auto_execute = False
            human_oversight = True
            explanation = "Moderate suitability - requires human review before execution"
        else:
            recommended_action = "skip"
            auto_execute = False
            human_oversight = False
            explanation = "Low suitability - recommended to skip this task"
        
        # Add compliance note to explanation
        if compliance_note:
            explanation += f" | Compliance: {compliance_note}"
        
        return {
            "priority_score": priority_score,
            "action": recommended_action,
            "human_oversight": human_oversight,
            "auto_execute": auto_execute,
            "explanation": explanation
        }
    
    async def update_selection_criteria(self, learning_data: Dict[str, Any]):
        """Update task selection criteria based on learning data"""
        # Update keyword weights based on performance
        successful_patterns = learning_data.get("successful_patterns", [])
        
        # Enhance AI-friendly keywords based on success patterns
        for pattern in successful_patterns:
            if pattern not in self.ai_friendly_keywords:
                self.ai_friendly_keywords.append(pattern)
        
        self.logger.info(f"Updated selection criteria with {len(successful_patterns)} new patterns")
    
    def get_analysis_summary(self) -> Dict[str, Any]:
        """Get summary of all analyses performed"""
        if not self.analysis_history:
            return {"message": "No analyses performed yet"}
        
        total_analyses = len(self.analysis_history)
        suitable_count = sum(1 for analysis in self.analysis_history 
                           if analysis["ai_suitable"])
        
        avg_suitability = sum(analysis["suitability_score"] 
                            for analysis in self.analysis_history) / total_analyses
        
        difficulty_distribution = {}
        for analysis in self.analysis_history:
            level = analysis["difficulty_level"]
            difficulty_distribution[level] = difficulty_distribution.get(level, 0) + 1
        
        return {
            "total_analyses": total_analyses,
            "ai_suitable_rate": suitable_count / total_analyses,
            "average_suitability_score": avg_suitability,
            "difficulty_distribution": difficulty_distribution,
            "recent_trends": self.analysis_history[-10:]  # Last 10 analyses
        }