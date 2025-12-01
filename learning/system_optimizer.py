"""
Learning System - Continuous improvement system for the Online Work AI
Analyzes performance patterns and optimizes system parameters
"""

import asyncio
import json
import logging
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from pathlib import Path
import pickle
from collections import defaultdict, deque
import statistics

# Import for machine learning
try:
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error, accuracy_score
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    logging.warning("Scikit-learn not available, using fallback learning methods")

@dataclass
class PerformanceMetric:
    """Individual performance metric"""
    timestamp: datetime
    task_id: str
    task_type: str
    platform: str
    execution_time: float
    quality_score: float
    success: bool
    compensation: float
    client_feedback_score: Optional[float] = None

@dataclass
class LearningInsight:
    """Learning insight or pattern discovered"""
    insight_type: str
    description: str
    confidence: float
    impact_score: float
    recommendation: str
    data_support: List[str]
    timestamp: datetime

class LearningSystem:
    """
    Advanced learning system that continuously improves AI performance
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.logger = logging.getLogger(__name__)
        
        # Configuration
        self.config = config or {
            "learning_window_days": 30,
            "min_samples_for_learning": 10,
            "insight_confidence_threshold": 0.7,
            "performance_degradation_threshold": 0.15,
            "auto_optimization": True
        }
        
        # Data storage
        self.performance_history = deque(maxlen=1000)
        self.learning_insights = []
        self.optimization_history = []
        self.model_performance = {}
        
        # Learning models (if available)
        if ML_AVAILABLE:
            self.earning_predictor = RandomForestRegressor(n_estimators=100, random_state=42)
            self.quality_predictor = GradientBoostingClassifier(n_estimators=100, random_state=42)
            self.scaler = StandardScaler()
            self.models_trained = False
        else:
            self.earning_predictor = None
            self.quality_predictor = None
            self.scaler = None
            self.models_trained = False
        
        # Performance baselines
        self.baselines = {
            "avg_quality": 0.8,
            "avg_execution_time": 45.0,  # minutes
            "success_rate": 0.85,
            "avg_compensation": 25.0
        }
        
        # Pattern detection
        self.patterns = {
            "time_of_day": defaultdict(list),
            "task_type": defaultdict(list),
            "platform": defaultdict(list),
            "difficulty": defaultdict(list)
        }
        
        # Create data directory
        self.data_dir = Path("data/learning")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info("Learning System initialized successfully")
    
    async def record_execution_result(self, result) -> Dict[str, Any]:
        """
        Record execution result for learning
        """
        try:
            # Create performance metric
            metric = PerformanceMetric(
                timestamp=datetime.now(),
                task_id=result.task_id,
                task_type=result.task_type if hasattr(result, 'task_type') else "unknown",
                platform=result.platform if hasattr(result, 'platform') else "unknown",
                execution_time=result.completion_time,
                quality_score=result.quality_score,
                success=result.success,
                compensation=result.actual_compensation,
                client_feedback_score=self._extract_feedback_score(result.client_feedback)
            )
            
            # Add to history
            self.performance_history.append(metric)
            
            # Update patterns
            await self._update_patterns(metric)
            
            # Trigger learning analysis if enough data
            if len(self.performance_history) >= self.config["min_samples_for_learning"]:
                analysis_result = await self.analyze_performance_patterns()
                return analysis_result
            
            return {"status": "recorded", "total_samples": len(self.performance_history)}
            
        except Exception as e:
            self.logger.error(f"Error recording execution result: {str(e)}")
            return {"status": "error", "error": str(e)}
    
    def _extract_feedback_score(self, feedback: str) -> Optional[float]:
        """Extract numerical score from feedback text"""
        if not feedback:
            return None
        
        # Look for numerical scores in feedback
        import re
        score_matches = re.findall(r'(\d+(?:\.\d+)?)', feedback)
        
        if score_matches:
            score = float(score_matches[0])
            # Normalize to 0-1 scale if it looks like a percentage
            if score > 1 and score <= 100:
                score = score / 100
            return min(1.0, max(0.0, score))
        
        # Look for sentiment indicators
        feedback_lower = feedback.lower()
        if any(word in feedback_lower for word in ["excellent", "perfect", "outstanding"]):
            return 0.95
        elif any(word in feedback_lower for word in ["good", "satisfied", "well done"]):
            return 0.8
        elif any(word in feedback_lower for word in ["fair", "okay", "acceptable"]):
            return 0.6
        elif any(word in feedback_lower for word in ["poor", "disappointed", "unsatisfactory"]):
            return 0.3
        
        return None
    
    async def _update_patterns(self, metric: PerformanceMetric):
        """Update performance patterns"""
        # Time of day patterns
        hour = metric.timestamp.hour
        self.patterns["time_of_day"][hour].append(metric)
        
        # Task type patterns
        self.patterns["task_type"][metric.task_type].append(metric)
        
        # Platform patterns
        self.patterns["platform"][metric.platform].append(metric)
        
        # Difficulty patterns (inferred from execution time and success)
        if metric.execution_time > 90:  # 1.5 hours
            difficulty = "hard"
        elif metric.execution_time > 45:  # 45 minutes
            difficulty = "medium"
        else:
            difficulty = "easy"
        
        self.patterns["difficulty"][difficulty].append(metric)
    
    async def analyze_performance_patterns(self) -> Dict[str, Any]:
        """
        Comprehensive analysis of performance patterns
        """
        self.logger.info("Starting performance pattern analysis")
        
        if len(self.performance_history) < self.config["min_samples_for_learning"]:
            return {
                "status": "insufficient_data",
                "samples_needed": self.config["min_samples_for_learning"] - len(self.performance_history)
            }
        
        analysis_start = datetime.now()
        
        # Convert performance history to list for analysis
        history_list = list(self.performance_history)
        
        # Perform various analyses
        insights = []
        
        # 1. Temporal analysis
        temporal_insights = await self._analyze_temporal_patterns(history_list)
        insights.extend(temporal_insights)
        
        # 2. Task type analysis
        task_type_insights = await self._analyze_task_type_patterns(history_list)
        insights.extend(task_type_insights)
        
        # 3. Platform analysis
        platform_insights = await self._analyze_platform_patterns(history_list)
        insights.extend(platform_insights)
        
        # 4. Quality and success analysis
        quality_insights = await self._analyze_quality_patterns(history_list)
        insights.extend(quality_insights)
        
        # 5. Performance degradation detection
        degradation_insights = await self._detect_performance_degradation(history_list)
        insights.extend(degradation_insights)
        
        # 6. Optimization opportunities
        optimization_insights = await self._identify_optimization_opportunities(history_list)
        insights.extend(optimization_insights)
        
        # Train ML models if available
        if ML_AVAILABLE and not self.models_trained:
            await self._train_ml_models(history_list)
        
        # Generate optimization recommendations
        recommendations = await self._generate_optimization_recommendations(insights)
        
        # Store insights
        self.learning_insights.extend(insights)
        
        # Update baselines
        await self._update_baselines(history_list)
        
        analysis_time = (datetime.now() - analysis_start).total_seconds()
        
        # Prepare result
        result = {
            "analysis_timestamp": analysis_start,
            "analysis_duration": analysis_time,
            "samples_analyzed": len(history_list),
            "insights_discovered": len(insights),
            "insights": [asdict(insight) for insight in insights],
            "recommendations": recommendations,
            "performance_baselines": self.baselines,
            "optimization_suggestions": await self._get_optimization_suggestions(),
            "model_performance": self.model_performance
        }
        
        self.logger.info(f"Performance analysis completed: {len(insights)} insights discovered")
        
        # Save analysis results
        await self._save_analysis_results(result)
        
        return result
    
    async def _analyze_temporal_patterns(self, history: List[PerformanceMetric]) -> List[LearningInsight]:
        """Analyze temporal performance patterns"""
        insights = []
        
        try:
            # Group by hour of day
            hourly_performance = defaultdict(list)
            for metric in history:
                hourly_performance[metric.timestamp.hour].append(metric)
            
            # Find best and worst performing hours
            if len(hourly_performance) >= 3:
                hour_quality = {}
                hour_success = {}
                
                for hour, metrics in hourly_performance.items():
                    if metrics:
                        avg_quality = sum(m.quality_score for m in metrics) / len(metrics)
                        success_rate = sum(1 for m in metrics if m.success) / len(metrics)
                        hour_quality[hour] = avg_quality
                        hour_success[hour] = success_rate
                
                if hour_quality:
                    best_hour = max(hour_quality.keys(), key=lambda x: hour_quality[x])
                    worst_hour = min(hour_quality.keys(), key=lambda x: hour_quality[x])
                    
                    if hour_quality[best_hour] - hour_quality[worst_hour] > 0.1:  # 10% difference
                        insights.append(LearningInsight(
                            insight_type="temporal_performance",
                            description=f"Performance varies by time of day. Hour {best_hour} performs best ({hour_quality[best_hour]:.2f}), hour {worst_hour} worst ({hour_quality[worst_hour]:.2f})",
                            confidence=0.8,
                            impact_score=0.7,
                            recommendation=f"Schedule high-priority tasks during hour {best_hour}, low-priority during hour {worst_hour}",
                            data_support=[f"Hour {best_hour}: {len(hourly_performance[best_hour])} samples", f"Hour {worst_hour}: {len(hourly_performance[worst_hour])} samples"],
                            timestamp=datetime.now()
                        ))
        
        except Exception as e:
            self.logger.error(f"Error in temporal analysis: {str(e)}")
        
        return insights
    
    async def _analyze_task_type_patterns(self, history: List[PerformanceMetric]) -> List[LearningInsight]:
        """Analyze task type performance patterns"""
        insights = []
        
        try:
            # Group by task type
            task_type_performance = defaultdict(list)
            for metric in history:
                task_type_performance[metric.task_type].append(metric)
            
            # Analyze each task type
            task_insights = []
            for task_type, metrics in task_type_performance.items():
                if len(metrics) >= 3:  # Minimum sample size
                    avg_quality = sum(m.quality_score for m in metrics) / len(metrics)
                    avg_time = sum(m.execution_time for m in metrics) / len(metrics)
                    success_rate = sum(1 for m in metrics if m.success) / len(metrics)
                    
                    task_insights.append({
                        "task_type": task_type,
                        "avg_quality": avg_quality,
                        "avg_time": avg_time,
                        "success_rate": success_rate,
                        "sample_count": len(metrics)
                    })
            
            # Find best and worst performing task types
            if len(task_insights) >= 2:
                sorted_by_quality = sorted(task_insights, key=lambda x: x["avg_quality"], reverse=True)
                
                best_task = sorted_by_quality[0]
                worst_task = sorted_by_quality[-1]
                
                if best_task["avg_quality"] - worst_task["avg_quality"] > 0.15:  # 15% difference
                    insights.append(LearningInsight(
                        insight_type="task_type_performance",
                        description=f"Task type performance varies significantly. {best_task['task_type']} performs best ({best_task['avg_quality']:.2f}), {worst_task['task_type']} worst ({worst_task['avg_quality']:.2f})",
                        confidence=0.85,
                        impact_score=0.8,
                        recommendation=f"Focus on {best_task['task_type']} tasks, optimize {worst_task['task_type']} execution",
                        data_support=[f"{best_task['task_type']}: {best_task['sample_count']} samples", f"{worst_task['task_type']}: {worst_task['sample_count']} samples"],
                        timestamp=datetime.now()
                    ))
            
            # Identify high-value task types
            profitable_tasks = [t for t in task_insights if t["avg_quality"] > 0.8 and t["success_rate"] > 0.8]
            if profitable_tasks:
                task_names = [t["task_type"] for t in profitable_tasks]
                insights.append(LearningInsight(
                    insight_type="high_value_tasks",
                    description=f"High-performing task types identified: {', '.join(task_names)}",
                    confidence=0.9,
                    impact_score=0.9,
                    recommendation="Prioritize these task types for maximum value",
                    data_support=[f"{t['task_type']}: {t['sample_count']} samples, quality {t['avg_quality']:.2f}" for t in profitable_tasks],
                    timestamp=datetime.now()
                ))
        
        except Exception as e:
            self.logger.error(f"Error in task type analysis: {str(e)}")
        
        return insights
    
    async def _analyze_platform_patterns(self, history: List[PerformanceMetric]) -> List[LearningInsight]:
        """Analyze platform performance patterns"""
        insights = []
        
        try:
            # Group by platform
            platform_performance = defaultdict(list)
            for metric in history:
                platform_performance[metric.platform].append(metric)
            
            # Analyze each platform
            platform_insights = []
            for platform, metrics in platform_performance.items():
                if len(metrics) >= 3:
                    avg_quality = sum(m.quality_score for m in metrics) / len(metrics)
                    success_rate = sum(1 for m in metrics if m.success) / len(metrics)
                    avg_compensation = sum(m.compensation for m in metrics) / len(metrics)
                    
                    platform_insights.append({
                        "platform": platform,
                        "avg_quality": avg_quality,
                        "success_rate": success_rate,
                        "avg_compensation": avg_compensation,
                        "sample_count": len(metrics)
                    })
            
            # Find best performing platforms
            if len(platform_insights) >= 2:
                sorted_by_success = sorted(platform_insights, key=lambda x: x["success_rate"], reverse=True)
                
                best_platform = sorted_by_success[0]
                
                insights.append(LearningInsight(
                    insight_type="platform_performance",
                    description=f"Platform {best_platform['platform']} shows highest success rate ({best_platform['success_rate']:.2f})",
                    confidence=0.8,
                    impact_score=0.7,
                    recommendation=f"Focus on {best_platform['platform']} platform for better outcomes",
                    data_support=[f"{best_platform['platform']}: {best_platform['sample_count']} samples, avg compensation ${best_platform['avg_compensation']:.2f}"],
                    timestamp=datetime.now()
                ))
        
        except Exception as e:
            self.logger.error(f"Error in platform analysis: {str(e)}")
        
        return insights
    
    async def _analyze_quality_patterns(self, history: List[PerformanceMetric]) -> List[LearningInsight]:
        """Analyze quality and success patterns"""
        insights = []
        
        try:
            if not history:
                return insights
            
            # Overall quality trends
            recent_metrics = [m for m in history if (datetime.now() - m.timestamp).days <= 7]
            older_metrics = [m for m in history if (datetime.now() - m.timestamp).days > 7]
            
            if recent_metrics and older_metrics:
                recent_quality = sum(m.quality_score for m in recent_metrics) / len(recent_metrics)
                older_quality = sum(m.quality_score for m in older_metrics) / len(older_metrics)
                
                quality_change = recent_quality - older_quality
                
                if abs(quality_change) > 0.1:  # 10% change
                    trend = "improving" if quality_change > 0 else "declining"
                    confidence = min(0.95, 0.7 + abs(quality_change))
                    
                    insights.append(LearningInsight(
                        insight_type="quality_trend",
                        description=f"Quality is {trend} over time (change: {quality_change:+.2f})",
                        confidence=confidence,
                        impact_score=0.8,
                        recommendation="Continue current approach" if trend == "improving" else "Review and optimize execution methods",
                        data_support=[f"Recent quality: {recent_quality:.3f}", f"Older quality: {older_quality:.3f}"],
                        timestamp=datetime.now()
                    ))
            
            # Identify quality factors
            successful_metrics = [m for m in history if m.success]
            failed_metrics = [m for m in history if not m.success]
            
            if successful_metrics and failed_metrics:
                success_avg_time = sum(m.execution_time for m in successful_metrics) / len(successful_metrics)
                failure_avg_time = sum(m.execution_time for m in failed_metrics) / len(failed_metrics)
                
                if abs(success_avg_time - failure_avg_time) > 10:  # 10 minute difference
                    faster_group = "successful" if success_avg_time < failure_avg_time else "failed"
                    time_advantage = abs(success_avg_time - failure_avg_time)
                    
                    insights.append(LearningInsight(
                        insight_type="execution_time_impact",
                        description=f"{faster_group.capitalize()} tasks are {time_advantage:.1f} minutes faster on average",
                        confidence=0.75,
                        impact_score=0.6,
                        recommendation="Optimize execution time while maintaining quality",
                        data_support=[f"Successful avg time: {success_avg_time:.1f} min", f"Failed avg time: {failure_avg_time:.1f} min"],
                        timestamp=datetime.now()
                    ))
        
        except Exception as e:
            self.logger.error(f"Error in quality analysis: {str(e)}")
        
        return insights
    
    async def _detect_performance_degradation(self, history: List[PerformanceMetric]) -> List[LearningInsight]:
        """Detect performance degradation patterns"""
        insights = []
        
        try:
            if len(history) < 10:
                return insights
            
            # Sort by timestamp
            sorted_history = sorted(history, key=lambda x: x.timestamp)
            
            # Divide into recent and older halves
            mid_point = len(sorted_history) // 2
            older_half = sorted_history[:mid_point]
            recent_half = sorted_history[mid_point:]
            
            # Calculate performance metrics for each half
            older_avg_quality = sum(m.quality_score for m in older_half) / len(older_half)
            recent_avg_quality = sum(m.quality_score for m in recent_half) / len(recent_half)
            
            older_success_rate = sum(1 for m in older_half if m.success) / len(older_half)
            recent_success_rate = sum(1 for m in recent_half if m.success) / len(recent_half)
            
            # Check for degradation
            quality_degradation = older_avg_quality - recent_avg_quality
            success_degradation = older_success_rate - recent_success_rate
            
            if quality_degradation > self.config["performance_degradation_threshold"]:
                insights.append(LearningInsight(
                    insight_type="performance_degradation",
                    description=f"Quality degraded by {quality_degradation:.2f} ({quality_degradation/older_avg_quality*100:.1f}%)",
                    confidence=0.8,
                    impact_score=0.9,
                    recommendation="Immediate review of execution algorithms required",
                    data_support=[f"Previous quality: {older_avg_quality:.3f}", f"Current quality: {recent_avg_quality:.3f}"],
                    timestamp=datetime.now()
                ))
            
            if success_degradation > self.config["performance_degradation_threshold"]:
                insights.append(LearningInsight(
                    insight_type="success_rate_degradation",
                    description=f"Success rate degraded by {success_degradation:.2f}",
                    confidence=0.8,
                    impact_score=0.85,
                    recommendation="Review task selection and execution criteria",
                    data_support=[f"Previous success rate: {older_success_rate:.3f}", f"Current success rate: {recent_success_rate:.3f}"],
                    timestamp=datetime.now()
                ))
        
        except Exception as e:
            self.logger.error(f"Error in degradation detection: {str(e)}")
        
        return insights
    
    async def _identify_optimization_opportunities(self, history: List[PerformanceMetric]) -> List[LearningInsight]:
        """Identify specific optimization opportunities"""
        insights = []
        
        try:
            # Find tasks with high variance in execution time
            task_type_times = defaultdict(list)
            for metric in history:
                task_type_times[metric.task_type].append(metric.execution_time)
            
            for task_type, times in task_type_times.items():
                if len(times) >= 5:
                    time_variance = np.var(times) if len(times) > 1 else 0
                    avg_time = np.mean(times)
                    
                    # High variance indicates inconsistent execution
                    if time_variance > (avg_time * 0.5):  # Variance > 50% of mean
                        insights.append(LearningInsight(
                            insight_type="optimization_opportunity",
                            description=f"Task type '{task_type}' shows high execution time variance (CV: {np.sqrt(time_variance)/avg_time:.2f})",
                            confidence=0.7,
                            impact_score=0.6,
                            recommendation=f"Standardize execution process for {task_type} tasks",
                            data_support=[f"Average time: {avg_time:.1f} min", f"Standard deviation: {np.sqrt(time_variance):.1f} min"],
                            timestamp=datetime.now()
                        ))
            
            # Find low-compensation, high-quality opportunities
            high_quality_low_comp = []
            for metric in history:
                if metric.quality_score > 0.9 and metric.compensation < self.baselines["avg_compensation"]:
                    high_quality_low_comp.append(metric)
            
            if len(high_quality_low_comp) > 3:
                avg_compensation = sum(m.compensation for m in high_quality_low_comp) / len(high_quality_low_comp)
                insights.append(LearningInsight(
                    insight_type="value_optimization",
                    description=f"Found {len(high_quality_low_comp)} high-quality, low-compensation tasks",
                    confidence=0.75,
                    impact_score=0.7,
                    recommendation="Consider negotiating higher compensation for high-quality work",
                    data_support=[f"Average compensation: ${avg_compensation:.2f}", f"Quality scores: all > 0.9"],
                    timestamp=datetime.now()
                ))
        
        except Exception as e:
            self.logger.error(f"Error in optimization analysis: {str(e)}")
        
        return insights
    
    async def _train_ml_models(self, history: List[PerformanceMetric]):
        """Train machine learning models for prediction"""
        if not ML_AVAILABLE or len(history) < 10:
            return
        
        try:
            # Prepare training data
            features = []
            targets_earning = []
            targets_quality = []
            
            for metric in history:
                feature_vector = [
                    metric.execution_time,
                    self._encode_task_type(metric.task_type),
                    self._encode_platform(metric.platform),
                    metric.timestamp.hour,  # Time of day
                    metric.timestamp.weekday()  # Day of week
                ]
                
                features.append(feature_vector)
                targets_earning.append(metric.compensation)
                targets_quality.append(1 if metric.success else 0)
            
            # Convert to numpy arrays
            X = np.array(features)
            y_earning = np.array(targets_earning)
            y_quality = np.array(targets_quality)
            
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            
            # Split data
            X_train, X_test, y_earn_train, y_earn_test = train_test_split(
                X_scaled, y_earning, test_size=0.2, random_state=42
            )
            _, _, y_qual_train, y_qual_test = train_test_split(
                X_scaled, y_quality, test_size=0.2, random_state=42
            )
            
            # Train earning predictor
            self.earning_predictor.fit(X_train, y_earn_train)
            earn_pred = self.earning_predictor.predict(X_test)
            earn_mse = mean_squared_error(y_earn_test, earn_pred)
            
            # Train quality predictor
            self.quality_predictor.fit(X_train, y_qual_train)
            qual_pred = self.quality_predictor.predict(X_test)
            qual_accuracy = accuracy_score(y_qual_test, qual_pred)
            
            # Store model performance
            self.model_performance = {
                "earning_predictor_mse": float(earn_mse),
                "quality_predictor_accuracy": float(qual_accuracy),
                "training_samples": len(X_train),
                "test_samples": len(X_test)
            }
            
            self.models_trained = True
            self.logger.info(f"ML models trained. Earning MSE: {earn_mse:.2f}, Quality accuracy: {qual_accuracy:.3f}")
            
        except Exception as e:
            self.logger.error(f"Error training ML models: {str(e)}")
    
    def _encode_task_type(self, task_type: str) -> float:
        """Encode task type as numerical value"""
        task_type_encoding = {
            "content_writing": 1.0,
            "data_entry": 2.0,
            "research": 3.0,
            "transcription": 4.0,
            "translation": 5.0,
            "virtual_assistant": 6.0,
            "design": 7.0,
            "development": 8.0
        }
        return task_type_encoding.get(task_type, 0.0)
    
    def _encode_platform(self, platform: str) -> float:
        """Encode platform as numerical value"""
        platform_encoding = {
            "upwork": 1.0,
            "fiverr": 2.0,
            "freelancer": 3.0,
            "mturk": 4.0,
            "remoteok": 5.0
        }
        return platform_encoding.get(platform, 0.0)
    
    async def _update_baselines(self, history: List[PerformanceMetric]):
        """Update performance baselines"""
        if not history:
            return
        
        recent_history = [m for m in history if (datetime.now() - m.timestamp).days <= 7]
        
        if recent_history:
            self.baselines["avg_quality"] = sum(m.quality_score for m in recent_history) / len(recent_history)
            self.baselines["avg_execution_time"] = sum(m.execution_time for m in recent_history) / len(recent_history)
            self.baselines["success_rate"] = sum(1 for m in recent_history if m.success) / len(recent_history)
            self.baselines["avg_compensation"] = sum(m.compensation for m in recent_history) / len(recent_history)
    
    async def _generate_optimization_recommendations(self, insights: List[LearningInsight]) -> List[Dict[str, Any]]:
        """Generate actionable optimization recommendations"""
        recommendations = []
        
        # High-impact insights
        high_impact_insights = [i for i in insights if i.impact_score > 0.7]
        
        for insight in high_impact_insights:
            if insight.insight_type == "task_type_performance":
                recommendations.append({
                    "type": "task_selection",
                    "priority": "high",
                    "action": "Focus on high-performing task types",
                    "details": insight.recommendation,
                    "expected_impact": f"Quality improvement of {insight.impact_score:.1%}"
                })
            
            elif insight.insight_type == "performance_degradation":
                recommendations.append({
                    "type": "urgent_review",
                    "priority": "critical",
                    "action": "Immediate algorithm review required",
                    "details": insight.recommendation,
                    "expected_impact": "Restore performance to baseline"
                })
            
            elif insight.insight_type == "platform_performance":
                recommendations.append({
                    "type": "platform_optimization",
                    "priority": "medium",
                    "action": "Focus resources on best-performing platforms",
                    "details": insight.recommendation,
                    "expected_impact": f"Success rate improvement of {insight.impact_score:.1%}"
                })
        
        return recommendations
    
    async def _get_optimization_suggestions(self) -> List[str]:
        """Get current optimization suggestions"""
        suggestions = []
        
        if len(self.performance_history) >= 10:
            # Check recent performance trend
            recent_metrics = list(self.performance_history)[-10:]
            recent_quality = sum(m.quality_score for m in recent_metrics) / len(recent_metrics)
            
            if recent_quality < self.baselines["avg_quality"]:
                suggestions.append("Recent quality below baseline - consider reviewing execution algorithms")
            
            # Check success rate trend
            recent_success_rate = sum(1 for m in recent_metrics if m.success) / len(recent_metrics)
            if recent_success_rate < self.baselines["success_rate"]:
                suggestions.append("Success rate declining - review task selection criteria")
        
        # Platform-specific suggestions
        if self.patterns["platform"]:
            platform_success_rates = {}
            for platform, metrics in self.patterns["platform"].items():
                if metrics:
                    success_rate = sum(1 for m in metrics if m.success) / len(metrics)
                    platform_success_rates[platform] = success_rate
            
            if platform_success_rates:
                best_platform = max(platform_success_rates.keys(), key=lambda x: platform_success_rates[x])
                suggestions.append(f"Platform {best_platform} shows highest success rate - consider focusing resources there")
        
        return suggestions
    
    async def _save_analysis_results(self, result: Dict[str, Any]):
        """Save analysis results to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.data_dir / f"analysis_{timestamp}.json"
        
        # Convert any datetime objects to strings for JSON serialization
        def convert_datetime(obj):
            if isinstance(obj, datetime):
                return obj.isoformat()
            elif isinstance(obj, dict):
                return {k: convert_datetime(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_datetime(item) for item in obj]
            else:
                return obj
        
        serializable_result = convert_datetime(result)
        
        with open(filename, 'w') as f:
            json.dump(serializable_result, f, indent=2)
        
        self.logger.info(f"Analysis results saved to {filename}")
    
    async def predict_task_outcome(self, task_features: Dict[str, Any]) -> Dict[str, Any]:
        """Predict outcome for a new task using trained models"""
        if not (ML_AVAILABLE and self.models_trained):
            return {
                "status": "models_not_trained",
                "message": "ML models not available or not trained yet"
            }
        
        try:
            # Extract features
            feature_vector = [
                task_features.get("execution_time", 60),
                self._encode_task_type(task_features.get("task_type", "unknown")),
                self._encode_platform(task_features.get("platform", "unknown")),
                task_features.get("hour", 12),
                task_features.get("weekday", 3)
            ]
            
            # Scale features
            X_scaled = self.scaler.transform([feature_vector])
            
            # Make predictions
            predicted_earning = self.earning_predictor.predict(X_scaled)[0]
            predicted_quality_prob = self.quality_predictor.predict_proba(X_scaled)[0]
            predicted_quality = predicted_quality_prob[1] if len(predicted_quality_prob) > 1 else 0.5
            
            return {
                "status": "success",
                "predicted_compensation": float(predicted_earning),
                "predicted_quality_score": float(predicted_quality),
                "predicted_success_probability": float(predicted_quality),
                "confidence": self.model_performance.get("quality_predictor_accuracy", 0.5)
            }
            
        except Exception as e:
            self.logger.error(f"Error in outcome prediction: {str(e)}")
            return {
                "status": "error",
                "error": str(e)
            }
    
    def get_learning_summary(self) -> Dict[str, Any]:
        """Get comprehensive learning system summary"""
        return {
            "system_status": "operational",
            "total_samples": len(self.performance_history),
            "insights_discovered": len(self.learning_insights),
            "models_trained": self.models_trained,
            "model_performance": self.model_performance,
            "performance_baselines": self.baselines,
            "recent_insights": [
                {
                    "type": insight.insight_type,
                    "description": insight.description,
                    "confidence": insight.confidence,
                    "impact": insight.impact_score
                }
                for insight in self.learning_insights[-5:]  # Last 5 insights
            ],
            "optimization_ready": len(self.performance_history) >= self.config["min_samples_for_learning"]
        }