"""
Earning Predictor - AI system for predicting potential earnings from tasks
Analyzes historical data and task characteristics to forecast compensation
"""

import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
import numpy as np
from dataclasses import dataclass
from pathlib import Path

try:
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    logging.warning("Scikit-learn not available, using fallback prediction methods")

@dataclass
class EarningPrediction:
    """Earning prediction result"""
    predicted_earning: float
    confidence_score: float
    prediction_range: Tuple[float, float]  # (min, max)
    key_factors: List[str]
    platform_adjustment: float
    market_conditions: str
    historical_comparison: str
    risk_factors: List[str]
    optimization_suggestions: List[str]

class EarningPredictor:
    """
    Advanced earning prediction system using machine learning and market analysis
    """
    
    def __init__(self, config_path: Optional[str] = None):
        self.logger = logging.getLogger(__name__)
        
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Initialize ML models if available
        if ML_AVAILABLE:
            self.models = {
                "rf_model": RandomForestRegressor(n_estimators=100, random_state=42),
                "gb_model": GradientBoostingRegressor(n_estimators=100, random_state=42),
                "lr_model": LinearRegression()
            }
            self.scaler = StandardScaler()
            self.label_encoders = {}
            self.models_trained = False
        else:
            self.models = {}
            self.scaler = None
            self.label_encoders = {}
            self.models_trained = False
        
        # Historical earning data
        self.earning_history = []
        self.market_trends = {}
        
        # Feature importance tracking
        self.feature_importance = {}
        
        # Platform-specific data
        self.platform_multipliers = {
            "upwork": 1.0,      # Baseline
            "fiverr": 0.85,     # Generally lower due to competition
            "freelancer": 0.90,  # Slightly lower
            "mturk": 0.30,      # Much lower, micro-tasks
            "remoteok": 1.2     # Higher, professional jobs
        }
        
        # Task type multipliers
        self.task_type_multipliers = {
            "content_writing": 0.8,
            "data_entry": 0.4,
            "research": 0.9,
            "transcription": 0.5,
            "translation": 0.7,
            "virtual_assistant": 0.6,
            "design": 1.0,
            "development": 1.1,
            "consulting": 1.3,
            "general": 0.7
        }
        
        # Time-based adjustments
        self.time_multipliers = {
            "peak_hours": 1.1,    # Business hours
            "off_hours": 0.9,     # Evening/weekend
            "holidays": 1.2,      # Higher demand during holidays
            "seasonal": 1.0       # Base multiplier
        }
        
        # Create data directory
        self.data_dir = Path("data/earning_predictions")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info("Earning Predictor initialized successfully")
    
    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load predictor configuration"""
        default_config = {
            "prediction": {
                "confidence_threshold": 0.7,
                "ensemble_weighting": {
                    "rf_weight": 0.4,
                    "gb_weight": 0.4,
                    "lr_weight": 0.2
                },
                "uncertainty_factor": 0.2
            },
            "training": {
                "min_samples": 50,
                "test_size": 0.2,
                "cv_folds": 5
            },
            "market": {
                "trend_window_days": 30,
                "seasonal_adjustment": True,
                "competitiveness_factor": 0.1
            }
        }
        
        if config_path and Path(config_path).exists():
            try:
                with open(config_path, 'r') as f:
                    loaded_config = json.load(f)
                    default_config.update(loaded_config)
            except Exception as e:
                self.logger.error(f"Error loading predictor config: {str(e)}")
        
        return default_config
    
    async def predict_earnings(self, task) -> Dict[str, Any]:
        """
        Predict earnings for a given task
        """
        try:
            # Extract task features
            task_features = self._extract_task_features(task)
            
            # Get historical comparison
            historical_data = self._get_historical_comparison(task)
            
            # Make prediction
            if ML_AVAILABLE and self.models_trained:
                prediction = await self._ml_predict_earnings(task_features)
            else:
                prediction = await self._rule_based_prediction(task_features)
            
            # Apply adjustments
            final_prediction = await self._apply_adjustments(prediction, task, task_features)
            
            # Generate comprehensive result
            result = await self._create_prediction_result(final_prediction, task, task_features, historical_data)
            
            # Store prediction for future training
            await self._store_prediction(task, result)
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error predicting earnings: {str(e)}")
            return await self._create_error_prediction(task, str(e))
    
    def _extract_task_features(self, task) -> Dict[str, Any]:
        """Extract features for prediction model"""
        features = {
            # Basic task features
            "task_type": task.task_type,
            "platform": task.platform,
            "difficulty_level": task.difficulty_level,
            "estimated_time": task.estimated_time,
            "compensation": task.compensation,
            
            # Time features
            "hour_of_day": datetime.now().hour,
            "day_of_week": datetime.now().weekday(),
            "is_weekend": datetime.now().weekday() >= 5,
            "is_holiday": False,  # Would need holiday calendar
            
            # Market features
            "task_title_length": len(task.title),
            "description_length": len(task.description),
            "skill_count": len(task.skills_required),
            
            # Derived features
            "hourly_rate": task.compensation / max(1, task.estimated_time / 60),
            "complexity_score": self._calculate_complexity_score(task)
        }
        
        # Add platform-specific features
        if task.platform in self.platform_multipliers:
            features["platform_multiplier"] = self.platform_multipliers[task.platform]
        
        if task.task_type in self.task_type_multipliers:
            features["task_type_multiplier"] = self.task_type_multipliers[task.task_type]
        
        return features
    
    def _calculate_complexity_score(self, task) -> float:
        """Calculate task complexity score"""
        complexity = 0.0
        
        # Base difficulty level (1-5)
        complexity += (task.difficulty_level - 1) * 0.2
        
        # Skills required
        complexity += min(0.3, len(task.skills_required) * 0.05)
        
        # Time required
        if task.estimated_time > 480:  # 8+ hours
            complexity += 0.2
        elif task.estimated_time > 240:  # 4+ hours
            complexity += 0.1
        
        # Description length (more complex descriptions)
        if len(task.description) > 1000:
            complexity += 0.1
        elif len(task.description) > 500:
            complexity += 0.05
        
        return min(1.0, complexity)
    
    async def _ml_predict_earnings(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Make prediction using trained ML models"""
        try:
            # Prepare feature vector
            feature_vector = self._prepare_feature_vector(features)
            
            # Get predictions from all models
            predictions = {}
            weights = self.config["prediction"]["ensemble_weighting"]
            
            if self.models.get("rf_model"):
                rf_pred = self.models["rf_model"].predict([feature_vector])[0]
                predictions["rf"] = rf_pred
            
            if self.models.get("gb_model"):
                gb_pred = self.models["gb_model"].predict([feature_vector])[0]
                predictions["gb"] = gb_pred
            
            if self.models.get("lr_model"):
                lr_pred = self.models["lr_model"].predict([feature_vector])[0]
                predictions["lr"] = lr_pred
            
            # Ensemble prediction
            ensemble_prediction = sum(
                pred * weights.get(f"{model}_weight", 0.33)
                for model, pred in predictions.items()
            )
            
            # Calculate confidence score
            prediction_std = np.std(list(predictions.values())) if len(predictions) > 1 else 0
            confidence = max(0.1, 1.0 - (prediction_std / max(1, abs(ensemble_prediction))))
            
            return {
                "prediction": ensemble_prediction,
                "confidence": confidence,
                "individual_predictions": predictions,
                "uncertainty": prediction_std
            }
            
        except Exception as e:
            self.logger.error(f"Error in ML prediction: {str(e)}")
            raise
    
    async def _rule_based_prediction(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Make prediction using rule-based approach"""
        try:
            # Base prediction from stated compensation
            base_prediction = features.get("compensation", 0)
            
            # Apply multipliers
            platform_mult = features.get("platform_multiplier", 1.0)
            task_type_mult = features.get("task_type_multiplier", 1.0)
            
            # Time-based adjustments
            hour = features.get("hour_of_day", 12)
            if 9 <= hour <= 17:  # Business hours
                time_mult = self.time_multipliers["peak_hours"]
            elif hour <= 8 or hour >= 18:  # Off hours
                time_mult = self.time_multipliers["off_hours"]
            else:
                time_mult = 1.0
            
            # Complexity adjustment
            complexity_score = features.get("complexity_score", 0.5)
            complexity_mult = 1.0 + (complexity_score - 0.5) * 0.4
            
            # Calculate final prediction
            prediction = base_prediction * platform_mult * task_type_mult * time_mult * complexity_mult
            
            # Estimate confidence based on prediction certainty
            confidence = min(0.9, 0.5 + (len(self.earning_history) * 0.01))
            
            return {
                "prediction": prediction,
                "confidence": confidence,
                "uncertainty": prediction * 0.3,  # 30% uncertainty for rule-based
                "method": "rule_based"
            }
            
        except Exception as e:
            self.logger.error(f"Error in rule-based prediction: {str(e)}")
            raise
    
    def _prepare_feature_vector(self, features: Dict[str, Any]) -> List[float]:
        """Prepare feature vector for ML model"""
        # In a real implementation, this would properly encode categorical features
        # and scale numerical features
        
        vector = [
            features.get("difficulty_level", 3),
            features.get("estimated_time", 60),
            features.get("hourly_rate", 25),
            features.get("complexity_score", 0.5),
            features.get("platform_multiplier", 1.0),
            features.get("task_type_multiplier", 1.0),
            features.get("hour_of_day", 12),
            features.get("day_of_week", 3),
            features.get("is_weekend", 0),
            features.get("task_title_length", 50),
            features.get("description_length", 500),
            features.get("skill_count", 3)
        ]
        
        return vector
    
    async def _apply_adjustments(self, base_prediction: Dict[str, Any], task, features: Dict[str, Any]) -> Dict[str, Any]:
        """Apply market adjustments to base prediction"""
        prediction = base_prediction["prediction"]
        confidence = base_prediction["confidence"]
        
        # Market trend adjustments
        market_adjustment = await self._get_market_adjustment(task.platform, task.task_type)
        prediction *= market_adjustment
        
        # Demand-based adjustments
        demand_factor = await self._calculate_demand_factor(task)
        prediction *= demand_factor
        
        # Competition adjustments
        competition_factor = await self._calculate_competition_factor(task.platform)
        prediction *= competition_factor
        
        # Risk adjustments
        risk_factor = await self._assess_earning_risk(task)
        prediction *= (1.0 - risk_factor * 0.2)  # Reduce by up to 20% for high risk
        
        return {
            "prediction": prediction,
            "confidence": confidence,
            "adjustments": {
                "market": market_adjustment,
                "demand": demand_factor,
                "competition": competition_factor,
                "risk": 1.0 - risk_factor * 0.2
            }
        }
    
    async def _get_market_adjustment(self, platform: str, task_type: str) -> float:
        """Get market trend adjustment factor"""
        # Check recent earning trends for platform/task type
        trend_key = f"{platform}_{task_type}"
        
        if trend_key in self.market_trends:
            trend_data = self.market_trends[trend_key]
            if len(trend_data) >= 10:
                recent_avg = np.mean(trend_data[-10:])
                historical_avg = np.mean(trend_data)
                
                if recent_avg > historical_avg * 1.1:
                    return 1.1  # 10% increase
                elif recent_avg < historical_avg * 0.9:
                    return 0.9  # 10% decrease
        
        return 1.0  # No adjustment
    
    async def _calculate_demand_factor(self, task) -> float:
        """Calculate demand-based adjustment"""
        demand_factors = {
            "urgent": 1.2,      # Urgent tasks pay more
            "complex": 1.1,     # Complex tasks in demand
            "niche": 1.15,      # Niche skills in demand
            "standard": 1.0,    # Standard tasks
            "oversupplied": 0.8  # Oversupplied skills
        }
        
        description = task.description.lower()
        title = task.title.lower()
        combined_text = f"{title} {description}"
        
        # Check for demand indicators
        if any(word in combined_text for word in ["urgent", "asap", "rush", "quick"]):
            return demand_factors["urgent"]
        elif any(word in combined_text for word in ["expert", "specialist", "advanced"]):
            return demand_factors["complex"]
        elif any(word in combined_text for word in ["niche", "specific", "rare"]):
            return demand_factors["niche"]
        elif any(word in combined_text for word in ["basic", "simple", "entry level"]):
            return demand_factors["standard"]
        else:
            return demand_factors["standard"]
    
    async def _calculate_competition_factor(self, platform: str) -> float:
        """Calculate competition-based adjustment"""
        # Platform-specific competition levels
        competition_levels = {
            "upwork": 0.95,     # High competition
            "fiverr": 0.85,     # Very high competition
            "freelancer": 0.90,  # High competition
            "mturk": 0.70,      # Extreme competition
            "remoteok": 1.05    # Lower competition for quality jobs
        }
        
        return competition_levels.get(platform, 1.0)
    
    async def _assess_earning_risk(self, task) -> float:
        """Assess earning risk factors"""
        risk_score = 0.0
        
        # Time constraints risk
        if hasattr(task, 'deadline') and task.deadline:
            time_available = (task.deadline - datetime.now()).total_seconds() / 3600
            if time_available < 24:  # Less than 1 day
                risk_score += 0.2
            elif time_available < 4:  # Less than 4 hours
                risk_score += 0.4
        
        # Difficulty vs budget mismatch
        if task.difficulty_level > 3 and task.compensation < 50:
            risk_score += 0.3
        
        # Ambiguous requirements
        description = task.description.lower()
        if any(word in description for word in ["vague", "unclear", "subjective"]):
            risk_score += 0.2
        
        # Client history (would need real client data)
        # Placeholder - in real implementation, check client feedback/rating
        
        return min(1.0, risk_score)
    
    async def _create_prediction_result(self, prediction_data: Dict[str, Any], task, features: Dict[str, Any], historical_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create comprehensive prediction result"""
        prediction = prediction_data["prediction"]
        confidence = prediction_data["confidence"]
        
        # Calculate prediction range
        uncertainty = prediction_data.get("uncertainty", prediction * 0.2)
        prediction_range = (
            max(0, prediction - uncertainty),
            prediction + uncertainty
        )
        
        # Identify key factors
        key_factors = await self._identify_key_factors(features, prediction)
        
        # Market conditions assessment
        market_conditions = await self._assess_market_conditions(task.platform, task.task_type)
        
        # Historical comparison
        historical_comparison = await self._generate_historical_comparison(prediction, task)
        
        # Risk factors
        risk_factors = await self._identify_risk_factors(task, features)
        
        # Optimization suggestions
        optimization_suggestions = await self._generate_optimization_suggestions(task, features, prediction)
        
        return {
            "predicted_earning": round(prediction, 2),
            "confidence_score": round(confidence, 3),
            "prediction_range": (round(prediction_range[0], 2), round(prediction_range[1], 2)),
            "key_factors": key_factors,
            "platform_adjustment": prediction_data["adjustments"].get("competition", 1.0),
            "market_conditions": market_conditions,
            "historical_comparison": historical_comparison,
            "risk_factors": risk_factors,
            "optimization_suggestions": optimization_suggestions,
            "hourly_equivalent": round(prediction / max(1, task.estimated_time / 60), 2),
            "profitability_score": await self._calculate_profitability_score(prediction, task),
            "recommendation": await self._generate_earning_recommendation(prediction, confidence, risk_factors)
        }
    
    async def _identify_key_factors(self, features: Dict[str, Any], prediction: float) -> List[str]:
        """Identify key factors affecting the prediction"""
        factors = []
        
        # Platform impact
        platform_mult = features.get("platform_multiplier", 1.0)
        if platform_mult != 1.0:
            factors.append(f"Platform multiplier: {platform_mult:.2f}")
        
        # Task type impact
        task_type_mult = features.get("task_type_multiplier", 1.0)
        if task_type_mult != 1.0:
            factors.append(f"Task type multiplier: {task_type_mult:.2f}")
        
        # Complexity impact
        complexity = features.get("complexity_score", 0.5)
        if complexity > 0.7:
            factors.append("High task complexity")
        elif complexity < 0.3:
            factors.append("Low task complexity")
        
        # Time impact
        time_hours = features.get("estimated_time", 60) / 60
        if time_hours > 4:
            factors.append(f"Extended duration: {time_hours:.1f} hours")
        elif time_hours < 1:
            factors.append(f"Quick task: {time_hours:.1f} hours")
        
        return factors
    
    async def _assess_market_conditions(self, platform: str, task_type: str) -> str:
        """Assess current market conditions"""
        # This would analyze real market data in a production system
        # For now, provide simulated assessment
        
        if platform == "mturk":
            return "Low-paying micro-task market with high competition"
        elif platform == "fiverr":
            return "Competitive marketplace with price pressure"
        elif platform == "upwork":
            return "Professional market with quality premiums"
        elif platform == "remoteok":
            return "High-value remote work opportunities"
        else:
            return "Moderate market conditions"
    
    async def _generate_historical_comparison(self, prediction: float, task) -> str:
        """Generate historical comparison statement"""
        # Simulate historical comparison
        if len(self.earning_history) > 10:
            avg_earning = np.mean(self.earning_history)
            if prediction > avg_earning * 1.2:
                return f"Above average (20%+ higher than typical ${avg_earning:.2f})"
            elif prediction < avg_earning * 0.8:
                return f"Below average (20%+ lower than typical ${avg_earning:.2f})"
            else:
                return f"Within typical range (${avg_earning:.2f} average)"
        else:
            return "Insufficient historical data for comparison"
    
    async def _identify_risk_factors(self, task, features: Dict[str, Any]) -> List[str]:
        """Identify risk factors affecting earning potential"""
        risks = []
        
        # Budget realism
        if task.compensation < features.get("estimated_time", 60) / 60 * 10:  # Less than $10/hour
            risks.append("Below-market compensation")
        
        # Time pressure
        if hasattr(task, 'deadline') and task.deadline:
            time_remaining = (task.deadline - datetime.now()).total_seconds() / 3600
            if time_remaining < 24:
                risks.append("Tight deadline may affect quality")
        
        # Skill match
        task_skills = set(task.skills_required)
        ai_skills = {"writing", "research", "data entry", "content creation", "transcription"}
        if not task_skills.intersection(ai_skills):
            risks.append("Limited AI skill alignment")
        
        # Platform competition
        if task.platform in ["fiverr", "mturk"]:
            risks.append("High platform competition")
        
        return risks
    
    async def _generate_optimization_suggestions(self, task, features: Dict[str, Any], prediction: float) -> List[str]:
        """Generate suggestions to optimize earning potential"""
        suggestions = []
        
        # Platform optimization
        if task.platform == "fiverr":
            suggestions.append("Consider Upwork for higher-value professional work")
        elif task.platform == "mturk":
            suggestions.append("Focus on qualification for higher-paying HITs")
        
        # Task type optimization
        if task.task_type == "data_entry":
            suggestions.append("Consider specializing in data analysis for higher rates")
        elif task.task_type == "content_writing":
            suggestions.append("Develop niche expertise for premium pricing")
        
        # Timing optimization
        hour = features.get("hour_of_day", 12)
        if not (9 <= hour <= 17):
            suggestions.append("Submit during business hours for better visibility")
        
        # Quality premium
        if prediction < 50:
            suggestions.append("Focus on building reputation for future higher-paying opportunities")
        
        return suggestions
    
    async def _calculate_profitability_score(self, prediction: float, task) -> float:
        """Calculate profitability score (0-1)"""
        # Consider time investment vs earning
        time_hours = max(0.1, task.estimated_time / 60)
        hourly_rate = prediction / time_hours
        
        # Benchmark against minimum acceptable rate
        min_acceptable_rate = 15.0  # $15/hour minimum
        
        if hourly_rate >= min_acceptable_rate * 2:
            return 1.0
        elif hourly_rate >= min_acceptable_rate:
            return 0.8
        elif hourly_rate >= min_acceptable_rate * 0.7:
            return 0.6
        elif hourly_rate >= min_acceptable_rate * 0.5:
            return 0.4
        else:
            return 0.2
    
    async def _generate_earning_recommendation(self, prediction: float, confidence: float, risk_factors: List[str]) -> str:
        """Generate earning recommendation"""
        if confidence >= 0.8 and prediction >= 50 and len(risk_factors) <= 1:
            return "Highly recommended - Good earning potential with manageable risk"
        elif confidence >= 0.6 and prediction >= 30:
            return "Recommended - Solid earning opportunity"
        elif confidence >= 0.5 and prediction >= 20:
            return "Consider - Moderate earning potential"
        elif len(risk_factors) > 2:
            return "Caution - High risk factors present"
        else:
            return "Pass - Low earning potential or high risk"
    
    def _get_historical_comparison(self, task) -> Dict[str, Any]:
        """Get historical data for comparison"""
        # In a real implementation, this would query historical earning data
        # For now, return simulated comparison
        
        return {
            "similar_tasks": len(self.earning_history),
            "average_earning": np.mean(self.earning_history) if self.earning_history else 0,
            "success_rate": 0.8  # Simulated
        }
    
    async def _create_error_prediction(self, task, error: str) -> Dict[str, Any]:
        """Create error prediction result"""
        return {
            "predicted_earning": 0,
            "confidence_score": 0,
            "prediction_range": (0, 0),
            "key_factors": [],
            "market_conditions": "unknown",
            "historical_comparison": "Error in prediction",
            "risk_factors": [f"Prediction error: {error}"],
            "optimization_suggestions": ["Review task data and retry"],
            "hourly_equivalent": 0,
            "profitability_score": 0,
            "recommendation": "Error - Unable to generate prediction"
        }
    
    async def _store_prediction(self, task, prediction_result: Dict[str, Any]):
        """Store prediction for future training and analysis"""
        record = {
            "timestamp": datetime.now(),
            "task_id": task.task_id,
            "task_type": task.task_type,
            "platform": task.platform,
            "features": self._extract_task_features(task),
            "prediction": prediction_result["predicted_earning"],
            "confidence": prediction_result["confidence_score"],
            "actual_earning": None  # Will be updated when actual earning is known
        }
        
        self.earning_history.append(record)
        
        # Update market trends
        trend_key = f"{task.platform}_{task.task_type}"
        if trend_key not in self.market_trends:
            self.market_trends[trend_key] = []
        
        self.market_trends[trend_key].append(prediction_result["predicted_earning"])
        
        # Limit trend history
        if len(self.market_trends[trend_key]) > 100:
            self.market_trends[trend_key] = self.market_trends[trend_key][-100:]
    
    async def update_with_actual_earning(self, task_id: str, actual_earning: float):
        """Update prediction with actual earning data"""
        for record in self.earning_history:
            if record["task_id"] == task_id:
                record["actual_earning"] = actual_earning
                break
    
    async def train_models(self, training_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Train ML models with historical data"""
        if not ML_AVAILABLE:
            return {"status": "ML libraries not available"}
        
        if len(training_data) < self.config["training"]["min_samples"]:
            return {"status": "Insufficient training data", "samples_needed": self.config["training"]["min_samples"] - len(training_data)}
        
        try:
            # Prepare training data
            X, y = self._prepare_training_data(training_data)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.config["training"]["test_size"], random_state=42
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train models
            model_performance = {}
            
            for model_name, model in self.models.items():
                try:
                    # Train model
                    model.fit(X_train_scaled, y_train)
                    
                    # Make predictions
                    y_pred = model.predict(X_test_scaled)
                    
                    # Calculate metrics
                    mse = mean_squared_error(y_test, y_pred)
                    mae = mean_absolute_error(y_test, y_pred)
                    r2 = r2_score(y_test, y_pred)
                    
                    model_performance[model_name] = {
                        "mse": mse,
                        "mae": mae,
                        "r2_score": r2
                    }
                    
                    # Cross-validation score
                    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=self.config["training"]["cv_folds"])
                    model_performance[model_name]["cv_mean"] = cv_scores.mean()
                    model_performance[model_name]["cv_std"] = cv_scores.std()
                    
                except Exception as e:
                    self.logger.error(f"Error training {model_name}: {str(e)}")
            
            self.models_trained = True
            
            return {
                "status": "success",
                "models_trained": list(model_performance.keys()),
                "performance": model_performance,
                "training_samples": len(X_train),
                "test_samples": len(X_test)
            }
            
        except Exception as e:
            self.logger.error(f"Error in model training: {str(e)}")
            return {"status": "error", "error": str(e)}
    
    def _prepare_training_data(self, training_data: List[Dict[str, Any]]) -> Tuple[List[List[float]], List[float]]:
        """Prepare training data for ML models"""
        X = []
        y = []
        
        for record in training_data:
            if "actual_earning" in record and record["actual_earning"] is not None:
                # Prepare features
                features = record.get("features", {})
                feature_vector = self._prepare_feature_vector(features)
                X.append(feature_vector)
                y.append(record["actual_earning"])
        
        return X, y
    
    def get_prediction_summary(self) -> Dict[str, Any]:
        """Get comprehensive prediction system summary"""
        return {
            "system_status": "operational" if ML_AVAILABLE else "limited",
            "models_available": ML_AVAILABLE,
            "models_trained": self.models_trained,
            "training_data_size": len(self.earning_history),
            "market_trends_tracked": len(self.market_trends),
            "platform_multipliers": self.platform_multipliers,
            "task_type_multipliers": self.task_type_multipliers,
            "prediction_accuracy": {
                "estimated": 0.75 if self.models_trained else 0.60
            },
            "average_predicted_earning": np.mean([r["prediction"] for r in self.earning_history]) if self.earning_history else 0
        }