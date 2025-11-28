"""
Model training module for multi-target RandomForest regressors and classifiers.
"""

import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, classification_report
import joblib
import logging
from pathlib import Path

try:
    from .data_prep import DataPreprocessor
    from .insight_engine import InsightEngine
except ImportError:
    from data_prep import DataPreprocessor
    from insight_engine import InsightEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Handles training of RandomForest models with hyperparameter tuning."""
    
    def __init__(self):
        self.preprocessor = DataPreprocessor()
        self.insight_engine = InsightEngine()
        self.models = {}
        self.feature_names = []
        self.target_columns = [
            'current_speed',
            'free_flow_speed',
            'speed_reduction',
            'congestion_ratio',
            'severity_encoded'
        ]
        
    def train(self, traffic_path='C:/PROJECT/ML Projects/Katalyst_TOMTOM/Katathon-Hackathon/data/traffic.csv', pois_path='C:/PROJECT/ML Projects/Katalyst_TOMTOM/Katathon-Hackathon/data/pois.csv', 
              test_size=0.2, random_state=42, tune_hyperparameters=True):
        """
        Train regression and classification models with cross-validation.
        
        Args:
            traffic_path: Path to traffic CSV
            pois_path: Path to POI CSV
            test_size: Test set proportion
            random_state: Random seed
            tune_hyperparameters: Whether to perform hyperparameter tuning
            
        Returns:
            Dictionary with model performance metrics
        """
        logger.info("="*80)
        logger.info("STARTING MODEL TRAINING")
        logger.info("="*80)
        
        # Load and prepare data
        traffic_df, pois_df = self.preprocessor.load_data(traffic_path, pois_path)
        merged_df = self.preprocessor.merge_data(traffic_df, pois_df)
        engineered_df = self.preprocessor.engineer_features(merged_df)
        
        # Prepare training data
        X, targets_df, feature_names = self.preprocessor.prepare_training_data(
            engineered_df,
            target_columns=self.target_columns
        )
        
        self.feature_names = feature_names
        target_names = list(targets_df.columns)
        self.target_columns = target_names
        
        # Split data
        X_train, X_test, y_train_df, y_test_df = train_test_split(
            X, targets_df, test_size=test_size, random_state=random_state
        )
        
        logger.info(f"Training set size: {X_train.shape[0]}")
        logger.info(f"Test set size: {X_test.shape[0]}")
        logger.info(f"Train/test split: {int((1-test_size)*100)}% / {int(test_size*100)}%")
        
        metrics = {}
        self.models = {}
        feature_importance_dict = {}
        
        for target in target_names:
            logger.info("\n" + "-"*80)
            logger.info(f"📊 TRAINING MODEL FOR: {target}")
            logger.info("-"*80)
            
            y_train = y_train_df[target].values
            y_test = y_test_df[target].values
            
            # ✅ FIX 1: Use classifier for severity
            if target == 'severity_encoded':
                logger.info("   Using RandomForestClassifier for severity")
                
                if tune_hyperparameters:
                    best_model, cv_scores = self._train_classifier_with_tuning(
                        X_train, y_train, random_state
                    )
                else:
                    best_model = RandomForestClassifier(
                        n_estimators=100,
                        max_depth=15,
                        min_samples_split=5,
                        min_samples_leaf=2,
                        random_state=random_state,
                        n_jobs=-1
                    )
                    best_model.fit(X_train, y_train)
                    
                    # ✅ FIX 2: Cross-validation for classifier
                    cv_scores = cross_val_score(
                        best_model, X_train, y_train, 
                        cv=5, scoring='accuracy', n_jobs=-1
                    )
                    logger.info(f"   📊 CV Accuracy (5-fold): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
                
                # Evaluate classifier
                y_pred_test = best_model.predict(X_test)
                test_accuracy = accuracy_score(y_test, y_pred_test)
                
                logger.info(f"   ✓ Test Accuracy: {test_accuracy:.3f}")
                logger.info(f"\n   Classification Report:")
                logger.info(f"\n{classification_report(y_test, y_pred_test, zero_division=0)}")
                
                metrics[target] = {
                    'test_accuracy': test_accuracy,
                    'cv_scores': cv_scores.tolist()
                }
                
            else:
                # ✅ Regressor for continuous targets
                logger.info("   Using RandomForestRegressor")
                
                if tune_hyperparameters:
                    best_model, cv_scores = self._train_regressor_with_tuning(
                        X_train, y_train, random_state
                    )
                else:
                    best_model = RandomForestRegressor(
                        n_estimators=100,
                        max_depth=15,
                        min_samples_split=5,
                        min_samples_leaf=2,
                        random_state=random_state,
                        n_jobs=-1,
                        verbose=1
                    )
                    best_model.fit(X_train, y_train)
                    
                    # ✅ FIX 2: Cross-validation for regressor
                    cv_scores = cross_val_score(
                        best_model, X_train, y_train, 
                        cv=5, scoring='r2', n_jobs=-1
                    )
                    logger.info(f"   📊 CV R² (5-fold): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
                
                # Evaluate regressor
                y_pred_train = best_model.predict(X_train)
                y_pred_test = best_model.predict(X_test)
                
                train_r2 = r2_score(y_train, y_pred_train)
                test_r2 = r2_score(y_test, y_pred_test)
                train_mae = mean_absolute_error(y_train, y_pred_train)
                test_mae = mean_absolute_error(y_test, y_pred_test)
                
                logger.info(f"   ✓ Train R²: {train_r2:.3f} | Test R²: {test_r2:.3f}")
                logger.info(f"   ✓ Train MAE: {train_mae:.2f} | Test MAE: {test_mae:.2f}")
                
                metrics[target] = {
                    'train_r2': train_r2,
                    'test_r2': test_r2,
                    'train_mae': train_mae,
                    'test_mae': test_mae,
                    'cv_scores': cv_scores.tolist()
                }
            
            # Collect feature importance
            importances = best_model.feature_importances_
            feature_importance_dict[target] = dict(zip(feature_names, importances))
            
            self.models[target] = best_model
        
        # Calculate aggregated POI importance
        poi_importance = self._calculate_poi_importance(feature_importance_dict, feature_names)
        
        # Save models + POI importance
        self.save_models(poi_importance)
        
        # Save insight scoring engine
        self.insight_engine.save_insight_engine()
        
        logger.info("\n" + "="*80)
        logger.info("✅ ALL MODELS TRAINED SUCCESSFULLY!")
        logger.info("="*80)
        
        return metrics
    
    def _train_regressor_with_tuning(self, X_train, y_train, random_state):
        """
        ✅ FIX 3: Train regressor with hyperparameter tuning.
        """
        logger.info("   🔍 Performing hyperparameter tuning...")
        
        param_distributions = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None]
        }
        
        rf = RandomForestRegressor(random_state=random_state, n_jobs=-1)
        
        random_search = RandomizedSearchCV(
            rf,
            param_distributions,
            n_iter=20,  # Try 20 random combinations
            cv=3,
            scoring='r2',
            n_jobs=-1,
            random_state=random_state,
            verbose=0
        )
        
        random_search.fit(X_train, y_train)
        
        logger.info(f"   ✨ Best params: {random_search.best_params_}")
        logger.info(f"   ✨ Best CV R²: {random_search.best_score_:.3f}")
        
        # Get CV scores with best model
        cv_scores = cross_val_score(
            random_search.best_estimator_, 
            X_train, y_train, 
            cv=5, scoring='r2', n_jobs=-1
        )
        logger.info(f"   📊 CV R² (5-fold): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
        
        return random_search.best_estimator_, cv_scores
    
    def _train_classifier_with_tuning(self, X_train, y_train, random_state):
        """
        ✅ FIX 3: Train classifier with hyperparameter tuning.
        """
        logger.info("   🔍 Performing hyperparameter tuning...")
        
        param_distributions = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None],
            'class_weight': ['balanced', 'balanced_subsample', None]
        }
        
        rf = RandomForestClassifier(random_state=random_state, n_jobs=-1)
        
        random_search = RandomizedSearchCV(
            rf,
            param_distributions,
            n_iter=20,
            cv=3,
            scoring='accuracy',
            n_jobs=-1,
            random_state=random_state,
            verbose=0
        )
        
        random_search.fit(X_train, y_train)
        
        logger.info(f"   ✨ Best params: {random_search.best_params_}")
        logger.info(f"   ✨ Best CV Accuracy: {random_search.best_score_:.3f}")
        
        # Get CV scores with best model
        cv_scores = cross_val_score(
            random_search.best_estimator_, 
            X_train, y_train, 
            cv=5, scoring='accuracy', n_jobs=-1
        )
        logger.info(f"   📊 CV Accuracy (5-fold): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
        
        return random_search.best_estimator_, cv_scores
    
    def _calculate_poi_importance(self, feature_importance_dict, feature_names):
        """Calculate average importance for POI categories (aggregated)."""
        
        aggregation_map = {
            'RESIDENTIAL': ['RESIDENTIAL_ACCOMMODATION', 'HOTEL_MOTEL', 'HOLIDAY_RENTAL'],
            'PARK': ['PARK_RECREATION_AREA', 'CAMPING_GROUND'],
            'ENTERTAINMENT': ['ENTERTAINMENT', 'NIGHTLIFE', 'CINEMA', 'THEATER', 
                             'CLUB_ASSOCIATION', 'AMUSEMENT_PARK'],
            'RESTAURANT': ['RESTAURANT', 'CAFE_PUB', 'RESTAURANT_AREA'],
            'INDUSTRIAL': ['INDUSTRIAL_BUILDING', 'MANUFACTURING_FACILITY'],
            'TRANSPORT': ['PUBLIC_TRANSPORT_STOP', 'RAILWAY_STATION', 'FERRY_TERMINAL'],
            'RETAIL': ['SHOP', 'SHOPPING_CENTER', 'MARKET'],
            'OFFICE': ['COMPANY', 'BUSINESS_PARK', 'COMMERCIAL_BUILDING'],
            'HEALTHCARE': ['HOSPITAL_POLYCLINIC', 'DOCTOR', 'PHARMACY'],
            'EDUCATION': ['SCHOOL', 'COLLEGE_UNIVERSITY', 'LIBRARY']
        }
        
        # Collect raw importance
        raw_importance = {}
        poi_cols = [col for col in feature_names if col.endswith('_normalized') and 
                    not col.startswith('frc_')]
        
        for target, importances in feature_importance_dict.items():
            for poi_col in poi_cols:
                if poi_col in importances:
                    base_name = poi_col.replace('_normalized', '')
                    raw_importance[base_name] = raw_importance.get(base_name, 0) + importances[poi_col]
        
        # Average across targets
        num_models = len(feature_importance_dict)
        raw_importance = {k: v / num_models for k, v in raw_importance.items()}
        
        # Aggregate importance
        aggregated_importance = {}
        for category, poi_list in aggregation_map.items():
            category_importance = 0
            count = 0
            for poi in poi_list:
                if poi in raw_importance:
                    category_importance += raw_importance[poi]
                    count += 1
            if count > 0:
                aggregated_importance[category] = category_importance / count
        
        logger.info("\n📊 Aggregated POI Feature Importance:")
        for poi, importance in sorted(aggregated_importance.items(), key=lambda x: x[1], reverse=True):
            logger.info(f"   {poi}: {importance:.4f}")
        
        return aggregated_importance

    def save_models(self, poi_importance=None, model_dir='models'):
        """Save models + POI importance."""
        Path(model_dir).mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'models': self.models,
            'scaler': self.preprocessor.scaler,
            'location_encoder': self.preprocessor.location_encoder,
            'frc_encoder': self.preprocessor.frc_encoder,
            'poi_columns': self.preprocessor.poi_columns,
            'poi_min_max': self.preprocessor.poi_min_max,
            'feature_column_order': getattr(self.preprocessor, 'feature_column_order', []),
            'target_columns': self.target_columns,
            'poi_importance': poi_importance,
            'is_fitted': self.preprocessor.is_fitted
        }
        
        model_path = Path(model_dir) / 'traffic_predictor.pkl'
        joblib.dump(model_data, model_path)
        logger.info(f"✅ All models + preprocessor + POI importance saved to: {model_path}")
        logger.info(f"   Models included: {list(self.models.keys())}")
    
    def load_models(self, model_dir='models'):
        """Load trained models + preprocessor from single pkl file."""
        model_path = Path(model_dir) / 'traffic_predictor.pkl'
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found at {model_path}")
        
        model_data = joblib.load(model_path)
        
        self.models = model_data['models']
        self.target_columns = model_data.get('target_columns', list(self.models.keys()))
        
        preprocessor_state = {
            'scaler': model_data['scaler'],
            'location_encoder': model_data['location_encoder'],
            'frc_encoder': model_data['frc_encoder'],
            'poi_columns': model_data['poi_columns'],
            'poi_min_max': model_data.get('poi_min_max', {}),
            'feature_column_order': model_data.get('feature_column_order', []),
            'is_fitted': model_data.get('is_fitted', True)
        }
        self.preprocessor.set_preprocessor_state(preprocessor_state)
        
        logger.info(f"✅ Models loaded from {model_path}")
        logger.info(f"   Targets: {self.target_columns}")


if __name__ == '__main__':
    trainer = ModelTrainer()
    
    # Train with hyperparameter tuning (set to False for faster training)
    metrics = trainer.train(tune_hyperparameters=True)
    
    print("\n" + "="*80)
    print("FINAL METRICS SUMMARY")
    print("="*80)
    for target, target_metrics in metrics.items():
        print(f"\n{target}:")
        if 'test_r2' in target_metrics:
            print(f"  Test R²: {target_metrics['test_r2']:.4f}")
            print(f"  Test MAE: {target_metrics['test_mae']:.2f}")
            print(f"  CV R² (5-fold): {np.mean(target_metrics['cv_scores']):.4f} ± {np.std(target_metrics['cv_scores']):.4f}")
        else:
            print(f"  Test Accuracy: {target_metrics['test_accuracy']:.4f}")
            print(f"  CV Accuracy (5-fold): {np.mean(target_metrics['cv_scores']):.4f} ± {np.std(target_metrics['cv_scores']):.4f}")

