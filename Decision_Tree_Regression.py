import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    Handles all data preprocessing: missing values, encoding, and scaling
    """
    
    def __init__(self, data):
        """Initialize with the dataset"""
        self.data = data.copy()
        self.encoder = None
        self.scaler = None
        
    def handle_missing_values(self):
        """Impute missing values if any exist"""
        print("\n" + "=" * 60)
        print("HANDLING MISSING VALUES")
        print("=" * 60)
        
        missing_count = self.data.isnull().sum().sum()
        
        if missing_count > 0:
            print(f"Found {missing_count} missing values. Applying imputation...")
            
            # Impute numerical columns with median
            num_cols = self.data.select_dtypes(include=[np.number]).columns
            if len(num_cols) > 0:
                num_imputer = SimpleImputer(strategy='median')
                self.data[num_cols] = num_imputer.fit_transform(self.data[num_cols])
                print("   ✓ Numerical columns imputed with median")
            
            # Impute categorical columns with most frequent value
            cat_cols = self.data.select_dtypes(include=['object']).columns
            if len(cat_cols) > 0:
                cat_imputer = SimpleImputer(strategy='most_frequent')
                self.data[cat_cols] = cat_imputer.fit_transform(self.data[cat_cols])
                print("   ✓ Categorical columns imputed with most frequent value")
        else:
            print("✓ No missing values detected. No imputation needed!")
        
        return self.data
    
    def encode_categorical_features(self):
        """Convert categorical features to numerical using OneHotEncoder"""
        print("\n" + "=" * 60)
        print("ENCODING CATEGORICAL FEATURES")
        print("=" * 60)
        
        categorical_columns = self.data.select_dtypes(include=['object']).columns.tolist()
        
        if len(categorical_columns) == 0:
            print("No categorical features to encode.")
            return self.data
        
        print(f"\nCategorical features to encode: {categorical_columns}")
        print("\nData BEFORE encoding (first 5 rows):")
        print(self.data[categorical_columns].head())
        
        # Apply OneHotEncoder
        self.encoder = OneHotEncoder(sparse_output=False, drop='first')
        encoded_features = self.encoder.fit_transform(self.data[categorical_columns])
        encoded_feature_names = self.encoder.get_feature_names_out(categorical_columns)
        encoded_df = pd.DataFrame(encoded_features, columns=encoded_feature_names, index=self.data.index)
        
        # Drop original categorical columns and add encoded ones
        self.data = self.data.drop(columns=categorical_columns)
        self.data = pd.concat([self.data, encoded_df], axis=1)
        
        print(f"\n✓ Encoding complete! Created {len(encoded_feature_names)} new binary features")
        print("\nData AFTER encoding (first 5 rows, showing new columns):")
        print(self.data[list(encoded_feature_names)].head())
        
        return self.data
    
    def apply_feature_scaling(self):
        """Apply Min-Max scaling to normalize feature values (except target variable)"""
        print("\n" + "=" * 60)
        print("FEATURE SCALING (Min-Max Normalization)")
        print("=" * 60)
        
        # Separate target variable (we don't scale the target)
        if 'charges' in self.data.columns:
            target = self.data['charges'].copy()
            features = self.data.drop('charges', axis=1)
        else:
            target = None
            features = self.data.copy()
        
        print("\nData BEFORE scaling (first 5 rows):")
        print(features.head())
        
        # Apply Min-Max Scaler: scaled_value = (value - min) / (max - min)
        self.scaler = MinMaxScaler()
        scaled_features = self.scaler.fit_transform(features)
        scaled_df = pd.DataFrame(scaled_features, columns=features.columns, index=features.index)
        
        # Add back target variable if it exists
        if target is not None:
            scaled_df['charges'] = target
        
        self.data = scaled_df
        
        print("\n✓ Scaling complete! All features normalized to [0, 1] range")
        print("   Note: 'charges' column kept in original scale for interpretability")
        print("\nData AFTER scaling (first 5 rows):")
        print(scaled_df.drop('charges', axis=1).head())
        
        return self.data
    
    def get_processed_data(self):
        """Return the fully processed dataset"""
        return self.data


class DecisionTreeRegressor:
    """
    Decision Tree Regressor implementation with cross-validation
    """
    
    def __init__(self, data, n_splits=5):
        """Initialize with processed data"""
        self.data = data
        self.n_splits = n_splits
        
        # Remove cost_category if it exists
        cols_to_drop = ['charges']
        if 'cost_category' in data.columns:
            cols_to_drop.append('cost_category')
        
        self.X = data.drop(cols_to_drop, axis=1)
        self.y = data['charges']
        self.models = {}
        self.results = {}
        
    def train_with_cross_validation(self, ccp_alpha_values=[0.0, 0.001, 0.01, 0.1]):
        """Train regressor models using K-Fold cross-validation"""
        print("\n" + "=" * 60)
        print("TRAINING DECISION TREE REGRESSOR")
        print("=" * 60)
        print(f"\nUsing {self.n_splits}-Fold Cross-Validation")
        print(f"Testing ccp_alpha values: {ccp_alpha_values}")
        
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=42)
        
        for alpha in ccp_alpha_values:
            print(f"\n{'='*40}")
            print(f"Training with ccp_alpha = {alpha}")
            print(f"{'='*40}")
            
            fold_metrics = {
                'train_rmse': [], 'test_rmse': [],
                'train_mae': [], 'test_mae': [],
                'train_r2': [], 'test_r2': []
            }
            
            fold_num = 1
            for train_idx, test_idx in kf.split(self.X):
                X_train, X_test = self.X.iloc[train_idx], self.X.iloc[test_idx]
                y_train, y_test = self.y.iloc[train_idx], self.y.iloc[test_idx]
                
                # Train model
                from sklearn.tree import DecisionTreeRegressor as SKLearnDTR
                model = SKLearnDTR(ccp_alpha=alpha, random_state=42)
                model.fit(X_train, y_train)
                
                # Predictions
                y_train_pred = model.predict(X_train)
                y_test_pred = model.predict(X_test)
                
                # Calculate metrics
                fold_metrics['train_rmse'].append(np.sqrt(mean_squared_error(y_train, y_train_pred)))
                fold_metrics['test_rmse'].append(np.sqrt(mean_squared_error(y_test, y_test_pred)))
                fold_metrics['train_mae'].append(mean_absolute_error(y_train, y_train_pred))
                fold_metrics['test_mae'].append(mean_absolute_error(y_test, y_test_pred))
                fold_metrics['train_r2'].append(r2_score(y_train, y_train_pred))
                fold_metrics['test_r2'].append(r2_score(y_test, y_test_pred))
                
                print(f"  Fold {fold_num}: RMSE = ${fold_metrics['test_rmse'][-1]:,.2f}, R² = {fold_metrics['test_r2'][-1]:.4f}")
                fold_num += 1
            
            # Store average results
            self.results[alpha] = {
                'train_rmse': np.mean(fold_metrics['train_rmse']),
                'test_rmse': np.mean(fold_metrics['test_rmse']),
                'train_mae': np.mean(fold_metrics['train_mae']),
                'test_mae': np.mean(fold_metrics['test_mae']),
                'train_r2': np.mean(fold_metrics['train_r2']),
                'test_r2': np.mean(fold_metrics['test_r2']),
                'std_test_rmse': np.std(fold_metrics['test_rmse']),
                'std_test_r2': np.std(fold_metrics['test_r2'])
            }
            
            # Train final model on full dataset
            from sklearn.tree import DecisionTreeRegressor as SKLearnDTR
            final_model = SKLearnDTR(ccp_alpha=alpha, random_state=42)
            final_model.fit(self.X, self.y)
            self.models[alpha] = final_model
            
            print(f"\n  Average Test RMSE: ${self.results[alpha]['test_rmse']:,.2f} (±${self.results[alpha]['std_test_rmse']:,.2f})")
            print(f"  Average Test R²: {self.results[alpha]['test_r2']:.4f} (±{self.results[alpha]['std_test_r2']:.4f})")
            print(f"  Tree Depth: {final_model.get_depth()}")
            print(f"  Number of Leaves: {final_model.get_n_leaves()}")
        
        return self.results
    
    def display_results_table(self):
        """Display comprehensive results table"""
        print("\n" + "=" * 80)
        print("REGRESSOR RESULTS TABLE")
        print("=" * 80)
        
        results_df = pd.DataFrame(self.results).T
        results_df.index.name = 'ccp_alpha'
        results_df = results_df.round(4)
        print(results_df.to_string())
        
        best_alpha = min(self.results.keys(), key=lambda x: self.results[x]['test_rmse'])
        print(f"\n{'='*80}")
        print(f"BEST REGRESSOR MODEL: ccp_alpha = {best_alpha}")
        print(f"{'='*80}")
        print(f"Test RMSE: ${self.results[best_alpha]['test_rmse']:,.2f}")
        print(f"Test MAE: ${self.results[best_alpha]['test_mae']:,.2f}")
        print(f"Test R²: {self.results[best_alpha]['test_r2']:.4f}")
        
        return results_df
