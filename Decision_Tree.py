import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
import os
import warnings


class DataPreprocessor:
    """
    ============================================================
    Class for data cleaning, encoding, and scaling
    ============================================================
    """
    
    def __init__(self, data):
        #Initialize the dataset
        self.data = data.copy()
        self.categorical_columns = None
        self.numerical_columns = None
        self.encoder = None
        self.scaler = None
        
    def handle_missing_values(self):
       # Handle missing values in the dataset if any exist
        
        missing_count = self.data.isnull().sum().sum()
        
        if missing_count > 0:
            print(f"Found {missing_count} missing values.")
            
            # Separate numerical and categorical columns for imputation
            num_cols = self.data.select_dtypes(include=[np.number]).columns
            cat_cols = self.data.select_dtypes(include=['object']).columns
            
            # Impute numerical columns with median strategy
            if len(num_cols) > 0:
                num_imputer = SimpleImputer(strategy='median')
                self.data[num_cols] = num_imputer.fit_transform(self.data[num_cols])
            
            # Impute categorical columns with most frequent value strategy
            if len(cat_cols) > 0:
                cat_imputer = SimpleImputer(strategy='most_frequent')
                self.data[cat_cols] = cat_imputer.fit_transform(self.data[cat_cols])
        else:
            print("No missing values found.")
        
        return self.data
    
    def encode_categorical_features(self):
        # Convert categorical features to numerical using OneHotEncoder

        
        # categorical columns
        self.categorical_columns = self.data.select_dtypes(include=['object']).columns.tolist()
        
        # Apply OneHotEncoder
        self.encoder = OneHotEncoder(sparse_output=False, drop='first')
        encoded_features = self.encoder.fit_transform(self.data[self.categorical_columns])
        
        # Get feature names
        encoded_feature_names = self.encoder.get_feature_names_out(self.categorical_columns)
        
        # Create DataFrame with encoded features
        encoded_df = pd.DataFrame(encoded_features, columns=encoded_feature_names, index=self.data.index)
        
        # Drop original categorical columns and add encoded features
        self.data = self.data.drop(columns=self.categorical_columns)
        self.data = pd.concat([self.data, encoded_df], axis=1)
        
        return self.data
    
    def apply_feature_scaling(self):
        # Apply Min-Max scaling
        
        # Separate target variable
        if 'charges' in self.data.columns:
            target = self.data['charges'].copy()
            features = self.data.drop('charges', axis=1)
        else:
            target = None
            features = self.data.copy()
        
        # Apply Min-Max Scaler
        self.scaler = MinMaxScaler()
        scaled_features = self.scaler.fit_transform(features)
        
        # Create DataFrame with scaled features
        scaled_df = pd.DataFrame(scaled_features, columns=features.columns, index=features.index)
        
        # Add back target variable if it exists
        if target is not None:
            scaled_df['charges'] = target
        
        self.data = scaled_df
        
        return self.data
    
    def get_processed_data(self):
        # Return the fully processed dataset
        return self.data


class DecisionTreeModel:
    """
    ===================================================================
    Class for training and evaluating Decision Tree Regression models
    ===================================================================
    """
    
    def __init__(self, data, target_column='charges', n_splits=5):
        # Initialize with dataset and parameters
        self.data = data
        self.target_column = target_column
        self.n_splits = n_splits
        self.X = data.drop(target_column, axis=1)
        self.y = data[target_column]
        self.models = {}
        self.results = {}
        
    def train_with_cross_validation(self, ccp_alpha_values=[0.0, 0.001, 0.01, 0.1]):
        # Train models with different ccp_alpha values using k-fold cross-validation
        
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=42)
        
        for alpha in ccp_alpha_values:
            fold_metrics = {
                'train_RMSE': [], 'test_RMSE': [],
                'train_MAE': [], 'test_MAE': [],
                'train_R2': [], 'test_R2': []
            }
            
            fold_num = 1
            for train_idx, test_idx in kf.split(self.X):
                # Split data
                X_train, X_test = self.X.iloc[train_idx], self.X.iloc[test_idx]
                y_train, y_test = self.y.iloc[train_idx], self.y.iloc[test_idx]
                
                # Train model
                model = DecisionTreeRegressor(ccp_alpha=alpha, random_state=42)
                model.fit(X_train, y_train)
                
                # Predictions
                y_train_pred = model.predict(X_train)
                y_test_pred = model.predict(X_test)
                
                # Calculate metrics
                train_RMSE = np.sqrt(mean_squared_error(y_train, y_train_pred))
                test_RMSE = np.sqrt(mean_squared_error(y_test, y_test_pred))
                train_MAE = mean_absolute_error(y_train, y_train_pred)
                test_MAE = mean_absolute_error(y_test, y_test_pred)
                train_R2 = r2_score(y_train, y_train_pred)
                test_R2 = r2_score(y_test, y_test_pred)

                fold_metrics['train_RMSE'].append(train_RMSE)
                fold_metrics['test_RMSE'].append(test_RMSE)
                fold_metrics['train_MAE'].append(train_MAE)
                fold_metrics['test_MAE'].append(test_MAE)
                fold_metrics['train_R2'].append(train_R2)
                fold_metrics['test_R2'].append(test_R2)
                
                fold_num += 1
            
            # Store average results
            self.results[alpha] = {
                'train_RMSE': np.mean(fold_metrics['train_RMSE']),
                'test_RMSE': np.mean(fold_metrics['test_RMSE']),
                'train_MAE': np.mean(fold_metrics['train_MAE']),
                'test_MAE': np.mean(fold_metrics['test_MAE']),
                'train_R2': np.mean(fold_metrics['train_R2']),
                'test_R2': np.mean(fold_metrics['test_R2']),
                'std_test_RMSE': np.std(fold_metrics['test_RMSE']),
                'std_test_R2': np.std(fold_metrics['test_R2'])
            }
            
            # Train final model on full dataset for this alpha
            final_model = DecisionTreeRegressor(ccp_alpha=alpha, random_state=42)
            final_model.fit(self.X, self.y)
            self.models[alpha] = final_model
            
            print(f"\n  Average Test RMSE: ${self.results[alpha]['test_RMSE']:,.2f} (±${self.results[alpha]['std_test_RMSE']:,.2f})")
            print(f"  Average Test R²: {self.results[alpha]['test_R2']:.4f} (±{self.results[alpha]['std_test_R2']:.4f})")
            print(f"  Tree Depth: {final_model.get_depth()}")
            print(f"  Number of Leaves: {final_model.get_n_leaves()}")
        
        return self.results
    
    def plot_results(self):
        # Visualize performance metrics across different ccp_alpha values
        alphas = list(self.results.keys())
        test_RMSE = [self.results[a]['test_RMSE'] for a in alphas]
        test_R2 = [self.results[a]['test_R2'] for a in alphas]
        test_MAE = [self.results[a]['test_MAE'] for a in alphas]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: RMSE vs ccp_alpha
        axes[0, 0].plot(alphas, test_RMSE, marker='o', linewidth=2, markersize=8, color='#e74c3c')
        axes[0, 0].set_xlabel('ccp_alpha (Pruning Parameter)', fontsize=11, fontweight='bold')
        axes[0, 0].set_ylabel('Test RMSE ($)', fontsize=11, fontweight='bold')
        axes[0, 0].set_title('Root Mean Squared Error vs Pruning', fontsize=12, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_xscale('log')
        
        # Plot 2: R² vs ccp_alpha
        axes[0, 1].plot(alphas, test_R2, marker='s', linewidth=2, markersize=8, color='#2ecc71')
        axes[0, 1].set_xlabel('ccp_alpha (Pruning Parameter)', fontsize=11, fontweight='bold')
        axes[0, 1].set_ylabel('Test R² Score', fontsize=11, fontweight='bold')
        axes[0, 1].set_title('R² Score vs Pruning', fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_xscale('log')
        
        # Plot 3: MAE vs ccp_alpha
        axes[1, 0].plot(alphas, test_MAE, marker='^', linewidth=2, markersize=8, color='#3498db')
        axes[1, 0].set_xlabel('ccp_alpha (Pruning Parameter)', fontsize=11, fontweight='bold')
        axes[1, 0].set_ylabel('Test MAE ($)', fontsize=11, fontweight='bold')
        axes[1, 0].set_title('Mean Absolute Error vs Pruning', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_xscale('log')
        
        # Plot 4: Comparison bar chart
        x_pos = np.arange(len(alphas))
        axes[1, 1].bar(x_pos, test_R2, color=['#3498db', '#2ecc71', '#f39c12', '#e74c3c'])
        axes[1, 1].set_xlabel('ccp_alpha', fontsize=11, fontweight='bold')
        axes[1, 1].set_ylabel('Test R² Score', fontsize=11, fontweight='bold')
        axes[1, 1].set_title('Model Comparison', fontsize=12, fontweight='bold')
        axes[1, 1].set_xticks(x_pos)
        axes[1, 1].set_xticklabels([str(a) for a in alphas])
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('model_performance.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def visualize_best_tree(self):
        # Visualize the best decision tree model
        best_alpha = min(self.results.keys(), key=lambda x: self.results[x]['test_RMSE'])
        best_model = self.models[best_alpha]
        
        plt.figure(figsize=(20, 10))
        plot_tree(best_model, 
                  feature_names=self.X.columns,
                  filled=True,
                  rounded=True,
                  fontsize=8,
                  max_depth=3)  # Limit depth for readability
        plt.title(f'Decision Tree Visualization (ccp_alpha = {best_alpha}, showing first 3 levels)', 
                  fontsize=14, fontweight='bold')
        plt.savefig('decision_tree_visualization.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def get_feature_importance(self):
       # Get and display feature importance from the best model
        best_alpha = min(self.results.keys(), key=lambda x: self.results[x]['test_RMSE'])
        best_model = self.models[best_alpha]
        
        importance = pd.DataFrame({
            'feature': self.X.columns,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Plot feature importance
        plt.figure(figsize=(10, 6))
        top = importance.head(6)
        plt.barh(range(len(top)), top['importance'])
        plt.yticks(range(len(top)), top['feature'])
        plt.xlabel('Importance', fontweight='bold')
        plt.ylabel('Feature', fontweight='bold')
        plt.title('Most Important Features', fontsize=12, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return importance
    
    def display_results_table(self):
        # Display comprehensive results table
        
        results_df = pd.DataFrame(self.results).T
        results_df.index.name = 'ccp_alpha'
        results_df = results_df.round(4)
        
        print(results_df.to_string())
        
        # Find best model
        best_alpha = min(self.results.keys(), key=lambda x: self.results[x]['test_RMSE'])
        print(f"\n{'='*80}")
        print(f"BEST MODEL: ccp_alpha = {best_alpha}")
        print(f"{'='*80}")
        print(f"Test RMSE: ${self.results[best_alpha]['test_RMSE']:,.2f}")
        print(f"Test MAE: ${self.results[best_alpha]['test_MAE']:,.2f}")
        print(f"Test R²: {self.results[best_alpha]['test_R2']:.4f}")
        
        return results_df


def main():

    data = pd.read_csv('insurance.csv')
    # Data Preprocessing    
    preprocessor = DataPreprocessor(data)
    preprocessor.handle_missing_values()
    preprocessor.encode_categorical_features()
    processed_data = preprocessor.apply_feature_scaling()
    
    # Decision Tree Regression Modeling
    dt_model = DecisionTreeModel(processed_data, target_column='charges', n_splits=5)
    results = dt_model.train_with_cross_validation(ccp_alpha_values=[0.0, 0.001, 0.01, 0.1])
    
    # Display results
    results_df = dt_model.display_results_table()
    dt_model.plot_results()
    dt_model.visualize_best_tree()
    feature_importance = dt_model.get_feature_importance()


if __name__ == "__main__":
    main()

