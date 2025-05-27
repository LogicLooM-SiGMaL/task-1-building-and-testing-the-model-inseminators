#!/usr/bin/env python3
"""
Multi-Modal Deep Learning Model for Hazard Classification
Combines BERT for text processing with MLP for tabular features
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel, BertTokenizer
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings('ignore')

def collate_fn(batch):
    """Custom collate function to handle variable length inputs"""
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    tabular_features = torch.stack([item['tabular_features'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch]).squeeze()
    
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'tabular_features': tabular_features,
        'labels': labels
    }

def calculate_class_weights(labels, num_classes):
    """Calculate class weights based on class distribution"""
    # Convert labels to numpy for counting if it's a tensor
    if torch.is_tensor(labels):
        labels = labels.cpu().numpy()
    
    # Count class frequencies
    class_counts = np.bincount(labels, minlength=num_classes)
    total_samples = len(labels)
    
    # Calculate weights (inverse frequency)
    class_weights = total_samples / (num_classes * class_counts)
    # Replace inf weights with 1.0
    class_weights = np.nan_to_num(class_weights, nan=1.0, posinf=1.0, neginf=1.0)
    return torch.FloatTensor(class_weights)

class HazardDataset(Dataset):
    """Custom Dataset for loading hazard classification data"""
    def __init__(self, texts, tabular_features, labels, tokenizer, max_length=512):
        self.texts = texts
        self.tabular_features = tabular_features
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        tabular = torch.FloatTensor(self.tabular_features[idx])
        # Convert label to tensor instead of keeping as integer
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        # Tokenize text
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'tabular_features': tabular,
            'labels': label  # Now returning a tensor
        }

class MultiModalHazardModel(nn.Module):
    """Multi-modal model combining BERT and MLP"""
    def __init__(self, num_classes, tabular_input_size, bert_hidden_size=768, mlp_hidden_size=256):
        super().__init__()
        
        # BERT for text processing
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        
        # MLP for tabular features
        self.tabular_mlp = nn.Sequential(
            nn.Linear(tabular_input_size, mlp_hidden_size),
            nn.BatchNorm1d(mlp_hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(mlp_hidden_size, mlp_hidden_size // 2),
            nn.BatchNorm1d(mlp_hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Combined classification head
        combined_size = bert_hidden_size + mlp_hidden_size // 2
        self.classifier = nn.Sequential(
            nn.Linear(combined_size, mlp_hidden_size),
            nn.BatchNorm1d(mlp_hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(mlp_hidden_size, num_classes)
        )

    def forward(self, input_ids, attention_mask, tabular_features):
        # Process text through BERT
        bert_output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_features = bert_output.last_hidden_state[:, 0, :]  # Use [CLS] token
        
        # Process tabular features
        tabular_features = self.tabular_mlp(tabular_features)
        
        # Combine features
        combined = torch.cat([text_features, tabular_features], dim=1)
        
        # Classification
        logits = self.classifier(combined)
        return logits

class F1ScoreCallback:
    """Custom callback to track macro F1 score during training"""
    def __init__(self):
        self.best_f1 = 0
        self.best_model_state = None

    def __call__(self, model, val_loader, device):
        model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                tabular_features = batch['tabular_features'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = model(input_ids, attention_mask, tabular_features)
                preds = torch.argmax(outputs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        f1 = f1_score(all_labels, all_preds, average='macro')
        
        if f1 > self.best_f1:
            self.best_f1 = f1
            self.best_model_state = model.state_dict().copy()
        
        return f1

current_dir=os.path.dirname(os.path.abspath(__file__))
        
def prepare_data(data_path, text_column, tabular_columns, target_column, test_size=0.2):
    """Prepare data for training"""
    try:
        # Check if file exists
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")
            
        # Load data
        df = pd.read_csv(data_path)
        
        if df.empty:
            raise ValueError("The data file is empty")
            
        # Verify required columns exist
        missing_columns = []
        if text_column not in df.columns and not ('title' in df.columns and 'text' in df.columns):
            missing_columns.append(text_column)
        for col in tabular_columns:
            if col not in df.columns:
                missing_columns.append(col)
        if target_column not in df.columns:
            missing_columns.append(target_column)
            
        if missing_columns:
            raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")
        
        # Combine title and text columns if they exist
        if 'title' in df.columns and 'text' in df.columns:
            df['combined_text'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
            text_data = df['combined_text'].values
        else:
            # If no title/text columns, use the specified text column
            text_data = df[text_column].fillna('').values
        
        # Prepare tabular features
        tabular_data = df[tabular_columns].copy()
        
        # Identify numerical and categorical columns
        numeric_columns = tabular_data.select_dtypes(include=['int64', 'float64']).columns
        categorical_columns = tabular_data.select_dtypes(include=['object']).columns
        
        # Handle numerical features
        if len(numeric_columns) > 0:
            scaler = StandardScaler()
            tabular_data[numeric_columns] = scaler.fit_transform(tabular_data[numeric_columns].fillna(0))
        else:
            scaler = None
        
        # Handle categorical features
        categorical_encoders = {}
        for col in categorical_columns:
            encoder = LabelEncoder()
            tabular_data[col] = encoder.fit_transform(tabular_data[col].fillna('unknown'))
            categorical_encoders[col] = encoder
        
        # Convert to numpy array
        tabular_features = tabular_data.values
        
        # Prepare labels
        label_encoder = LabelEncoder()
        labels = label_encoder.fit_transform(df[target_column])
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            range(len(text_data)), labels, test_size=test_size, stratify=labels, random_state=42
        )
        
        return {
            'train_texts': text_data[X_train],
            'val_texts': text_data[X_val],
            'train_tabular': tabular_features[X_train],
            'val_tabular': tabular_features[X_val],
            'train_labels': y_train,
            'val_labels': y_val,
            'label_encoder': label_encoder,
            'scaler': scaler,
            'categorical_encoders': categorical_encoders,
            'numeric_columns': list(numeric_columns),
            'categorical_columns': list(categorical_columns)
        }
    
    except Exception as e:
        print(f"Error preparing data: {str(e)}")
        raise

def train_model(model, train_loader, val_loader, device, num_epochs=10, patience=3):
    """Train the multi-modal model with early stopping"""
    try:
        # Initialize optimizer and scheduler
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
        
        # Calculate class weights for weighted loss
        all_labels = []
        for batch in train_loader:
            # Convert to numpy and flatten if needed
            labels_np = batch['labels'].cpu().numpy()
            if labels_np.ndim == 0:  # If scalar
                all_labels.append(int(labels_np))
            else:  # If array
                all_labels.extend(labels_np.flatten())
                
        class_weights = calculate_class_weights(np.array(all_labels), model.classifier[-1].out_features)
        class_weights = class_weights.to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        
        # Initialize F1 score tracker and early stopping
        f1_callback = F1ScoreCallback()
        no_improve_count = 0
        
        print("\nStarting training...")
        for epoch in range(num_epochs):
            model.train()
            total_loss = 0
            num_batches = 0
            
            for batch in train_loader:
                try:
                    # Move batch to device
                    input_ids = batch['input_ids'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    tabular_features = batch['tabular_features'].to(device)
                    labels = batch['labels'].to(device)
                    
                    # Forward pass
                    optimizer.zero_grad()
                    outputs = model(input_ids, attention_mask, tabular_features)
                    loss = criterion(outputs, labels)
                    
                    # Backward pass with gradient clipping
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    
                    total_loss += loss.item()
                    num_batches += 1
                
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        if hasattr(torch.cuda, 'empty_cache'):
                            torch.cuda.empty_cache()
                        print("WARNING: Out of memory. Skipping this batch.")
                        optimizer.zero_grad()
                        continue
                    raise e
            
            # Calculate average loss for the epoch
            avg_loss = total_loss / num_batches
            
            # Evaluate on validation set
            model.eval()
            val_f1 = f1_callback(model, val_loader, device)
            
            # Update learning rate
            scheduler.step(val_f1)
            
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"Average training loss: {avg_loss:.4f}")
            print(f"Validation F1 score: {val_f1:.4f}")
            print(f"Learning rate: {optimizer.param_groups[0]['lr']:.2e}")
            print("-" * 50)
            
            # Early stopping check
            if val_f1 < f1_callback.best_f1:
                no_improve_count += 1
                if no_improve_count >= patience:
                    print(f"\nEarly stopping triggered after {epoch+1} epochs")
                    break
            else:
                no_improve_count = 0
        
        # Load best model state
        if f1_callback.best_model_state is not None:
            model.load_state_dict(f1_callback.best_model_state)
            print(f"\nBest validation F1 score: {f1_callback.best_f1:.4f}")
        
        return model
    
    except Exception as e:
        print(f"Error during training: {str(e)}")
        raise

def main():
    try:
        # Set device with better error handling
        if torch.cuda.is_available():
            device = torch.device("cuda")
            # Check GPU memory
            gpu_properties = torch.cuda.get_device_properties(0)
            print(f"Using GPU: {gpu_properties.name}")
            print(f"GPU Memory: {gpu_properties.total_memory / 1024**3:.1f} GB")
            
            # Set memory efficient settings
            torch.backends.cudnn.benchmark = True
        else:
            device = torch.device("cpu")
            print("No GPU available, using CPU")
    
        # Initialize tokenizer with better caching and error handling
        try:
            tokenizer = BertTokenizer.from_pretrained('bert-base-uncased', local_files_only=True)
            print("Using cached BERT tokenizer")
        except:
            print("Downloading BERT tokenizer...")
            tokenizer = BertTokenizer.from_pretrained('bert-base-uncased', local_files_only=False)
        
        # Prepare data with proper path handling
        data_path = os.path.join(current_dir, 'train.csv')
        data = prepare_data(
            data_path=data_path,
            text_column='text',  # This will be ignored if title and text columns exist
            tabular_columns=['year', 'month', 'day', 'country'],  # Mix of numerical and categorical features
            target_column='hazard-type'
        )
        
        # Print feature information
        print("\nFeature Information:")
        print(f"Numerical columns: {data['numeric_columns']}")
        print(f"Categorical columns: {data['categorical_columns']}")
        
        # Create datasets with error handling
        try:
            train_dataset = HazardDataset(
                data['train_texts'],
                data['train_tabular'],
                data['train_labels'],
                tokenizer
            )
            
            val_dataset = HazardDataset(
                data['val_texts'],
                data['val_tabular'],
                data['val_labels'],
                tokenizer
            )
        except Exception as e:
            print(f"Error creating datasets: {str(e)}")
            raise
        
        # Create dataloaders with custom collate function
        train_loader = DataLoader(
            train_dataset, 
            batch_size=16, 
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0  # Safer default for Windows
        )
        
        val_loader = DataLoader(
            val_dataset, 
            batch_size=32,
            collate_fn=collate_fn,
            num_workers=0  # Safer default for Windows
        )
        
        # Initialize model with error handling
        try:
            model = MultiModalHazardModel(
                num_classes=len(data['label_encoder'].classes_),
                tabular_input_size=data['train_tabular'].shape[1]
            ).to(device)
            
            # Print model architecture
            print("\nModel Architecture:")
            print(model)
            print(f"\nNumber of classes: {len(data['label_encoder'].classes_)}")
            print(f"Tabular input size: {data['train_tabular'].shape[1]}")
            
        except Exception as e:
            print(f"Error initializing model: {str(e)}")
            raise
        
        # Train model
        model = train_model(model, train_loader, val_loader, device)
        
        # Save model and preprocessing objects
        try:
            save_dir = os.path.join(current_dir, 'model_outputs')
            os.makedirs(save_dir, exist_ok=True)
            
            torch.save(model.state_dict(), os.path.join(save_dir, 'hazard_model.pt'))
            torch.save({
                'label_encoder': data['label_encoder'],
                'scaler': data['scaler'],
                'categorical_encoders': data['categorical_encoders'],
                'numeric_columns': data['numeric_columns'],
                'categorical_columns': data['categorical_columns']
            }, os.path.join(save_dir, 'preprocessing.pt'))
            
            print(f"\nModel and preprocessing objects saved to {save_dir}")
            
        except Exception as e:
            print(f"Error saving model: {str(e)}")
            raise
            
    except Exception as e:
        print(f"Error in main function: {str(e)}")
        raise

if __name__ == '__main__':
    main() 