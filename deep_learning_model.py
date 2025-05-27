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
        label = torch.LongTensor(self.labels[idx])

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
            'labels': label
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
        
def train_model(model, train_loader, val_loader, device, num_epochs=10, learning_rate=2e-5):
    """Training loop with early stopping and learning rate scheduling"""
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2, verbose=True
    )
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.0, 2.0, 1.5]).to(device))  # Adjust weights based on class distribution
    
    f1_callback = F1ScoreCallback()
    best_f1 = 0
    patience = 5
    patience_counter = 0
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            tabular_features = batch['tabular_features'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask, tabular_features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        # Validation
        val_f1 = f1_callback(model, val_loader, device)
        scheduler.step(val_f1)
        
        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'Training Loss: {total_loss/len(train_loader):.4f}')
        print(f'Validation F1: {val_f1:.4f}')
        
        # Early stopping
        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print("Early stopping triggered")
            break
    
    # Load best model state
    model.load_state_dict(f1_callback.best_model_state)
    return model

def prepare_data(data_path, text_column, tabular_columns, target_column, test_size=0.2):
    """Prepare data for training"""
    # Load data
    df = pd.read_csv(data_path)
    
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

def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize tokenizer
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
    # Prepare data
    data = prepare_data(
        data_path=os.path.join(current_dir, 'train.csv'),
        text_column='text',  # This will be ignored if title and text columns exist
        tabular_columns=['year', 'month', 'day', 'country'],  # Mix of numerical and categorical features
        target_column='hazard-type'
    )
    
    # Print feature information
    print("\nFeature Information:")
    print(f"Numerical columns: {data['numeric_columns']}")
    print(f"Categorical columns: {data['categorical_columns']}")
    
    # Create datasets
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
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)
    
    # Initialize model
    model = MultiModalHazardModel(
        num_classes=len(data['label_encoder'].classes_),
        tabular_input_size=data['train_tabular'].shape[1]
    ).to(device)
    
    # Train model
    model = train_model(model, train_loader, val_loader, device)
    
    # Save model and preprocessing objects
    torch.save(model.state_dict(), 'hazard_model.pt')
    torch.save({
        'label_encoder': data['label_encoder'],
        'scaler': data['scaler'],
        'categorical_encoders': data['categorical_encoders'],
        'numeric_columns': data['numeric_columns'],
        'categorical_columns': data['categorical_columns']
    }, 'preprocessing.pt')

if __name__ == '__main__':
    main() 