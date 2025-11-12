import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.autograd import Function
import open_clip
from tqdm import tqdm
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
from collections import Counter

# Import our modules
from config import create_config, LABEL_NAMES
from utils import (setup_logging, set_seed, compute_class_weights, 
                  plot_training_history, evaluate_model_performance, 
                  save_results, load_captions_data)
from dataset import (prepare_dataset, create_data_splits, create_data_transforms, 
                   create_dataloaders)


class GradientReversalFunction(Function):
    """Gradient reversal layer for adversarial training"""
    
    @staticmethod
    def forward(ctx, x, lambda_param):
        ctx.lambda_param = lambda_param
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_param, None


class SpeciesAdversarialMultiModal(nn.Module):
    """Species-Adversarial Multimodal Wildlife Captivity Detection using CLIP architecture"""
    
    def __init__(self, num_species: int = 9, device: str = "cuda"):
        super().__init__()
        self.device = torch.device(device)
        self.num_species = num_species
        self.lambda_domain = 0.0  
        
        # Load CLIP model 
        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            'ViT-B-16', pretrained='openai'
        )
        self.clip_model = self.clip_model.to(self.device)
        
        # Freeze CLIP model
        for param in self.clip_model.parameters():
            param.requires_grad = False
        
        # Get feature dimensions
        self._determine_feature_dimensions()
        
        # Shared feature extractor (this is where species-invariant features are learned)
        self.shared_features = nn.Sequential(
            nn.Linear(self.combined_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.BatchNorm1d(512)
        )
        
        # Captivity classifier (main task)
        self.captivity_classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2)  # Wild=0, Captive=1
        )
        
        # Stronger species discriminator (adversarial task)
        self.species_discriminator = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.2),
            nn.Linear(128, self.num_species)
        )
        
    
    def _determine_feature_dimensions(self):
        """Determine CLIP feature dimensions"""
        with torch.no_grad():
            # Create dummy inputs
            dummy_image = torch.randn(1, 3, 224, 224).to(self.device)
            dummy_text = torch.randint(0, 49408, (1, 77)).to(self.device)
            
            # Get feature dimensions
            image_features = self.clip_model.encode_image(dummy_image)
            text_features = self.clip_model.encode_text(dummy_text)
            
            self.image_dim = image_features.shape[1]
            self.text_dim = text_features.shape[1]
            self.combined_dim = self.image_dim + self.text_dim
    
    def update_lambda(self, epoch: int, total_epochs: int):
        
        # Immediate gradual increase from epoch 0
        progress = epoch / total_epochs
        # Cap lambda at 0.3 (conservative maximum) increased to 0.15 at start for added pressure
        self.lambda_domain = 0.15 + (progress * 0.15)
        
    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with adversarial training"""
        # Ensure inputs are on correct device
        images = batch['image'].to(self.device)
        text = batch['text'].to(self.device)
        
        with torch.no_grad():
            # Get CLIP features 
            image_features = self.clip_model.encode_image(images)
            text_features = self.clip_model.encode_text(text)
            
            # Normalize features
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        # Concatenate features 
        combined_features = torch.cat([image_features, text_features], dim=-1)
        
        # Extract shared features 
        shared_features = self.shared_features(combined_features)
        
        # Captivity classification (main task)
        captivity_logits = self.captivity_classifier(shared_features)
        
        # Species classification with gradient reversal (adversarial task)
        reversed_features = GradientReversalFunction.apply(shared_features, self.lambda_domain)
        species_logits = self.species_discriminator(reversed_features)
        
        return captivity_logits, species_logits


class SpeciesAdversarialTrainer:
    """Trainer for species-adversarial multimodal model"""
    
    def __init__(self, config, species_to_idx: Dict[str, int], logger):
        self.config = config
        self.logger = logger
        self.device = torch.device(config.device)
        self.species_to_idx = species_to_idx
        
        # Initialize model
        self.model = SpeciesAdversarialMultiModal(
            num_species=len(species_to_idx), 
            device=config.device
        ).to(self.device)
        
        # Training state
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        self.best_model_state = None
        self.best_epoch = 0
        self.no_improve_count = 0
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'train_captivity_loss': [],
            'train_species_loss': [],
            'train_species_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': [],
            'lambda_values': [],
            'val_f1': [],
            'val_auc': []
        }
    
    def setup_training(self, train_labels: List[int]):
        """Setup training components"""
        # Compute class weights for captivity detection
        if self.config.training.use_class_weights:
            class_weights = compute_class_weights(
                train_labels, 
                self.config.training.captive_weight_multiplier
            ).to(self.device)
            self.captivity_criterion = nn.CrossEntropyLoss(weight=class_weights)
            self.logger.info(f"Using captivity class weights: {class_weights.cpu().numpy()}")
        else:
            self.captivity_criterion = nn.CrossEntropyLoss()
        
        # Species classification loss (unweighted)
        self.species_criterion = nn.CrossEntropyLoss()
        
        # Setup optimizer - only for trainable parameters
        trainable_params = []
        trainable_params.extend(self.model.shared_features.parameters())
        trainable_params.extend(self.model.captivity_classifier.parameters())
        trainable_params.extend(self.model.species_discriminator.parameters())
        
        self.optimizer = optim.AdamW(
            trainable_params,
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay
        )
        
        # Setup scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=3, verbose=True
        )
        
        trainable_count = sum(p.numel() for p in trainable_params if p.requires_grad)
        self.logger.info(f"Trainable parameters: {trainable_count:,}")
        self.logger.info(f"Species mapping: {self.species_to_idx}")
    
    def pretrain_discriminator(self, train_loader: DataLoader, num_epochs: int = 3) -> bool:
        """Pre-train species discriminator before adversarial training"""
        self.logger.info("Pre-training species discriminator...")
        
        # Separate optimizer for discriminator only
        discriminator_optimizer = optim.Adam(
            self.model.species_discriminator.parameters(),
            lr=self.config.training.learning_rate * 3,  # Higher LR for discriminator
            weight_decay=self.config.training.weight_decay
        )
        
        self.model.train()
        self.model.lambda_domain = 0.0  # No gradient reversal during pre-training
        
        for epoch in range(num_epochs):
            running_loss = 0.0
            running_correct = 0
            total_samples = 0
            
            progress_bar = tqdm(train_loader, desc=f"Pretrain Discriminator Epoch {epoch+1}")
            
            for batch in progress_bar:
                if batch is None:
                    continue
                
                discriminator_optimizer.zero_grad()
                
                # Forward pass through shared features (frozen during pretraining)
                with torch.no_grad():
                    images = batch['image'].to(self.device)
                    text = batch['text'].to(self.device)
                    
                    # CLIP features
                    image_features = self.model.clip_model.encode_image(images)
                    text_features = self.model.clip_model.encode_text(text)
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                    combined_features = torch.cat([image_features, text_features], dim=-1)
                    shared_features = self.model.shared_features(combined_features)
                
                # Train only species discriminator
                species_logits = self.model.species_discriminator(shared_features)
                species_labels = batch['species_label'].to(self.device)
                species_loss = self.species_criterion(species_logits, species_labels)
                
                species_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.species_discriminator.parameters(), max_norm=2.0)
                discriminator_optimizer.step()
                
                # Statistics
                _, predicted = species_logits.max(1)
                running_correct += predicted.eq(species_labels).sum().item()
                total_samples += species_labels.size(0)
                running_loss += species_loss.item() * species_labels.size(0)
                
                # Update progress
                acc = 100.0 * running_correct / total_samples
                progress_bar.set_postfix({
                    'Loss': f'{running_loss / total_samples:.4f}',
                    'Acc': f'{acc:.2f}%'
                })
            
            epoch_acc = 100.0 * running_correct / total_samples
            epoch_loss = running_loss / total_samples
            self.logger.info(f"Pretrain Epoch {epoch+1}: Loss={epoch_loss:.4f}, Acc={epoch_acc:.2f}%")
            
            # Check if discriminator is learning
            if epoch_acc < 25:  # Should be better than random (11% for 9 classes)
                self.logger.warning(f"Discriminator not learning well (Acc={epoch_acc:.2f}%)")
            else:
                self.logger.info(f"Discriminator learning successfully")
        
        final_success = epoch_acc > 25
        if final_success:
            self.logger.info("Discriminator pre-training completed successfully!")
        else:
            self.logger.error("Discriminator pre-training failed! Consider increasing epochs or learning rate.")
        
        return final_success
    
    def compute_adversarial_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute adversarial loss with captivity and species components"""
        captivity_logits, species_logits = self.model(batch)
        
        # Captivity loss (main task)
        captivity_labels = batch['label'].to(self.device)
        captivity_loss = self.captivity_criterion(captivity_logits, captivity_labels)
        
        # Species loss (adversarial task)
        species_labels = batch['species_label'].to(self.device)
        species_loss = self.species_criterion(species_logits, species_labels)
        
        # Combined loss
        #total_loss = captivity_loss + self.model.lambda_domain * species_loss
        total_loss = captivity_loss + species_loss
        
        return total_loss, captivity_loss, species_loss
    
    def train_epoch(self, train_loader: DataLoader, epoch: int) -> Tuple[float, float, float, float, float]:
        """Train for one epoch with adversarial learning"""
        self.model.train()
        
        # Update lambda for progressive adversarial training
        self.model.update_lambda(epoch, self.config.training.num_epochs)
        
        running_total_loss = 0.0
        running_captivity_loss = 0.0
        running_species_loss = 0.0
        running_captivity_correct = 0
        running_species_correct = 0  
        total_samples = 0
        
        progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch+1}")
        
        for batch_idx, batch in enumerate(progress_bar):
            if batch is None:
                continue
            
            self.optimizer.zero_grad()
            
            # Compute adversarial loss
            total_loss, captivity_loss, species_loss = self.compute_adversarial_loss(batch)
            
            # Backward pass
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Statistics
            with torch.no_grad():  # No gradients needed for metrics
                captivity_logits, species_logits = self.model(batch)
                
                # Captivity accuracy (main task - should stay high)
                captivity_labels = batch['label'].to(self.device)
                _, captivity_predicted = captivity_logits.max(1)
                running_captivity_correct += captivity_predicted.eq(captivity_labels).sum().item()
                
                # NEW: Discriminator accuracy (should DECREASE over time)
                species_labels = batch['species_label'].to(self.device)
                _, species_predicted = species_logits.max(1)
                running_species_correct += species_predicted.eq(species_labels).sum().item()
                
                total_samples += captivity_labels.size(0)
            
            # Running losses
            running_total_loss += total_loss.item() * captivity_labels.size(0)
            running_captivity_loss += captivity_loss.item() * captivity_labels.size(0)
            running_species_loss += species_loss.item() * captivity_labels.size(0)
            
            # Update progress bar
            current_cap_acc = 100.0 * running_captivity_correct / total_samples
            current_spe_acc = 100.0 * running_species_correct / total_samples  
            
            progress_bar.set_postfix({
                'Cap Acc': f'{current_cap_acc:.1f}%',
                'Spe Acc': f'{current_spe_acc:.1f}%',  
                'λ': f'{self.model.lambda_domain:.3f}'
            })
        
        epoch_total_loss = running_total_loss / total_samples
        epoch_captivity_loss = running_captivity_loss / total_samples
        epoch_species_loss = running_species_loss / total_samples
        epoch_captivity_acc = 100.0 * running_captivity_correct / total_samples
        epoch_species_acc = 100.0 * running_species_correct / total_samples 
        
        return epoch_total_loss, epoch_captivity_loss, epoch_species_loss, epoch_captivity_acc, epoch_species_acc
        
    def validate_epoch(self, val_loader: DataLoader) -> Tuple[float, float, Dict[str, float]]:
        """Validate for one epoch (only captivity performance matters)"""
        self.model.eval()
        running_captivity_loss = 0.0
        all_predictions = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                if batch is None:
                    continue
                
                captivity_logits, _ = self.model(batch)
                labels = batch['label'].to(self.device)
                
                captivity_loss = self.captivity_criterion(captivity_logits, labels)
                running_captivity_loss += captivity_loss.item() * labels.size(0)
                
                # Get predictions and probabilities for captivity
                probs = F.softmax(captivity_logits, dim=1)
                _, predicted = captivity_logits.max(1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of captive class
        
        val_captivity_loss = running_captivity_loss / len(val_loader.dataset)
        val_acc = 100.0 * sum(p == l for p, l in zip(all_predictions, all_labels)) / len(all_labels)
        
        # Calculate additional metrics
        metrics, _ = evaluate_model_performance(
            all_labels, all_predictions, all_probs, LABEL_NAMES
        )
        
        return val_captivity_loss, val_acc, metrics
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict[str, Any]:
        """ Full training loop with discriminator pre-training"""
        
        # STEP 1: Pre-train discriminator
        pretrain_success = self.pretrain_discriminator(train_loader, num_epochs=3)
        
        if not pretrain_success:
            self.logger.error("Discriminator pre-training failed! Continuing anyway...")
        
        # STEP 2: Regular adversarial training
        self.logger.info("Starting adversarial training with pre-trained discriminator...")
        
        for epoch in range(self.config.training.num_epochs):
            self.logger.info(f"\nEpoch {epoch+1}/{self.config.training.num_epochs}")
            self.logger.info("-" * 70)
            
            # Training
            train_total_loss, train_cap_loss, train_spe_loss, train_cap_acc, train_spe_acc = self.train_epoch(
            train_loader, epoch
            )
            
            # Validation (only captivity performance)
            val_cap_loss, val_acc, val_metrics = self.validate_epoch(val_loader)
            
            # Update scheduler
            self.scheduler.step(val_cap_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Log metrics
            self.logger.info(f"Train - Cap Acc: {train_cap_acc:.2f}%, Species Disc Acc: {train_spe_acc:.2f}% ← Should decrease!")
            self.logger.info(f"Train - Total: {train_total_loss:.4f}, Captivity: {train_cap_loss:.4f}, "
                        f"Species: {train_spe_loss:.4f}")
            self.logger.info(f"Val - Captivity Loss: {val_cap_loss:.4f}, Acc: {val_acc:.2f}%")
            self.logger.info(f"Lambda: {self.model.lambda_domain:.3f}, LR: {current_lr:.2e}")
            
            # Save history
            self.history['train_loss'].append(train_total_loss)
            self.history['train_acc'].append(train_cap_acc)
            self.history['train_species_acc'].append(train_spe_acc)  # NEW
            self.history['train_captivity_loss'].append(train_cap_loss)
            self.history['train_species_loss'].append(train_spe_loss)
            self.history['val_loss'].append(val_cap_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(current_lr)
            self.history['lambda_values'].append(self.model.lambda_domain)
            self.history['val_f1'].append(val_metrics['f1_score'])
            self.history['val_auc'].append(val_metrics['auc_roc'])
            
            # Check for improvement (based on captivity loss)
            if val_cap_loss < self.best_val_loss:
                self.best_val_loss = val_cap_loss
                self.best_val_acc = val_acc
                self.best_model_state = self.model.state_dict().copy()
                self.best_epoch = epoch
                self.no_improve_count = 0
                
                # Save best model
                model_path = os.path.join(self.config.data.output_dir, 'models', 'best_species_adversarial.pth')
                torch.save(self.best_model_state, model_path)
                self.logger.info(f"New best model saved (Val Captivity Loss: {val_cap_loss:.4f})")
            else:
                self.no_improve_count += 1
                self.logger.info(f"No improvement for {self.no_improve_count} epochs")
            
            # Early stopping
            if self.no_improve_count >= self.config.training.patience:
                self.logger.info(f"Early stopping triggered after epoch {epoch+1}")
                break
        
        # Load best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            self.logger.info(f"Loaded best model from epoch {self.best_epoch+1}")
        
        return {
            'best_epoch': self.best_epoch,
            'best_val_loss': self.best_val_loss,
            'best_val_acc': self.best_val_acc,
            'history': self.history
        }
    
    def evaluate(self, test_loader: DataLoader) -> Dict[str, Any]:
        """Evaluate model on test set with comprehensive debugging"""
        self.logger.info("Evaluating species-adversarial model on test set...")
        
        self.model.eval()
        all_predictions = []
        all_labels = []
        all_probs = []
        all_species = []
        
        # Additional: Track species discrimination performance (for analysis)
        all_species_predictions = []
        all_species_labels = []
        all_species_logits = []  # Save raw logits for debugging
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(test_loader, desc="Testing")):
                if batch is None:
                    continue
                
                captivity_logits, species_logits = self.model(batch)
                
                labels = batch['label'].to(self.device)
                species = batch.get('species', ['unknown'] * len(labels))
                species_labels = batch['species_label'].to(self.device)
                
                # Captivity predictions
                probs = F.softmax(captivity_logits, dim=1)
                _, predicted = captivity_logits.max(1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())
                all_species.extend(species)
                
                # Species predictions (for analysis)
                _, species_predicted = species_logits.max(1)
                all_species_predictions.extend(species_predicted.cpu().numpy())
                all_species_labels.extend(species_labels.cpu().numpy())
                all_species_logits.extend(species_logits.cpu().numpy())
                
                # Print first batch details for debugging
                if batch_idx == 0:
                    print(f"\nDEBUGGING FIRST BATCH:")
                    print(f"Species in batch: {species[:5]}...")  # First 5 species names
                    print(f"Species labels: {species_labels.cpu().numpy()[:5]}...")  # First 5 species indices
                    print(f"Species logits shape: {species_logits.shape}")
                    print(f"Species logits (first 3 samples):")
                    for i in range(min(3, species_logits.shape[0])):
                        print(f"  Sample {i}: {species_logits[i].cpu().numpy()}")
                    print(f"Species predictions: {species_predicted.cpu().numpy()[:5]}...")
                    print(f"Species to idx mapping: {self.species_to_idx}")
        
        # Calculate species discrimination metrics (should be poor if adversarial training worked)
        species_acc = sum(p == l for p, l in zip(all_species_predictions, all_species_labels)) / len(all_species_labels)
        
        # COMPREHENSIVE DEBUGGING SECTION
        print(f"\n" + "="*60)
        print(f"SPECIES DISCRIMINATION DEBUGGING")
        print(f"="*60)

        print(f"BASIC STATS:")
        print(f"  Total test samples: {len(all_species_predictions)}")
        print(f"  Test species names: {sorted(set(all_species))}")
        print(f"  Species mapping: {self.species_to_idx}")

        # Check what indices should be in test set
        expected_test_indices = []
        for species_name in set(all_species):
            if species_name in self.species_to_idx:
                expected_test_indices.append(self.species_to_idx[species_name])

        print(f"  Expected test species indices: {sorted(expected_test_indices)}")

        true_counts = Counter(all_species_labels)
        pred_counts = Counter(all_species_predictions)

        print(f"\nPREDICTION ANALYSIS:")
        print(f"  TRUE label distribution: {dict(sorted(true_counts.items()))}")
        print(f"  PRED label distribution: {dict(sorted(pred_counts.items()))}")

        # Check if discriminator is stuck
        unique_predictions = set(all_species_predictions)
        print(f"  Unique predictions made: {len(unique_predictions)} out of {len(self.species_to_idx)} possible")
        print(f"  Prediction values: {sorted(unique_predictions)}")

        if len(unique_predictions) == 1:
            stuck_idx = list(unique_predictions)[0]
            # Find species name for this index
            stuck_species = None
            for name, idx in self.species_to_idx.items():
                if idx == stuck_idx:
                    stuck_species = name
                    break
            
            print(f"\nCRITICAL ISSUE FOUND:")
            print(f"  Discriminator ALWAYS predicts index {stuck_idx} ({stuck_species})")
            print(f"  But test set contains species: {sorted(set(all_species))}")
            
            if stuck_species not in set(all_species):
                print(f"  FATAL: Predicted species ({stuck_species}) is NOT in test set!")
                print(f"  This explains the 0.0 accuracy - every prediction is wrong!")
                print(f"  Lambda value: {self.model.lambda_domain:.4f}")
                print(f"  FIX: Increase discriminator pre-training or reduce lambda further")
            else:
                print(f"  Predicted species IS in test set, but still getting 0.0 accuracy")

        elif len(unique_predictions) <= 3:
            print(f"\nLIMITED PREDICTIONS:")
            print(f"  Discriminator only uses {len(unique_predictions)} out of {len(self.species_to_idx)} classes")
            print(f"  This suggests partial improvement but still some collapse")

        else:
            print(f"\nIMPROVED DIVERSITY:")
            print(f"  Discriminator uses {len(unique_predictions)} different classes")
            print(f"  This is better than the original single-class collapse!")

        # Show first 10 individual predictions for detailed analysis
        print(f"\nSAMPLE PREDICTIONS (first 10):")
        for i in range(min(10, len(all_species_predictions))):
            true_species = all_species[i]
            true_idx = all_species_labels[i]
            pred_idx = all_species_predictions[i]
            
            # Find predicted species name
            pred_species = "UNKNOWN"
            for name, idx in self.species_to_idx.items():
                if idx == pred_idx:
                    pred_species = name
                    break
            
            match = "✅" if true_idx == pred_idx else "❌"
            print(f"  Sample {i+1:2d}: True={true_species}({true_idx}) | Pred={pred_species}({pred_idx}) {match}")

        # Calculate per-class accuracy
        print(f"\nPER-CLASS ANALYSIS:")
        correct_per_class = Counter()
        total_per_class = Counter()

        for true_idx, pred_idx in zip(all_species_labels, all_species_predictions):
            total_per_class[true_idx] += 1
            if true_idx == pred_idx:
                correct_per_class[true_idx] += 1

        for class_idx in sorted(set(all_species_labels)):
            correct = correct_per_class[class_idx]
            total = total_per_class[class_idx]
            acc = correct / total if total > 0 else 0
            
            # Find species name
            class_name = "UNKNOWN"
            for name, idx in self.species_to_idx.items():
                if idx == class_idx:
                    class_name = name
                    break
            
            print(f"  {class_name} (idx {class_idx}): {acc:.4f} ({correct}/{total})")

        # Check average confidence of species predictions
        try:
            all_species_probs = torch.softmax(torch.tensor(all_species_logits), dim=1)
            max_probs = torch.max(all_species_probs, dim=1)[0]
            avg_confidence = torch.mean(max_probs).item()
        except:
            avg_confidence = 0.0

        print(f"\nFINAL RESULTS:")
        print(f"  Species discrimination accuracy: {species_acc:.4f}")
        print(f"  Random chance for {len(self.species_to_idx)} classes: {1/len(self.species_to_idx):.4f}")
        print(f"  Average species prediction confidence: {avg_confidence:.4f}")
        print(f"  Current lambda: {self.model.lambda_domain:.4f}")

        if species_acc == 0.0:
            print(f"\nDIAGNOSIS:")
            if len(unique_predictions) == 1:
                print(f"  Still have discriminator collapse (single prediction)")
                print(f"  Need more discriminator pre-training or different architecture")
            else:
                print(f"  Discriminator making diverse predictions but all wrong")
                print(f"  This suggests test/train species mismatch issue")
        elif species_acc < 0.3:
            print(f"\nIMPROVED but not optimal:")
            print(f"  Better than 0.0 but still low discrimination")
            print(f"  Adversarial training is working partially")
        else:
            print(f"\nTOO HIGH species discrimination:")
            print(f"  Adversarial training may not be strong enough")
            print(f"  Consider increasing lambda or training longer")

        print(f"="*60)
        
        # Calculate captivity detection metrics
        captivity_metrics, captivity_report = evaluate_model_performance(
            all_labels, all_predictions, all_probs, LABEL_NAMES,
            save_dir=os.path.join(self.config.data.output_dir, 'plots')
        )
        
        # Per-species captivity analysis
        species_metrics = {}
        for species in set(all_species):
            if species == 'unknown':
                continue
            
            species_indices = [i for i, s in enumerate(all_species) if s == species]
            if len(species_indices) > 0:
                species_labels = [all_labels[i] for i in species_indices]
                species_preds = [all_predictions[i] for i in species_indices]
                
                species_cap_acc = sum(p == l for p, l in zip(species_preds, species_labels)) / len(species_labels)
                species_metrics[species] = {
                    'captivity_accuracy': species_cap_acc,
                    'samples': len(species_indices)
                }
        
        self.logger.info(f"Species discrimination accuracy: {species_acc:.4f} (lower is better for adversarial training)")
        
        return {
            'overall_metrics': captivity_metrics,
            'classification_report': captivity_report,
            'species_metrics': species_metrics,
            'species_discrimination_accuracy': species_acc,
            'predictions': {
                'y_true': all_labels,
                'y_pred': all_predictions,
                'y_probs': all_probs,
                'species': all_species
            },
            # Add debug info to results
            'debug_info': {
                'species_true_distribution': dict(true_counts),
                'species_pred_distribution': dict(pred_counts),
                'avg_species_confidence': avg_confidence,
                'unique_predictions': len(set(all_species_predictions)),
                'unique_true_labels': len(set(all_species_labels)),
                'lambda_value': self.model.lambda_domain
            }
        }


def main():
    """Main training function for species-adversarial multimodal model"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Species-Adversarial Multimodal Wildlife Captivity Detection")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to dataset")
    parser.add_argument("--captions_file", type=str, required=True, help="Path to captions JSON file")
    parser.add_argument("--output_dir", type=str, default="species_adversarial_results", help="Output directory")
    parser.add_argument("--balance_strategy", type=str, default="1:1", 
                       choices=["original", "1:1", "1:10"], help="Data balancing strategy")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--num_epochs", type=int, default=15, help="Number of epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--device", type=str, default="auto", help="Device (cuda/cpu/auto)")
    
    args = parser.parse_args()
    
    # Create configuration
    config = create_config(
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        balance_strategy=args.balance_strategy,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        device=args.device
    )
    
    # Setup logging
    log_file = os.path.join(config.data.output_dir, 'logs', 'species_adversarial.log')
    logger = setup_logging(config.log_level, log_file)
    
    # Set random seed
    set_seed(config.seed)
    
    logger.info("="*80)
    logger.info("SPECIES-ADVERSARIAL MULTIMODAL WILDLIFE CAPTIVITY DETECTION")
    logger.info("="*80)
    logger.info(f"Device: {config.device}")
    logger.info(f"Dataset path: {config.data.dataset_path}")
    logger.info(f"Captions file: {args.captions_file}")
    logger.info(f"Balance strategy: {config.data.balance_strategy}")
    logger.info(f"FIXES: Pre-training, conservative lambda, stronger discriminator")
    
    try:
        # Load captions data
        captions_data = load_captions_data(args.captions_file, logger)
        if captions_data is None:
            raise ValueError(f"Could not load captions from {args.captions_file}")
        
        # Prepare dataset
        image_paths, labels, species_list = prepare_dataset(
            config.data.dataset_path, config.data.balance_strategy, logger
        )
        
        # Create species mapping
        unique_species = sorted(set(species_list))
        species_to_idx = {species: idx for idx, species in enumerate(unique_species)}
        logger.info(f"Species mapping: {species_to_idx}")
        
        # Filter to only images with captions
        filtered_paths, filtered_labels, filtered_species = [], [], []
        for path, label, species in zip(image_paths, labels, species_list):
            if path in captions_data:
                filtered_paths.append(path)
                filtered_labels.append(label)
                filtered_species.append(species)
        
        logger.info(f"Filtered to {len(filtered_paths)} images with captions")
        
        # Create data splits with species-aware splitting
        splits = create_data_splits(
            filtered_paths, filtered_labels, filtered_species,
            config.data.train_ratio, config.data.val_ratio, config.data.test_ratio,
            config.seed, logger
        )
        
        # Validate splits and show detailed information
        from dataset import validate_splits_integrity
        if not validate_splits_integrity(splits, logger):
            raise ValueError("Data leakage detected in splits!")
        
        # Load CLIP tokenizer
        clip_tokenizer = open_clip.get_tokenizer('ViT-B-16')
        
        # Create transforms and dataloaders
        transforms_dict = create_data_transforms()
        
        # Import the modified dataset creation function
        from species_adversarial_dataset import create_species_adversarial_dataloaders
        dataloaders = create_species_adversarial_dataloaders(
            splits, transforms_dict, config.data.batch_size, config.data.num_workers,
            captions_data, clip_tokenizer, species_to_idx
        )
        
        # Initialize trainer
        trainer = SpeciesAdversarialTrainer(config, species_to_idx, logger)
        trainer.setup_training(splits['train'][1])
        
        # Train model
        logger.info("Starting adversarial training...")
        training_results = trainer.train(dataloaders['train'], dataloaders['val'])
        
        # Evaluate model
        logger.info("Evaluating model...")
        test_results = trainer.evaluate(dataloaders['test'])
        
        # Plot training history (including lambda values)
        plot_path = os.path.join(config.data.output_dir, 'plots', 'adversarial_training_history.png')
        plot_training_history(training_results['history'], plot_path)
        
        # Save results
        final_results = {
            'experiment_type': 'species_adversarial_multimodal',
            'config': {
                'dataset_path': config.data.dataset_path,
                'captions_file': args.captions_file,
                'balance_strategy': config.data.balance_strategy,
                'batch_size': config.data.batch_size,
                'num_epochs': config.training.num_epochs,
                'learning_rate': config.training.learning_rate
            },
            'species_mapping': species_to_idx,
            'training_results': training_results,
            'test_results': test_results,
            'dataset_info': {
                'total_images': len(image_paths),
                'images_with_captions': len(filtered_paths),
                'train_images': len(splits['train'][0]),
                'val_images': len(splits['val'][0]),
                'test_images': len(splits['test'][0]),
                'unique_species': len(unique_species)
            },
            'adversarial_info': {
                'final_lambda': training_results['history']['lambda_values'][-1],
                'species_discrimination_accuracy': test_results['species_discrimination_accuracy']
            }
        }
        
        results_path = os.path.join(config.data.output_dir, 'species_adversarial_results.json')
        save_results(final_results, results_path)
        
        # Print summary
        logger.info("\n" + "="*80)
        logger.info("SPECIES-ADVERSARIAL MULTIMODAL RESULTS SUMMARY")
        logger.info("="*80)
        
        test_metrics = test_results['overall_metrics']
        logger.info(f"Captivity Detection Performance:")
        logger.info(f"  Test Accuracy: {test_metrics['accuracy']:.4f}")
        logger.info(f"  Test F1-Score: {test_metrics['f1_score']:.4f}")
        logger.info(f"  Test Precision: {test_metrics['precision']:.4f}")
        logger.info(f"  Test Recall: {test_metrics['recall']:.4f}")
        logger.info(f"  Test AUC-ROC: {test_metrics['auc_roc']:.4f}")
        
        logger.info(f"\nAdversarial Training Analysis:")
        logger.info(f"  Final Lambda: {final_results['adversarial_info']['final_lambda']:.3f}")
        logger.info(f"  Species Discrimination Accuracy: {test_results['species_discrimination_accuracy']:.4f}")
        logger.info(f"  (Target range: 0.2-0.4 for good adversarial training)")
        
        logger.info(f"\nPer-Species Captivity Detection:")
        for species, metrics in test_results['species_metrics'].items():
            logger.info(f"  {species}: {metrics['captivity_accuracy']:.4f} ({metrics['samples']} samples)")
        
        logger.info(f"\nResults saved to: {results_path}")
        logger.info("species-adversarial multimodal training completed!")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()