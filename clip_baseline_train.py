import os
import argparse
import torch
import open_clip

from config import create_config
from utils import setup_logging, set_seed, save_results, plot_training_history
from dataset import prepare_dataset, create_data_splits, create_data_transforms, validate_splits_integrity
from clip_baseline_dataset import create_clip_baseline_dataloaders
from multimodal import MultiModalCLIP, MultiModalTrainer


def main():
    parser = argparse.ArgumentParser(
        description="CLIP Baseline Training - Minimal Template",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument("--dataset_path", type=str, required=True, 
                       help="Path to dataset")
    parser.add_argument("--output_dir", type=str, required=True, 
                       help="Output directory for results")
    parser.add_argument("--balance_strategy", type=str, default="original",
                       choices=["original", "1:1", "1:10"],
                       help="Data balancing strategy")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size for training")
    parser.add_argument("--num_epochs", type=int, default=15,
                       help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                       help="Learning rate")
    parser.add_argument("--device", type=str, default="auto",
                       choices=["auto", "cuda", "cpu"],
                       help="Device to use for training")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    # Setup
    os.makedirs(args.output_dir, exist_ok=True)
    log_file = os.path.join(args.output_dir, 'logs', 'clip_baseline_training.log')
    logger = setup_logging("INFO", log_file)
    set_seed(args.seed)
    
    logger.info("="*80)
    logger.info("CLIP BASELINE TRAINING")
    logger.info("="*80)
    logger.info(f"Template: 'a photo of an animal'")
    logger.info(f"Purpose: Fair baseline without species/label information")
    logger.info(f"Dataset: {args.dataset_path}")
    logger.info(f"Balance Strategy: {args.balance_strategy}")
    logger.info(f"Output: {args.output_dir}")
    logger.info("="*80)
    
    # Create config
    config = create_config(
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        balance_strategy=args.balance_strategy,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        device=args.device
    )
    
    # Prepare dataset
    logger.info("\n📁 Preparing dataset...")
    image_paths, labels, species_list = prepare_dataset(
        args.dataset_path, args.balance_strategy, logger
    )
    
    logger.info(f"Total images: {len(image_paths)}")
    logger.info(f"Wild: {sum(1 for l in labels if l == 0)}, "
                f"Captive: {sum(1 for l in labels if l == 1)}")
    logger.info(f"Unique species: {len(set(species_list))}")
    
    # Create splits
    logger.info("\n🔀 Creating data splits...")
    splits = create_data_splits(
        image_paths, labels, species_list,
        config.data.train_ratio, config.data.val_ratio, config.data.test_ratio,
        config.seed, logger
    )
    
    # Validate splits
    if not validate_splits_integrity(splits, logger):
        raise ValueError("Data leakage detected in splits!")
    
    # Load CLIP tokenizer
    logger.info("\n🔤 Loading CLIP tokenizer...")
    clip_tokenizer = open_clip.get_tokenizer('ViT-B-16')
    
    # Create transforms and dataloaders
    logger.info("\n📊 Creating dataloaders with CLIP baseline templates...")
    transforms_dict = create_data_transforms()
    dataloaders = create_clip_baseline_dataloaders(
        splits, transforms_dict, config.data.batch_size, 
        config.data.num_workers, clip_tokenizer
    )
    
    # Print example captions
    logger.info("\n📝 Example CLIP Baseline Captions:")
    sample_batch = next(iter(dataloaders['train']))
    example_captions = set(sample_batch['caption'][:5])  # Unique captions from first 5
    for i, caption in enumerate(example_captions, 1):
        logger.info(f"  {i}. '{caption}'")
    logger.info("")
    
    # Verify all captions are the same minimal template
    all_captions = set(sample_batch['caption'])
    if len(all_captions) == 1:
        logger.info("✅ Verified: All samples use same minimal template")
    else:
        logger.warning(f"⚠️  Warning: Found {len(all_captions)} different captions")
        logger.warning("   Expected all to be 'a photo of an animal'")
    
    # Initialize trainer 
    logger.info("\n🎯 Initializing CLIP baseline trainer...")
    trainer = MultiModalTrainer(config, logger, model_name='clip_baseline')
    trainer.setup_training(splits['train'][1])
    
    # Train model
    logger.info("\n🚀 Starting training...")
    logger.info(f"Training samples: {len(dataloaders['train'].dataset)}")
    logger.info(f"Validation samples: {len(dataloaders['val'].dataset)}")
    logger.info(f"Test samples: {len(dataloaders['test'].dataset)}")
    logger.info("")
    
    training_results = trainer.train(dataloaders['train'], dataloaders['val'])
    
    # Evaluate model
    logger.info("\n📊 Evaluating model on test set...")
    test_results = trainer.evaluate(dataloaders['test'])
    
    # Plot training history
    logger.info("\n📈 Generating training plots...")
    plot_path = os.path.join(config.data.output_dir, 'plots', 'clip_baseline_training_history.png')
    plot_training_history(training_results['history'], plot_path)
    logger.info(f"Saved training plot: {plot_path}")
    
    # Save results
    final_results = {
        'experiment_type': 'clip_baseline_minimal_template',
        'template_used': 'a photo of an animal',
        'template_info': {
            'type': 'minimal',
            'label_agnostic': True,
            'species_agnostic': True,
            'purpose': 'Fair baseline showing benefit of CLIP text encoder with generic prompts'
        },
        'config': {
            'dataset_path': config.data.dataset_path,
            'balance_strategy': config.data.balance_strategy,
            'batch_size': config.data.batch_size,
            'num_epochs': config.training.num_epochs,
            'learning_rate': config.training.learning_rate,
            'seed': args.seed
        },
        'training_results': training_results,
        'test_results': test_results,
        'dataset_info': {
            'total_images': len(image_paths),
            'train_images': len(splits['train'][0]),
            'val_images': len(splits['val'][0]),
            'test_images': len(splits['test'][0]),
            'unique_species': len(set(species_list))
        }
    }
    
    results_path = os.path.join(config.data.output_dir, 'clip_baseline_results.json')
    save_results(final_results, results_path)
    
    # Print final summary
    logger.info("\n" + "="*80)
    logger.info("CLIP BASELINE TRAINING COMPLETE")
    logger.info("="*80)
    
    test_metrics = test_results['overall_metrics']
    logger.info(f"\n📊 Test Set Performance:")
    logger.info(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    logger.info(f"  F1-Score:  {test_metrics['f1_score']:.4f}")
    logger.info(f"  Precision: {test_metrics['precision']:.4f}")
    logger.info(f"  Recall:    {test_metrics['recall']:.4f}")
    logger.info(f"  AUC-ROC:   {test_metrics['auc_roc']:.4f}")
    logger.info(f"  MCC:       {test_metrics['mcc']:.4f}")
    
    logger.info(f"\n📝 Template Used: '{final_results['template_used']}'")
    logger.info(f"📂 Results saved: {results_path}")
    logger.info(f"📈 Plots saved: {plot_path}")
    


if __name__ == "__main__":
    main()