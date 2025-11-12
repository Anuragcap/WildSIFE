import os
import json
import argparse
import numpy as np
from datetime import datetime
from typing import Dict, List, Any
from scipy import stats

def run_single_stratified_experiment(dataset_path: str, balance_strategy: str,
                                    captions_file: str, output_dir: str,
                                    run_id: int, seed: int,
                                    experiment_logger) -> Dict[str, Any]:
    """Run a single stratified experiment with 4-way comparison"""
    
    experiment_logger.info(f"\n🔬 Running Stratified Experiment {run_id} (seed={seed})")
    experiment_logger.info("   4-way comparison: Single → CLIP Baseline → Multimodal → Adversarial")
    experiment_logger.info("-" * 80)
    
    try:
        from dataset import prepare_dataset, create_data_transforms
        from stratified_random_splitter import create_stratified_random_splits
        from species_adversarial_multimodal import SpeciesAdversarialTrainer
        from species_adversarial_dataset import (
            create_species_adversarial_dataloaders,
            analyze_species_adversarial_splits
        )
        from single_modal import SingleModalTrainer
        from multimodal import MultiModalTrainer
        from clip_baseline_dataset import create_clip_baseline_dataloaders
        from config import create_config
        from utils import setup_logging, set_seed, load_captions_data
        import open_clip
        from dataset import create_dataloaders as create_single_dataloaders
        
        set_seed(seed)
        
        # Prepare dataset
        image_paths, labels, species_list = prepare_dataset(dataset_path, balance_strategy, experiment_logger)
        
        # Create STRATIFIED splits (NOT OOD!)
        splits = create_stratified_random_splits(
            image_paths, labels, species_list,
            train_ratio=0.7, val_ratio=0.2, test_ratio=0.1,
            random_seed=seed, logger=experiment_logger
        )
        
        # Create species mapping
        unique_species = sorted(set(species_list))
        species_to_idx = {species: idx for idx, species in enumerate(unique_species)}
        
        # Analyze splits
        split_analysis = analyze_species_adversarial_splits(splits, species_to_idx)
        
        experiment_logger.info(f"\n📊 SPECIES DISTRIBUTION FOR RUN {run_id}:")
        experiment_logger.info(f"  Train Species ({len(split_analysis['species_distribution']['train'])}): {split_analysis['species_distribution']['train']}")
        experiment_logger.info(f"  Val Species   ({len(split_analysis['species_distribution']['val'])}): {split_analysis['species_distribution']['val']}")
        experiment_logger.info(f"  Test Species  ({len(split_analysis['species_distribution']['test'])}): {split_analysis['species_distribution']['test']}")
        
        
        train_sp = set(split_analysis['species_distribution']['train'])
        test_sp = set(split_analysis['species_distribution']['test'])
        overlap_count = len(train_sp & test_sp)
        total_species = len(unique_species)
        
        experiment_logger.info(f"  Species overlap: {overlap_count}/{total_species} ({100*overlap_count/total_species:.1f}%) ✅ EXPECTED")
        
    
        base_config_params = {
            'dataset_path': dataset_path,
            'balance_strategy': balance_strategy,
            'batch_size': 16,
            'num_epochs': 15,
            'learning_rate': 1e-4,
            'device': "auto"
        }
        
        single_config = create_config(
            output_dir=os.path.join(output_dir, f'run_{run_id:02d}_single'),
            **base_config_params
        )
        
        clip_config = create_config(
            output_dir=os.path.join(output_dir, f'run_{run_id:02d}_clip'),
            **base_config_params
        )
        
        multimodal_config = create_config(
            output_dir=os.path.join(output_dir, f'run_{run_id:02d}_multimodal'),
            **base_config_params
        )
        
        adversarial_config = create_config(
            output_dir=os.path.join(output_dir, f'run_{run_id:02d}_adversarial'),
            **base_config_params
        )
        
        
        # Load captions
        captions_data = load_captions_data(captions_file, experiment_logger)
        if captions_data is None:
            raise ValueError("Could not load captions")
        
        transforms_dict = create_data_transforms()
        clip_tokenizer = open_clip.get_tokenizer('ViT-B-16')
        
        # Filter for captions
        def filter_split_for_captions(split_data):
            paths, labels, species = split_data
            filtered_paths, filtered_labels, filtered_species = [], [], []
            for p, l, s in zip(paths, labels, species):
                if p in captions_data:
                    filtered_paths.append(p)
                    filtered_labels.append(l)
                    filtered_species.append(s)
            return filtered_paths, filtered_labels, filtered_species
        
        filtered_splits = {
            'train': filter_split_for_captions(splits['train']),
            'val': filter_split_for_captions(splits['val']),
            'test': filter_split_for_captions(splits['test'])
        }
        
        
        single_dataloaders = create_single_dataloaders(
            filtered_splits, transforms_dict, single_config.data.batch_size, 
            single_config.data.num_workers
        )
        
        experiment_logger.info(f"\n🖼️  Training Baseline Single Modal...")
        single_trainer = SingleModalTrainer(single_config, experiment_logger)
        single_trainer.setup_training(filtered_splits['train'][1])
        single_training = single_trainer.train(single_dataloaders['train'], single_dataloaders['val'])
        single_results = single_trainer.evaluate(single_dataloaders['test'])
        
        sm = single_results['overall_metrics']
        experiment_logger.info(f"  ✓ Single Modal Test: Acc={sm['accuracy']:.4f}, F1={sm['f1_score']:.4f}, MCC={sm['mcc']:.4f}")
        
      
        clip_baseline_dataloaders = create_clip_baseline_dataloaders(
            filtered_splits, transforms_dict, clip_config.data.batch_size,
            clip_config.data.num_workers, clip_tokenizer
        )
        
        experiment_logger.info(f"\n📝 Training CLIP Baseline (Template Prompts)...")
        clip_baseline_trainer = MultiModalTrainer(clip_config, experiment_logger)
        clip_baseline_trainer.setup_training(filtered_splits['train'][1])
        clip_baseline_training = clip_baseline_trainer.train(
            clip_baseline_dataloaders['train'], clip_baseline_dataloaders['val']
        )
        clip_baseline_results = clip_baseline_trainer.evaluate(clip_baseline_dataloaders['test'])
        
        cb = clip_baseline_results['overall_metrics']
        experiment_logger.info(f"  ✓ CLIP Baseline Test: Acc={cb['accuracy']:.4f}, F1={cb['f1_score']:.4f}, MCC={cb['mcc']:.4f}")
        
      
        multimodal_dataloaders = create_single_dataloaders(
            filtered_splits, transforms_dict, multimodal_config.data.batch_size, 
            multimodal_config.data.num_workers, captions_data, clip_tokenizer
        )
        
        experiment_logger.info(f"\n📄 Training Baseline Multimodal (Custom Captions, No Adversarial)...")
        multimodal_trainer = MultiModalTrainer(multimodal_config, experiment_logger)
        multimodal_trainer.setup_training(filtered_splits['train'][1])
        multimodal_training = multimodal_trainer.train(multimodal_dataloaders['train'], multimodal_dataloaders['val'])
        multimodal_results = multimodal_trainer.evaluate(multimodal_dataloaders['test'])
        
        mm = multimodal_results['overall_metrics']
        experiment_logger.info(f"  ✓ Multimodal Test: Acc={mm['accuracy']:.4f}, F1={mm['f1_score']:.4f}, MCC={mm['mcc']:.4f}")
        
        
        adversarial_dataloaders = create_species_adversarial_dataloaders(
            filtered_splits, transforms_dict, adversarial_config.data.batch_size,
            adversarial_config.data.num_workers, captions_data, clip_tokenizer, species_to_idx
        )
        
        experiment_logger.info(f"\n🤖 Training Species-Adversarial Multimodal (STRATIFIED)...")
        adversarial_trainer = SpeciesAdversarialTrainer(adversarial_config, species_to_idx, experiment_logger)
        adversarial_trainer.setup_training(filtered_splits['train'][1])
        adversarial_training = adversarial_trainer.train(
            adversarial_dataloaders['train'], adversarial_dataloaders['val']
        )
        adversarial_results = adversarial_trainer.evaluate(adversarial_dataloaders['test'])
        
        am = adversarial_results['overall_metrics']
        experiment_logger.info(f"  ✓ Adversarial Test: Acc={am['accuracy']:.4f}, F1={am['f1_score']:.4f}, MCC={am['mcc']:.4f}, SpeciesDisc={adversarial_results['species_discrimination_accuracy']:.4f}")
        
        
        experiment_logger.info(f"\n📈 STRATIFIED RUN {run_id} - 4-WAY COMPARISON:")
        experiment_logger.info(f"  1. Single Modal:     {sm['accuracy']:.4f}")
        experiment_logger.info(f"  2. CLIP Baseline:    {cb['accuracy']:.4f} ({cb['accuracy'] - sm['accuracy']:+.4f})")
        experiment_logger.info(f"  3. Multimodal:       {mm['accuracy']:.4f} ({mm['accuracy'] - cb['accuracy']:+.4f})")
        experiment_logger.info(f"  4. Adversarial:      {am['accuracy']:.4f} ({am['accuracy'] - mm['accuracy']:+.4f})")
        experiment_logger.info(f"  Total Improvement:   {am['accuracy'] - sm['accuracy']:+.4f}")
        
        # Compile results
        experiment_result = {
            'run_id': run_id,
            'seed': seed,
            'split_type': 'stratified_random',
            'model_paths': {
                'single_modal': os.path.join(output_dir, f'run_{run_id:02d}_single/models/best_single_modal.pth'),
                'clip_baseline': os.path.join(output_dir, f'run_{run_id:02d}_clip/models/best_multimodal.pth'),
                'multimodal_custom': os.path.join(output_dir, f'run_{run_id:02d}_multimodal/models/best_multimodal.pth'),
                'adversarial': os.path.join(output_dir, f'run_{run_id:02d}_adversarial/models/best_species_adversarial.pth')
            },
            'species_splits': {
                'train_species': split_analysis['species_distribution']['train'],
                'val_species': split_analysis['species_distribution']['val'],
                'test_species': split_analysis['species_distribution']['test'],
                'total_species': len(unique_species),
                'train_test_overlap_count': overlap_count,
                'train_test_overlap_percent': 100 * overlap_count / total_species,
                'split_verification': 'stratified_with_overlap',
                'species_mapping': species_to_idx
            },
            'dataset_sizes': {
                'total_images': len(image_paths),
                'train_images': len(filtered_splits['train'][0]),
                'val_images': len(filtered_splits['val'][0]),
                'test_images': len(filtered_splits['test'][0])
            },
            'single_modal_baseline': {
                'test_metrics': single_results['overall_metrics'],
                'training_info': {
                    'best_epoch': single_training['best_epoch'],
                    'best_val_loss': single_training['best_val_loss']
                }
            },
            'clip_baseline': {
                'test_metrics': clip_baseline_results['overall_metrics'],
                'training_info': {
                    'best_epoch': clip_baseline_training['best_epoch'],
                    'best_val_loss': clip_baseline_training['best_val_loss']
                },
                'template_used': 'a photo of an animal',
                'template_type': 'minimal'
            },
            'multimodal_baseline': {
                'test_metrics': multimodal_results['overall_metrics'],
                'training_info': {
                    'best_epoch': multimodal_training['best_epoch'],
                    'best_val_loss': multimodal_training['best_val_loss']
                }
            },
            'adversarial_multimodal': {
                'test_metrics': adversarial_results['overall_metrics'],
                'species_discrimination_accuracy': adversarial_results['species_discrimination_accuracy'],
                'per_species_captivity_accuracy': adversarial_results['species_metrics'],
                'training_info': {
                    'best_epoch': adversarial_training['best_epoch'],
                    'best_val_loss': adversarial_training['best_val_loss']
                }
            }
        }
        
        experiment_logger.info(f"✅ Stratified experiment {run_id} completed successfully")
        return experiment_result
        
    except Exception as e:
        experiment_logger.error(f"❌ Experiment {run_id} failed: {e}")
        import traceback
        traceback.print_exc()
        return {'run_id': run_id, 'seed': seed, 'error': str(e)}


def compute_stratified_statistics(successful_experiments: List[Dict]) -> Dict[str, Any]:
    """Compute statistics for stratified experiments with 4-way comparison"""
    
    # Extract metrics for all four models
    single_acc = [exp['single_modal_baseline']['test_metrics']['accuracy'] for exp in successful_experiments]
    clip_baseline_acc = [exp['clip_baseline']['test_metrics']['accuracy'] for exp in successful_experiments]
    multimodal_acc = [exp['multimodal_baseline']['test_metrics']['accuracy'] for exp in successful_experiments]
    adversarial_acc = [exp['adversarial_multimodal']['test_metrics']['accuracy'] for exp in successful_experiments]
    
    single_f1 = [exp['single_modal_baseline']['test_metrics']['f1_score'] for exp in successful_experiments]
    clip_baseline_f1 = [exp['clip_baseline']['test_metrics']['f1_score'] for exp in successful_experiments]
    multimodal_f1 = [exp['multimodal_baseline']['test_metrics']['f1_score'] for exp in successful_experiments]
    adversarial_f1 = [exp['adversarial_multimodal']['test_metrics']['f1_score'] for exp in successful_experiments]
    
    single_mcc = [exp['single_modal_baseline']['test_metrics']['mcc'] for exp in successful_experiments]
    clip_baseline_mcc = [exp['clip_baseline']['test_metrics']['mcc'] for exp in successful_experiments]
    multimodal_mcc = [exp['multimodal_baseline']['test_metrics']['mcc'] for exp in successful_experiments]
    adversarial_mcc = [exp['adversarial_multimodal']['test_metrics']['mcc'] for exp in successful_experiments]
    
    species_disc_acc = [exp['adversarial_multimodal']['species_discrimination_accuracy'] for exp in successful_experiments]
    
    def analyze_paired_metric(baseline_vals, test_vals, metric_name):
        baseline_vals = np.array(baseline_vals)
        test_vals = np.array(test_vals)
        
        improvements = test_vals - baseline_vals
        mean_improvement = np.mean(improvements)
        std_improvement = np.std(improvements, ddof=1)
        
        t_stat, p_value = stats.ttest_rel(test_vals, baseline_vals)
        cohens_d = mean_improvement / std_improvement if std_improvement > 0 else 0
        
        n = len(improvements)
        se = std_improvement / np.sqrt(n)
        ci_95 = stats.t.interval(0.95, n-1, loc=mean_improvement, scale=se)
        
        better_count = np.sum(test_vals > baseline_vals)
        equal_count = np.sum(test_vals == baseline_vals)
        worse_count = np.sum(test_vals < baseline_vals)
        
        return {
            f'{metric_name}_baseline_mean': float(np.mean(baseline_vals)),
            f'{metric_name}_test_mean': float(np.mean(test_vals)),
            f'{metric_name}_mean_improvement': float(mean_improvement),
            f'{metric_name}_relative_improvement_pct': float((mean_improvement / np.mean(baseline_vals)) * 100),
            f'{metric_name}_std_improvement': float(std_improvement),
            f'{metric_name}_effect_size_cohens_d': float(cohens_d),
            f'{metric_name}_p_value': float(p_value),
            f'{metric_name}_t_statistic': float(t_stat),
            f'{metric_name}_confidence_interval_95': [float(ci_95[0]), float(ci_95[1])],
            f'{metric_name}_test_better_count': int(better_count),
            f'{metric_name}_test_equal_count': int(equal_count),
            f'{metric_name}_test_worse_count': int(worse_count),
            f'{metric_name}_test_better_rate': float(better_count / n),
            f'{metric_name}_significant_at_05': str(p_value < 0.05),
            f'{metric_name}_significant_at_01': str(p_value < 0.01),
            f'{metric_name}_significant_at_001': str(p_value < 0.001)
        }
    
    # All 4-way comparisons
    clip_vs_single_acc = analyze_paired_metric(single_acc, clip_baseline_acc, 'accuracy')
    clip_vs_single_f1 = analyze_paired_metric(single_f1, clip_baseline_f1, 'f1_score')
    clip_vs_single_mcc = analyze_paired_metric(single_mcc, clip_baseline_mcc, 'mcc')
    
    multimodal_vs_clip_acc = analyze_paired_metric(clip_baseline_acc, multimodal_acc, 'accuracy')
    multimodal_vs_clip_f1 = analyze_paired_metric(clip_baseline_f1, multimodal_f1, 'f1_score')
    multimodal_vs_clip_mcc = analyze_paired_metric(clip_baseline_mcc, multimodal_mcc, 'mcc')
    
    adversarial_vs_multimodal_acc = analyze_paired_metric(multimodal_acc, adversarial_acc, 'accuracy')
    adversarial_vs_multimodal_f1 = analyze_paired_metric(multimodal_f1, adversarial_f1, 'f1_score')
    adversarial_vs_multimodal_mcc = analyze_paired_metric(multimodal_mcc, adversarial_mcc, 'mcc')
    
    adversarial_vs_single_acc = analyze_paired_metric(single_acc, adversarial_acc, 'accuracy')
    adversarial_vs_single_f1 = analyze_paired_metric(single_f1, adversarial_f1, 'f1_score')
    adversarial_vs_single_mcc = analyze_paired_metric(single_mcc, adversarial_mcc, 'mcc')
    
    return {
        'num_experiments': len(successful_experiments),
        'clip_baseline_vs_single_modal': {
            'accuracy': clip_vs_single_acc,
            'f1_score': clip_vs_single_f1,
            'mcc': clip_vs_single_mcc
        },
        'multimodal_vs_clip_baseline': {
            'accuracy': multimodal_vs_clip_acc,
            'f1_score': multimodal_vs_clip_f1,
            'mcc': multimodal_vs_clip_mcc
        },
        'adversarial_vs_multimodal': {
            'accuracy': adversarial_vs_multimodal_acc,
            'f1_score': adversarial_vs_multimodal_f1,
            'mcc': adversarial_vs_multimodal_mcc
        },
        'adversarial_vs_single_modal_total': {
            'accuracy': adversarial_vs_single_acc,
            'f1_score': adversarial_vs_single_f1,
            'mcc': adversarial_vs_single_mcc
        },
        'species_discrimination_analysis': {
            'mean_accuracy': np.mean(species_disc_acc),
            'std_accuracy': np.std(species_disc_acc),
            'min_accuracy': np.min(species_disc_acc),
            'max_accuracy': np.max(species_disc_acc)
        }
    }


def run_stratified_adversarial_experiment(dataset_path: str, balance_strategy: str,
                                         output_base_dir: str, num_runs: int = 10) -> Dict[str, Any]:
    """Run comprehensive stratified adversarial experiment with 4-way comparison"""
    
    experiment_name = f"stratified_adversarial_4way_{balance_strategy.replace(':', '_')}"
    output_dir = os.path.join(output_base_dir, experiment_name)
    os.makedirs(output_dir, exist_ok=True)
    
    from utils import setup_logging
    log_file = os.path.join(output_dir, 'stratified_experiment_log.txt')
    logger = setup_logging("INFO", log_file)
    
    logger.info(f"🎯 STRATIFIED ADVERSARIAL EXPERIMENT (NON-OOD) - 4-WAY COMPARISON")
    logger.info(f"Goal: Test if adversarial training helps WITHOUT distribution shift")
    logger.info(f"Method: {num_runs} runs with STRATIFIED random splits")
    logger.info(f"Note: Same species appear in train AND test (NOT OOD)")
    logger.info(f"Comparing:")
    logger.info(f"  1. Single Modal")
    logger.info(f"  2. CLIP Baseline (templates)")
    logger.info(f"  3. Multimodal (custom captions)")
    logger.info(f"  4. Adversarial Multimodal")
    logger.info("=" * 100)
    
    # Handle captions
    logger.info("\n📝 Setting up captions...")
    
    # Check for OOD captions to reuse
    ood_captions = f"1on10_adversarial_results/adversarial_species_generalization_{balance_strategy.replace(':', '_')}/adversarial_experiment_captions.json"
    captions_file = os.path.join(output_dir, 'stratified_experiment_captions.json')
    
    if os.path.exists(ood_captions):
        logger.info(f"♻️  Reusing existing captions from OOD experiment: {ood_captions}")
        captions_file = ood_captions
    elif os.path.exists(captions_file):
        logger.info(f"✅ Using existing captions from {captions_file}")
    else:
        logger.info(f"Generating new captions...")
        import subprocess
        import sys
        
        caption_cmd = [
            sys.executable, 'caption_generator.py',
            '--dataset_path', dataset_path,
            '--output_file', captions_file,
            '--balance_strategy', balance_strategy,
            '--device', 'auto'
        ]
        
        try:
            subprocess.run(caption_cmd, check=True)
            logger.info(f"✅ Captions generated and saved to {captions_file}")
        except subprocess.CalledProcessError as e:
            logger.error(f"❌ Caption generation failed: {e}")
            raise
    
    # Run experiments
    experiment_results = {
        'experiment_name': experiment_name,
        'split_type': 'stratified_random',
        'dataset_path': dataset_path,
        'balance_strategy': balance_strategy,
        'num_runs': num_runs,
        'start_time': datetime.now().isoformat(),
        'successful_experiments': [],
        'failed_experiments': []
    }
    
    for i in range(num_runs):
        seed = 42 + i * 100
        result = run_single_stratified_experiment(
            dataset_path, balance_strategy, captions_file,
            output_dir, i + 1, seed, logger
        )
        
        if 'error' in result:
            experiment_results['failed_experiments'].append(result)
        else:
            experiment_results['successful_experiments'].append(result)
    
    # Statistical analysis
    successful_runs = len(experiment_results['successful_experiments'])
    if successful_runs >= 3:
        logger.info(f"\n📊 Computing statistical analysis...")
        stats_results = compute_stratified_statistics(experiment_results['successful_experiments'])
        experiment_results['statistical_analysis'] = stats_results
    
    # Save results
    experiment_results['end_time'] = datetime.now().isoformat()
    experiment_results['successful_runs'] = successful_runs
    experiment_results['failed_runs'] = len(experiment_results['failed_experiments'])
    
    results_file = os.path.join(output_dir, 'stratified_adversarial_4way_results.json')
    with open(results_file, 'w') as f:
        json.dump(experiment_results, f, indent=2, default=str)
    
    # Print summary (similar to adversarial version)
    logger.info("\n" + "="*100)
    logger.info("STRATIFIED 4-WAY COMPARISON RESULTS")
    logger.info("="*100)
    logger.info(f"Successful: {successful_runs}/{num_runs}")
    
    if 'statistical_analysis' in experiment_results:
        stats_data = experiment_results['statistical_analysis']
        
        logger.info(f"\n🎯 STATISTICAL ANALYSIS:")
        for comparison in ['clip_baseline_vs_single_modal', 'multimodal_vs_clip_baseline', 
                          'adversarial_vs_multimodal', 'adversarial_vs_single_modal_total']:
            logger.info(f"\n{comparison.upper()}:")
            for metric in ['accuracy', 'f1_score', 'mcc']:
                data = stats_data[comparison][metric]
                logger.info(f"  {metric}: {data[f'{metric}_mean_improvement']:+.4f} "
                          f"(p={data[f'{metric}_p_value']:.4f})")
    
    logger.info(f"\n💾 Results saved to: {results_file}")
    logger.info("=" * 100)
    
    return experiment_results


def main():
    parser = argparse.ArgumentParser(description="Run stratified adversarial experiments with 4-way comparison")
    parser.add_argument('--dataset_path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--balance_strategy', type=str, default='1:10', help='Balance strategy')
    parser.add_argument('--output_dir', type=str, default='./stratified_results_4way', help='Output directory')
    parser.add_argument('--num_runs', type=int, default=10, help='Number of experimental runs')
    
    args = parser.parse_args()
    
    run_stratified_adversarial_experiment(
        args.dataset_path,
        args.balance_strategy,
        args.output_dir,
        args.num_runs
    )


if __name__ == "__main__":
    main()