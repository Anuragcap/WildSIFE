import os
import json
import argparse
import sys
import subprocess
import numpy as np
from datetime import datetime
from typing import Dict, List, Any
from scipy import stats


def run_single_adversarial_experiment(dataset_path: str, balance_strategy: str, 
                                    captions_file: str, output_dir: str, 
                                    run_id: int, seed: int, 
                                    experiment_logger,
                                    test_species_pair: tuple = None) -> Dict[str, Any]:
    """Run a single adversarial experiment with 4-way comparison"""
    
    experiment_logger.info(f"\n🔬 Running Adversarial Experiment {run_id} (seed={seed})")
    if test_species_pair:
        experiment_logger.info(f"   Test Species: {test_species_pair}")
    experiment_logger.info("   4-way comparison: Single → CLIP Baseline → Multimodal → Adversarial")
    experiment_logger.info("-" * 80)
    
    try:
        # Import our modules
        from dataset import prepare_dataset, create_data_transforms
        from random_species_splitter import create_random_species_splits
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
        
        # Create splits with this seed
        set_seed(seed)
        
        # Prepare dataset
        image_paths, labels, species_list = prepare_dataset(dataset_path, balance_strategy, experiment_logger)
        
        # Create species-aware splits (with optional deterministic test species)
        splits = create_random_species_splits(
            image_paths, labels, species_list,
            train_ratio=0.7, val_ratio=0.2, test_ratio=0.1,
            random_seed=seed, logger=experiment_logger,
            test_species_override=test_species_pair  
        )
        
        # Create species mapping
        unique_species = sorted(set(species_list))
        species_to_idx = {species: idx for idx, species in enumerate(unique_species)}
        
        # Analyze splits
        split_analysis = analyze_species_adversarial_splits(splits, species_to_idx)
        
        experiment_logger.info(f"📊 SPECIES SPLITS FOR RUN {run_id}:")
        experiment_logger.info(f"  Train Species ({len(split_analysis['species_distribution']['train'])}): {split_analysis['species_distribution']['train']}")
        experiment_logger.info(f"  Val Species   ({len(split_analysis['species_distribution']['val'])}): {split_analysis['species_distribution']['val']}")
        experiment_logger.info(f"  Test Species  ({len(split_analysis['species_distribution']['test'])}): {split_analysis['species_distribution']['test']}")
        
        # Verify no overlap
        if not split_analysis['no_overlap']:
            raise ValueError("Species overlap detected!")
        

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
        
        
        captions_data = load_captions_data(captions_file, experiment_logger)
        if captions_data is None:
            raise ValueError("Failed to load captions")
        
        # Setup CLIP
        clip_model, _, clip_preprocess = open_clip.create_model_and_transforms('ViT-B-16', pretrained='openai')
        clip_tokenizer = open_clip.get_tokenizer('ViT-B-16')
        
        # Create transforms
        transforms_dict = create_data_transforms()
        
        # Filter species from splits (remove test species from train/val only!)
        def filter_species_from_splits(splits, train_val_species_to_keep):
            filtered = {}
            # Filter train and val to remove test species
            for split_name in ['train', 'val']:
                paths, labels, species = splits[split_name]
                mask = [s in train_val_species_to_keep for s in species]
                filtered[split_name] = (
                    [p for p, m in zip(paths, mask) if m],
                    [l for l, m in zip(labels, mask) if m],
                    [s for s, m in zip(species, mask) if m]
                )
            # Keep test set as-is
            filtered['test'] = splits['test']
            return filtered
        
        all_train_val_species = set(splits['train'][2]) | set(splits['val'][2])
        filtered_splits = filter_species_from_splits(splits, all_train_val_species)
        
       
        experiment_logger.info(f"\n🖼️ Training Single Modal (Vision-Only)...")
        single_dataloaders = create_single_dataloaders(
            filtered_splits, transforms_dict, single_config.data.batch_size, 
            single_config.data.num_workers
        )
        
        single_trainer = SingleModalTrainer(single_config, experiment_logger)
        single_trainer.setup_training(filtered_splits['train'][1])
        single_training = single_trainer.train(single_dataloaders['train'], single_dataloaders['val'])
        single_results = single_trainer.evaluate(single_dataloaders['test'])
        
        sm = single_results['overall_metrics']
        experiment_logger.info(f"  ✓ Single Modal: Acc={sm['accuracy']:.4f}, F1={sm['f1_score']:.4f}, MCC={sm['mcc']:.4f}")
        experiment_logger.info(f"     Model: {os.path.join(output_dir, f'run_{run_id:02d}_single/models/best_single_modal.pth')}")
        
        
        experiment_logger.info(f"\n📎 Training CLIP Baseline (Minimal Template)...")
        clip_baseline_dataloaders = create_clip_baseline_dataloaders(
            filtered_splits, transforms_dict, clip_config.data.batch_size,
            clip_config.data.num_workers, clip_tokenizer
        )
        
        clip_baseline_trainer = MultiModalTrainer(clip_config, experiment_logger)
        clip_baseline_trainer.setup_training(filtered_splits['train'][1])
        clip_baseline_training = clip_baseline_trainer.train(
            clip_baseline_dataloaders['train'], clip_baseline_dataloaders['val']
        )
        clip_baseline_results = clip_baseline_trainer.evaluate(clip_baseline_dataloaders['test'])
        
        cb = clip_baseline_results['overall_metrics']
        experiment_logger.info(f"  ✓ CLIP Baseline: Acc={cb['accuracy']:.4f}, F1={cb['f1_score']:.4f}, MCC={cb['mcc']:.4f}")
        experiment_logger.info(f"    vs Single: {cb['accuracy'] - sm['accuracy']:+.4f}")
        experiment_logger.info(f"     Model: {os.path.join(output_dir, f'run_{run_id:02d}_clip/models/best_multimodal.pth')}")
        
     
        experiment_logger.info(f"\n📄 Training Multimodal (Custom Captions)...")
        multimodal_dataloaders = create_single_dataloaders(
            filtered_splits, transforms_dict, multimodal_config.data.batch_size, 
            multimodal_config.data.num_workers, captions_data, clip_tokenizer
        )
        
        multimodal_trainer = MultiModalTrainer(multimodal_config, experiment_logger)
        multimodal_trainer.setup_training(filtered_splits['train'][1])
        multimodal_training = multimodal_trainer.train(
            multimodal_dataloaders['train'], multimodal_dataloaders['val']
        )
        multimodal_results = multimodal_trainer.evaluate(multimodal_dataloaders['test'])
        
        mm = multimodal_results['overall_metrics']
        experiment_logger.info(f"  ✓ Multimodal: Acc={mm['accuracy']:.4f}, F1={mm['f1_score']:.4f}, MCC={mm['mcc']:.4f}")
        experiment_logger.info(f"    vs CLIP Baseline: {mm['accuracy'] - cb['accuracy']:+.4f}")
        experiment_logger.info(f"     Model: {os.path.join(output_dir, f'run_{run_id:02d}_multimodal/models/best_multimodal.pth')}")
        
    
       
        experiment_logger.info(f"\n🤖 Training Adversarial Multimodal...")
        adversarial_dataloaders = create_species_adversarial_dataloaders(
            filtered_splits, transforms_dict, adversarial_config.data.batch_size, 
            adversarial_config.data.num_workers, captions_data, clip_tokenizer, species_to_idx
        )
        
        adversarial_trainer = SpeciesAdversarialTrainer(adversarial_config, species_to_idx, experiment_logger)
        adversarial_trainer.setup_training(filtered_splits['train'][1])
        adversarial_training = adversarial_trainer.train(
            adversarial_dataloaders['train'], adversarial_dataloaders['val']
        )
        adversarial_results = adversarial_trainer.evaluate(adversarial_dataloaders['test'])
        
        am = adversarial_results['overall_metrics']
        experiment_logger.info(f"  ✓ Adversarial: Acc={am['accuracy']:.4f}, F1={am['f1_score']:.4f}, MCC={am['mcc']:.4f}")
        experiment_logger.info(f"    vs Multimodal: {am['accuracy'] - mm['accuracy']:+.4f}")
        experiment_logger.info(f"    Species Disc: {adversarial_results['species_discrimination_accuracy']:.4f}")
        experiment_logger.info(f"     Model: {os.path.join(output_dir, f'run_{run_id:02d}_adversarial/models/best_species_adversarial.pth')}")
        
    
        experiment_logger.info(f"\n📈 RUN {run_id} COMPLETE - 4-WAY COMPARISON:")
        if test_species_pair:
            experiment_logger.info(f"  Test Species: {test_species_pair}")
        experiment_logger.info(f"  1. Single Modal:     {sm['accuracy']:.4f}")
        experiment_logger.info(f"  2. CLIP Baseline:    {cb['accuracy']:.4f} ({cb['accuracy'] - sm['accuracy']:+.4f})")
        experiment_logger.info(f"  3. Multimodal:       {mm['accuracy']:.4f} ({mm['accuracy'] - cb['accuracy']:+.4f})")
        experiment_logger.info(f"  4. Adversarial:      {am['accuracy']:.4f} ({am['accuracy'] - mm['accuracy']:+.4f})")
        experiment_logger.info(f"  Total Improvement:   {am['accuracy'] - sm['accuracy']:+.4f} ({(am['accuracy'] - sm['accuracy'])/sm['accuracy']*100:+.2f}%)")
        
        # Compile results
        experiment_result = {
            'run_id': run_id,
            'test_species_pair': list(test_species_pair) if test_species_pair else None,
            'seed': seed,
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
                'no_overlap': split_analysis['no_overlap']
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
                }
            },
            'multimodal_custom_captions': {
                'test_metrics': multimodal_results['overall_metrics'],
                'training_info': {
                    'best_epoch': multimodal_training['best_epoch'],
                    'best_val_loss': multimodal_training['best_val_loss']
                }
            },
            'adversarial_multimodal': {
                'test_metrics': adversarial_results['overall_metrics'],
                'species_discrimination_accuracy': adversarial_results['species_discrimination_accuracy'],
                'training_info': {
                    'best_epoch': adversarial_training['best_epoch'],
                    'best_val_loss': adversarial_training['best_val_loss']
                }
            }
        }
        
        experiment_logger.info(f"✅ Experiment {run_id} completed successfully")
        return experiment_result
        
    except Exception as e:
        experiment_logger.error(f"❌ Experiment {run_id} failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def compute_adversarial_statistics(results: List[Dict]) -> Dict[str, Any]:
    """Compute statistical analysis across all experiments"""
    
    def analyze_paired_metric(baseline, test, metric_name):
        """Analyze paired comparisons"""
        baseline_arr = np.array(baseline)
        test_arr = np.array(test)
        improvements = test_arr - baseline_arr
        
        # Paired t-test
        t_stat, p_value = stats.ttest_rel(test_arr, baseline_arr)
        
        # Effect size (Cohen's d for paired samples)
        mean_diff = np.mean(improvements)
        std_diff = np.std(improvements, ddof=1)
        cohens_d = mean_diff / std_diff if std_diff > 0 else 0
        
        # Confidence interval
        se = std_diff / np.sqrt(len(improvements))
        ci_95 = (mean_diff - 1.96*se, mean_diff + 1.96*se)
        
        # Count improvements
        better = np.sum(improvements > 0)
        equal = np.sum(improvements == 0)
        worse = np.sum(improvements < 0)
        
        return {
            f'{metric_name}_baseline_mean': float(np.mean(baseline_arr)),
            f'{metric_name}_test_mean': float(np.mean(test_arr)),
            f'{metric_name}_mean_improvement': float(mean_diff),
            f'{metric_name}_relative_improvement_pct': float(100 * mean_diff / np.mean(baseline_arr)),
            f'{metric_name}_p_value': float(p_value),
            f'{metric_name}_t_statistic': float(t_stat),
            f'{metric_name}_significant_at_05': str(p_value < 0.05),
            f'{metric_name}_effect_size_cohens_d': float(cohens_d),
            f'{metric_name}_confidence_interval_95': [float(ci_95[0]), float(ci_95[1])],
            f'{metric_name}_std_improvement': float(std_diff),
            f'{metric_name}_better_equal_worse': f"{better}/{equal}/{worse}"
        }
    
    # Extract all metrics
    single_acc = [exp['single_modal_baseline']['test_metrics']['accuracy'] for exp in results]
    single_f1 = [exp['single_modal_baseline']['test_metrics']['f1_score'] for exp in results]
    single_mcc = [exp['single_modal_baseline']['test_metrics']['mcc'] for exp in results]
    
    clip_acc = [exp['clip_baseline']['test_metrics']['accuracy'] for exp in results]
    clip_f1 = [exp['clip_baseline']['test_metrics']['f1_score'] for exp in results]
    clip_mcc = [exp['clip_baseline']['test_metrics']['mcc'] for exp in results]
    
    multi_acc = [exp['multimodal_custom_captions']['test_metrics']['accuracy'] for exp in results]
    multi_f1 = [exp['multimodal_custom_captions']['test_metrics']['f1_score'] for exp in results]
    multi_mcc = [exp['multimodal_custom_captions']['test_metrics']['mcc'] for exp in results]
    
    adv_acc = [exp['adversarial_multimodal']['test_metrics']['accuracy'] for exp in results]
    adv_f1 = [exp['adversarial_multimodal']['test_metrics']['f1_score'] for exp in results]
    adv_mcc = [exp['adversarial_multimodal']['test_metrics']['mcc'] for exp in results]
    
    species_disc = [exp['adversarial_multimodal']['species_discrimination_accuracy'] for exp in results]
    
    return {
        'num_experiments': len(results),
        'clip_baseline_vs_single_modal': {
            'accuracy': analyze_paired_metric(single_acc, clip_acc, 'accuracy'),
            'f1_score': analyze_paired_metric(single_f1, clip_f1, 'f1_score'),
            'mcc': analyze_paired_metric(single_mcc, clip_mcc, 'mcc')
        },
        'multimodal_vs_clip_baseline': {
            'accuracy': analyze_paired_metric(clip_acc, multi_acc, 'accuracy'),
            'f1_score': analyze_paired_metric(clip_f1, multi_f1, 'f1_score'),
            'mcc': analyze_paired_metric(clip_mcc, multi_mcc, 'mcc')
        },
        'adversarial_vs_multimodal': {
            'accuracy': analyze_paired_metric(multi_acc, adv_acc, 'accuracy'),
            'f1_score': analyze_paired_metric(multi_f1, adv_f1, 'f1_score'),
            'mcc': analyze_paired_metric(multi_mcc, adv_mcc, 'mcc')
        },
        'adversarial_vs_single_modal_total': {
            'accuracy': analyze_paired_metric(single_acc, adv_acc, 'accuracy'),
            'f1_score': analyze_paired_metric(single_f1, adv_f1, 'f1_score'),
            'mcc': analyze_paired_metric(single_mcc, adv_mcc, 'mcc')
        },
        'species_discrimination_analysis': {
            'mean_accuracy': float(np.mean(species_disc)),
            'std_accuracy': float(np.std(species_disc)),
            'min_accuracy': float(np.min(species_disc)),
            'max_accuracy': float(np.max(species_disc)),
            'good_adversarial_training': bool(np.mean(species_disc) < 0.5)
        }
    }


def print_adversarial_summary(experiment_results: Dict, output_dir: str, logger):
    """Print comprehensive summary"""
    
    logger.info("\n" + "="*100)
    if experiment_results.get('experiment_type') == 'all_combinations':
        logger.info("🧬 ALL 36 OOD COMBINATIONS - COMPLETE RESULTS")
    else:
        logger.info("🧬 SPECIES-ADVERSARIAL GENERALIZATION RESULTS")
    logger.info("="*100)
    
    successful = len(experiment_results['successful_experiments'])
    failed = len(experiment_results['failed_experiments'])
    total = experiment_results.get('num_runs', successful + failed)
    
    logger.info(f"Completed: {successful}/{total}")
    if failed > 0:
        logger.info(f"Failed: {failed}/{total}")
    
    if 'statistical_analysis' in experiment_results:
        stats_data = experiment_results['statistical_analysis']
        
        logger.info(f"\n🎯 STATISTICAL ANALYSIS:")
        logger.info(f"=" * 100)
        
        for comparison_name, comparison_title in [
            ('clip_baseline_vs_single_modal', '1️⃣ CLIP BASELINE vs SINGLE MODAL'),
            ('multimodal_vs_clip_baseline', '2️⃣ MULTIMODAL vs CLIP BASELINE'),
            ('adversarial_vs_multimodal', '3️⃣ ADVERSARIAL vs MULTIMODAL'),
            ('adversarial_vs_single_modal_total', '4️⃣ ADVERSARIAL vs SINGLE (Total)')
        ]:
            logger.info(f"\n{comparison_title}:")
            logger.info("-" * 100)
            
            for metric in ['accuracy', 'f1_score', 'mcc']:
                data = stats_data[comparison_name][metric]
                logger.info(f"\n{metric.upper()}:")
                logger.info(f"  Baseline:    {data[f'{metric}_baseline_mean']:.4f}")
                logger.info(f"  Test:        {data[f'{metric}_test_mean']:.4f}")
                logger.info(f"  Improvement: {data[f'{metric}_mean_improvement']:+.4f} ({data[f'{metric}_relative_improvement_pct']:+.2f}%)")
                logger.info(f"  p-value:     {data[f'{metric}_p_value']:.6f} {'✅ Significant' if data[f'{metric}_significant_at_05'] == 'True' else '❌ Not significant'}")
                logger.info(f"  Cohen's d:   {data[f'{metric}_effect_size_cohens_d']:.3f}")
                logger.info(f"  95% CI:      [{data[f'{metric}_confidence_interval_95'][0]:+.4f}, {data[f'{metric}_confidence_interval_95'][1]:+.4f}]")
        
        species_stats = stats_data['species_discrimination_analysis']
        logger.info(f"\n🎭 SPECIES DISCRIMINATION:")
        logger.info(f"  Mean: {species_stats['mean_accuracy']:.4f}")
        logger.info(f"  Range: [{species_stats['min_accuracy']:.4f}, {species_stats['max_accuracy']:.4f}]")
        logger.info(f"  Good Training: {'✅ Yes' if species_stats['good_adversarial_training'] else '❌ No'}")
    
    logger.info(f"\n💾 Results saved to: {output_dir}")
    logger.info("="*100)


def run_adversarial_generalization_experiment(dataset_path: str, balance_strategy: str, 
                                            output_base_dir: str, num_runs: int = 10,
                                            use_all_combinations: bool = False) -> Dict[str, Any]:
   
    
    if use_all_combinations:
        experiment_name = f"adversarial_species_all_combos_{balance_strategy.replace(':', '_')}"
    else:
        experiment_name = f"adversarial_species_generalization_{balance_strategy.replace(':', '_')}"
    
    output_dir = os.path.join(output_base_dir, experiment_name)
    os.makedirs(output_dir, exist_ok=True)
    
    from utils import setup_logging
    log_file = os.path.join(output_dir, 'experiment_log.txt')
    logger = setup_logging("INFO", log_file)
    
    logger.info(f"SPECIES-ADVERSARIAL GENERALIZATION EXPERIMENT")
    logger.info(f"Mode: {'ALL 36 COMBINATIONS' if use_all_combinations else f'{num_runs} RANDOM RUNS'}")
    logger.info(f"Comparing:")
    logger.info(f"  1. Single Modal")
    logger.info(f"  2. CLIP Baseline")
    logger.info(f"  3. Multimodal")
    logger.info(f"  4. Adversarial Multimodal")
    logger.info(f"Output: {output_dir}")
    
    # Get all combinations if needed
    if use_all_combinations:
        from dataset import prepare_dataset
        from random_species_splitter import get_all_species_combinations
        
        # Load dataset to get species list
        image_paths, labels, species_list = prepare_dataset(dataset_path, balance_strategy, logger)
        all_test_combinations = get_all_species_combinations(species_list, n_test_species=2)
        
        logger.info(f"\n📋 Testing ALL {len(all_test_combinations)} species combinations:")
        for i, combo in enumerate(all_test_combinations, 1):
            logger.info(f"  {i:2d}. {combo[0]} + {combo[1]}")
        
        num_experiments = len(all_test_combinations)
    else:
        all_test_combinations = [None] * num_runs
        num_experiments = num_runs
    
    # Generate captions once
    logger.info(f"\n📝 Generating captions...")
    captions_file = os.path.join(output_dir, 'adversarial_experiment_captions.json')
    
    if not os.path.exists(captions_file):
        caption_cmd = [
            sys.executable, 'caption_generator.py',
            '--dataset_path', dataset_path,
            '--output_file', captions_file,
            '--balance_strategy', balance_strategy,
            '--device', 'auto'
        ]
        
        try:
            subprocess.run(caption_cmd, check=True)
            logger.info(f"✅ Captions generated")
        except subprocess.CalledProcessError:
            logger.error(f"❌ Caption generation failed")
            return {}
    else:
        logger.info(f"✅ Using existing captions")
    
    # Run experiments
    experiment_results = {
        'experiment_type': 'all_combinations' if use_all_combinations else 'random_sampling',
        'experiment_name': experiment_name,
        'balance_strategy': balance_strategy,
        'num_runs': num_experiments,
        'start_time': datetime.now().isoformat(),
        'successful_experiments': [],
        'failed_experiments': []
    }
    
    logger.info(f"\n🔬 Running {num_experiments} experiments...")
    
    for run_idx in range(num_experiments):
        run_id = run_idx + 1
        seed = 42 + run_idx * 100
        test_species_pair = all_test_combinations[run_idx] if use_all_combinations else None
        
        result = run_single_adversarial_experiment(
            dataset_path, balance_strategy, captions_file, 
            output_dir, run_id, seed, logger,
            test_species_pair=test_species_pair
        )
        
        if result is not None:
            experiment_results['successful_experiments'].append(result)
            if use_all_combinations:
                logger.info(f"✅ Completed {run_id}/{num_experiments}: {test_species_pair}")
            else:
                logger.info(f"✅ Completed {run_id}/{num_experiments}")
        else:
            experiment_results['failed_experiments'].append({
                'run_id': run_id,
                'test_species': list(test_species_pair) if test_species_pair else None,
                'seed': seed
            })
            logger.error(f"❌ Failed {run_id}/{num_experiments}")
    
    # Statistical analysis
    successful_runs = len(experiment_results['successful_experiments'])
    if successful_runs >= 3:
        logger.info(f"\n📊 Computing statistical analysis...")
        stats_results = compute_adversarial_statistics(experiment_results['successful_experiments'])
        experiment_results['statistical_analysis'] = stats_results
    
    # Save results
    experiment_results['end_time'] = datetime.now().isoformat()
    experiment_results['successful_runs'] = successful_runs
    experiment_results['failed_runs'] = len(experiment_results['failed_experiments'])
    
    results_file = os.path.join(output_dir, 'adversarial_generalization_results.json')
    with open(results_file, 'w') as f:
        json.dump(experiment_results, f, indent=2, default=str)
    
    # Print summary
    print_adversarial_summary(experiment_results, output_dir, logger)
    
    if use_all_combinations:
        logger.info(f"\n🎉 ALL {num_experiments} COMBINATIONS COMPLETE!")
        logger.info(f"   Successful: {successful_runs}/{num_experiments}")
        logger.info(f"   Failed: {len(experiment_results['failed_experiments'])}/{num_experiments}")
    
    return experiment_results


def main():
    parser = argparse.ArgumentParser(description="Run adversarial experiments with OOD species splits")
    parser.add_argument('--dataset_path', type=str, required=True)
    parser.add_argument('--balance_strategy', type=str, default='1:10')
    parser.add_argument('--output_dir', type=str, default='./ood_adversarial')
    parser.add_argument('--num_runs', type=int, default=20,
                       help='Number of runs (only used without --all_combinations)')
    parser.add_argument('--all_combinations', action='store_true',
                       help='Test all 36 possible 2-species combinations instead of random sampling')
    
    args = parser.parse_args()
    
    if args.all_combinations:
        print("✅ Using ALL 36 combinations approach")
        print("   This will test every possible 2-species OOD scenario")
    else:
        print(f"⚠️  Using random sampling approach ({args.num_runs} runs)")
        print("   Consider using --all_combinations for complete coverage")
    
    run_adversarial_generalization_experiment(
        args.dataset_path,
        args.balance_strategy,
        args.output_dir,
        args.num_runs,
        use_all_combinations=args.all_combinations
    )


if __name__ == "__main__":
    main()