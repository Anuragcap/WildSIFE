import torch
from typing import List, Dict, Any, Optional
from torchvision import transforms

from dataset import WildlifeDataset


class CLIPBaselineDataset(WildlifeDataset):
    
    def __init__(self, image_paths: List[str], labels: List[int], species: List[str],
                 clip_tokenizer, transform: Optional[transforms.Compose] = None):
       
        super().__init__(image_paths, labels, species, transform)
        self.clip_tokenizer = clip_tokenizer
    
    def get_baseline_caption(self) -> str:
        
        return "a photo of an animal"
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Get base item (image, label, species)
        item = super().__getitem__(idx)
        
        # Generate minimal baseline caption
        # Same caption for ALL images - completely label-agnostic
        caption = self.get_baseline_caption()
        
        # Tokenize caption
        try:
            text_tokens = self.clip_tokenizer([caption]).squeeze(0)
        except Exception as e:
            print(f"Error tokenizing caption for {self.image_paths[idx]}: {str(e)}")
            # Use empty token sequence as fallback
            text_tokens = torch.zeros(77, dtype=torch.long)  # CLIP's max length
        
        item['text'] = text_tokens
        item['caption'] = caption
        
        return item


def create_clip_baseline_dataloaders(splits: Dict, transforms_dict: Dict,
                                     batch_size: int, num_workers: int,
                                     clip_tokenizer):
    
    from torch.utils.data import DataLoader
    from dataset import collate_fn
    
    dataloaders = {}
    
    for split_name, (paths, labels, species_list) in splits.items():
        transform = transforms_dict[split_name]
        
        # Create baseline dataset with minimal template
        dataset = CLIPBaselineDataset(
            image_paths=paths,
            labels=labels,
            species=species_list,
            clip_tokenizer=clip_tokenizer,
            transform=transform
        )
        
        # Create dataloader
        shuffle = (split_name == 'train')
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=torch.cuda.is_available()
        )
        
        dataloaders[split_name] = dataloader
        
        # Print info
        print(f"{split_name.capitalize()} dataset: {len(dataset)} samples")
        print(f"  Using template: '{dataset.get_baseline_caption()}'")
    
    return dataloaders