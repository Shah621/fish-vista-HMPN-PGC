import torch
from torch.utils.data import Dataset
import os
import csv
from PIL import Image
import numpy as np
import torchvision.transforms.functional as TF

class FishVistaDataset(Dataset):
    def __init__(self, root_dir, split='train', task='all', transform=None, return_masks=True):
        """
        root_dir: path to Fish-Vista dataset
        split: 'train', 'val', or 'test'
        task: 'classification', 'identification', 'segmentation', or 'all'
        transform: torchvision transforms
        """
        self.root_dir = root_dir
        self.split = split
        self.task = task
        self.transform = transform
        self.return_masks = return_masks
        
        # Determine global species vocab
        train_cls_csv = os.path.join(self.root_dir, 'classification_train.csv')
        self.species_list = sorted(list(self._get_unique_species(train_cls_csv)))
        self.species_to_id = {s: i for i, s in enumerate(self.species_list)}
        
        # Load dataset items for the requested split
        cls_csv = os.path.join(self.root_dir, f'classification_{split}.csv')
        id_csv = os.path.join(self.root_dir, f'identification_{split}.csv')
        seg_csv = os.path.join(self.root_dir, f'segmentation_{split}.csv')
        
        # Map filenames to metadata
        self.data_map = {}
        
        if os.path.exists(cls_csv):
            with open(cls_csv, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    fname = row['filename']
                    self.data_map[fname] = {
                        'image_path': os.path.join(self.root_dir, row.get('file_name', '')),
                        'species': row.get('standardized_species', row.get('family', '')),
                        'traits': [-1.0, -1.0, -1.0, -1.0],
                        'has_mask': False
                    }
                    
        if os.path.exists(id_csv) and task in ['all', 'identification']:
            with open(id_csv, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    fname = row['filename']
                    if fname not in self.data_map:
                        self.data_map[fname] = {
                            'image_path': os.path.join(self.root_dir, row.get('file_name', '')),
                            'species': row.get('standardized_species', ''),
                            'traits': [-1.0, -1.0, -1.0, -1.0],
                            'has_mask': False
                        }
                    
                    traits = []
                    for t in ['adipose_fin', 'pelvic_fin', 'barbel', 'multiple_dorsal_fin']:
                        val = row.get(t, '')
                        try:
                            traits.append(float(val))
                        except ValueError:
                            traits.append(-1.0)
                    self.data_map[fname]['traits'] = traits

        if self.return_masks and os.path.exists(seg_csv) and task in ['all', 'segmentation']:
            with open(seg_csv, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    fname = row['filename']
                    if fname in self.data_map:
                        self.data_map[fname]['has_mask'] = True
                        base_name = os.path.splitext(fname)[0]
                        self.data_map[fname]['mask_name'] = f"{base_name}.png"
                        
        self.filenames = list(self.data_map.keys())
        # Cache traits for fast access and WSLP updates
        self.labels = [self.data_map[fname]['traits'] for fname in self.filenames]

    def _get_unique_species(self, csv_path):
        species = set()
        if os.path.exists(csv_path):
            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    s = row.get('standardized_species', row.get('family', ''))
                    if s:
                        species.add(s)
        return list(species)

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        data = self.data_map[fname]
        
        try:
            image = Image.open(data['image_path']).convert('RGB')
        except Exception:
            # Fallback if image doesn't exist
            image = Image.new('RGB', (448, 448), (0, 0, 0))
            
        cls_target = self.species_to_id.get(data['species'], 0)
        id_target = torch.tensor(self.labels[idx], dtype=torch.float32)
        species_id = cls_target

        seg_target, seg_dist_map = None, None

        if self.return_masks:
            # 9 trait classes
            seg_target_np = np.zeros((9, image.size[1], image.size[0]), dtype=np.float32)
            if data.get('has_mask'):
                mask_path = os.path.join(self.root_dir, 'segmentation_masks', 'images', data['mask_name'])
                try:
                    if os.path.exists(mask_path):
                        mask_img = Image.open(mask_path)
                        mask_np = np.array(mask_img)
                        for i in range(1, 10):
                            seg_target_np[i-1][mask_np == i] = 1.0
                except Exception:
                    pass
            seg_target = torch.from_numpy(seg_target_np)
            seg_dist_map = seg_target.clone() # Approximation for boundary loss

        if self.transform is not None:
            image = self.transform(image)
        
        if self.return_masks and isinstance(image, torch.Tensor):
            # Align mask size to the transformed image size
            _, h, w = image.shape
            seg_target = TF.resize(seg_target, (h, w), interpolation=TF.InterpolationMode.NEAREST)
            seg_dist_map = TF.resize(seg_dist_map, (h, w), interpolation=TF.InterpolationMode.NEAREST)

        if self.return_masks:
            return image, cls_target, id_target, seg_target, seg_dist_map, species_id
            
        return image, cls_target, id_target, species_id
        
    def update_labels(self, new_labels):
        """
        Update trait identification labels in-place with WSLP refined labels.
        """
        self.labels = new_labels
