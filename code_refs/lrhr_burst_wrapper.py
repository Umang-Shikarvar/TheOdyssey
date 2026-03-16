import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from datasets import register
from utils import to_pixel_samples

@register('precomputed-lrhr-burst')
class PrecomputedLRHRBurst(Dataset):
    """
    Dataset for precomputed LR/HR burst pairs.

    Supports file layouts like:
    - HR: /path/to/HR/000123.pt
    - LR: /path/to/LR/000123_0.pt ... /path/to/LR/000123_3.pt

    Also supports .npy and .npz files. For .npz files, keys 'hr' and 'lr'
    are expected.
    """
    def __init__(
        self,
        split_file=None,
        hr_dir=None,
        lr_dir=None,
        split='train',
        val_ratio=0.2,
        seed=42,
        num_images=4,
        sample_q=None,
    ):
        if split_file is not None:
            with open(split_file, 'r') as f:
                hr_files = [l.strip() for l in f if l.strip()]
        elif hr_dir is not None and lr_dir is not None:
            hr_files = [
                os.path.join(hr_dir, n) for n in sorted(os.listdir(hr_dir))
                if os.path.splitext(n)[1].lower() in {'.pt', '.npy', '.npz'}
            ]
        else:
            raise ValueError('Provide either split_file or both hr_dir and lr_dir.')

        if split_file is None and split in {'train', 'val'} and len(hr_files) > 1:
            rng = random.Random(seed)
            indices = list(range(len(hr_files)))
            rng.shuffle(indices)
            n_val = max(1, int(round(len(indices) * float(val_ratio))))
            if len(indices) - n_val <= 0:
                n_val = len(indices) - 1
            val_set = set(indices[:n_val])
            if split == 'train':
                hr_files = [p for i, p in enumerate(hr_files) if i not in val_set]
            else:
                hr_files = [p for i, p in enumerate(hr_files) if i in val_set]

        self.num_images = num_images
        self.sample_q = sample_q
        self.lr_dir = lr_dir

        self.samples = []
        for hr_path in hr_files:
            base = os.path.splitext(os.path.basename(hr_path))[0]
            lr_paths = self._find_lr_paths(base, hr_path)
            if lr_paths is not None:
                self.samples.append((hr_path, lr_paths))

        if len(self.samples) == 0:
            raise RuntimeError('No complete LR/HR burst samples found.')

    def _find_lr_paths(self, base, hr_path):
        if self.lr_dir is None:
            root = os.path.dirname(hr_path)
            ext = os.path.splitext(hr_path)[1]
            candidates = [os.path.join(root, f"{base}_lr{i+1}{ext}") for i in range(self.num_images)]
            if all(os.path.exists(p) for p in candidates):
                return candidates
            return None

        exts = ['.pt', '.npy', '.npz']
        out = []
        for i in range(self.num_images):
            found = None
            for ext in exts:
                p = os.path.join(self.lr_dir, f"{base}_{i}{ext}")
                if os.path.exists(p):
                    found = p
                    break
            if found is None:
                return None
            out.append(found)
        return out

    @staticmethod
    def _normalize_01(arr):
        arr = torch.nan_to_num(arr.float(), nan=0.0, posinf=1.0, neginf=0.0)
        vmin = float(arr.min())
        vmax = float(arr.max())

        # Fast path for already normalized data.
        if 0.0 <= vmin and vmax <= 1.0:
            return arr

        # Common imaging ranges.
        if vmax > 255.0 and vmax <= 70000.0:
            arr = arr / 65535.0
        elif vmax > 1.0 and vmax <= 255.0:
            arr = arr / 255.0

        # Generic fallback for unknown ranges.
        vmin2 = float(arr.min())
        vmax2 = float(arr.max())
        if vmax2 > 1.0 or vmin2 < 0.0:
            denom = max(vmax2 - vmin2, 1e-8)
            arr = (arr - vmin2) / denom

        return arr.clamp(0.0, 1.0)

    @staticmethod
    def _load_tensor(path, key=None):
        ext = os.path.splitext(path)[1].lower()
        if ext == '.pt':
            x = torch.load(path)
            if not isinstance(x, torch.Tensor):
                raise ValueError(f'Expected tensor in {path}')
            arr = x.float()
        elif ext == '.npy':
            arr = torch.from_numpy(np.load(path)).float()
        elif ext == '.npz':
            if key is None:
                raise ValueError('key is required for .npz files')
            arr = torch.from_numpy(np.load(path)[key]).float()
        else:
            raise ValueError(f'Unsupported file extension: {ext}')

        if arr.dim() == 2:
            arr = arr.unsqueeze(0)
        return PrecomputedLRHRBurst._normalize_01(arr)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        hr_path, lr_paths = self.samples[idx]

        # Load all LR frames
        lr_imgs = []
        for lp in lr_paths:
            key = 'lr' if lp.lower().endswith('.npz') else None
            lr_imgs.append(self._load_tensor(lp, key=key))
        lr_stack = torch.stack(lr_imgs, dim=0)  # [N, 1, H_lr, W_lr]

        # Load HR from dedicated HR file
        hr_key = 'hr' if hr_path.lower().endswith('.npz') else None
        hr = self._load_tensor(hr_path, key=hr_key)

        s = hr.shape[-1] // lr_stack.shape[-1]  # scale factor
        hr_coord, hr_rgb = to_pixel_samples(hr.contiguous())
        if self.sample_q is not None:
            q = min(self.sample_q, len(hr_coord))

            # Astronomy patches are often sparse; pure random sampling can pick
            # almost all-zero pixels and yield inflated PSNR. Mix bright+random.
            intensity = hr_rgb.abs().sum(dim=1)
            bright_idx = torch.nonzero(intensity > 1e-4, as_tuple=False).squeeze(1)

            n_bright = min(q // 2, int(bright_idx.numel()))
            if n_bright > 0:
                perm_b = torch.randperm(bright_idx.numel())[:n_bright]
                sel_bright = bright_idx[perm_b]
            else:
                sel_bright = torch.empty(0, dtype=torch.long)

            n_rand = q - int(sel_bright.numel())
            rand_idx = torch.randperm(len(hr_coord))[:n_rand]

            sample_lst = torch.cat([sel_bright, rand_idx], dim=0)
            sample_lst = sample_lst[torch.randperm(sample_lst.numel())]

            hr_coord = hr_coord[sample_lst]
            hr_rgb = hr_rgb[sample_lst]
        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / hr.shape[-2]
        cell[:, 1] *= 2 / hr.shape[-1]
        return {
            'inp': lr_stack,  # [N, 1, H_lr, W_lr]
            'coord': hr_coord,
            'cell': cell,
            'gt': hr_rgb,
            'scale': s,
        }

# For validation: helper to split HR into 4 quadrants and process each with its LR

def split_hr_into_quadrants(hr):
    # hr: [1, H, W]
    H, W = hr.shape[-2:]
    h2, w2 = H // 2, W // 2
    return [
        hr[:, :h2, :w2],   # top-left
        hr[:, :h2, w2:],   # top-right
        hr[:, h2:, :w2],   # bottom-left
        hr[:, h2:, w2:],   # bottom-right
    ]

def concat_quadrants(quads):
    # quads: list of 4 [1, h2, w2] tensors
    top = torch.cat([quads[0], quads[1]], dim=-1)
    bot = torch.cat([quads[2], quads[3]], dim=-1)
    return torch.cat([top, bot], dim=-2)
