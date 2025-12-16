import cv2
import numpy as np
import torch
import yaml
from collections import deque
import time
import os
import sys
import logging
sys.path.insert(0, 'OpenGait/opengait')  # For utils
sys.path.insert(0, 'OpenGait')  # For opengait package

# Patch torch.distributed to avoid initialization issues
torch.distributed.get_rank = lambda: 0
torch.distributed.get_world_size = lambda: 1
torch.distributed.is_initialized = lambda: True

# OpenGait imports
from OpenGait.opengait.modeling.base_model import BaseModel
from OpenGait.opengait.utils import config_loader
from OpenGait.datasets.pretreatment_heatmap import GenerateHeatmapTransform, HeatmapAlignment

class LiveGaitInference:
    def __init__(self, config_path='OpenGait/configs/skeletongait/skeletongait++_CCPG.yaml', checkpoint_path=None, seq_len=30, img_size=64):
        self.seq_len = seq_len
        self.img_size = img_size
        
        # Initialize distributed for single process if not already
        if not torch.distributed.is_initialized():
            os.environ['MASTER_ADDR'] = '127.0.0.1'
            os.environ['MASTER_PORT'] = '12345'
            try:
                torch.distributed.init_process_group('gloo', rank=0, world_size=1)
            except Exception as e:
                print(f"Warning: Could not initialize distributed: {e}. Proceeding without.")
                # Patch to avoid errors
                torch.distributed.get_rank = lambda: 0
                torch.distributed.get_world_size = lambda: 1
                torch.distributed.is_initialized = lambda: True
        
        # Load config
        with open(config_path, 'r', encoding='utf-8', errors='ignore') as f:
            self.cfgs = yaml.safe_load(f)
        
        # For inference-only usage, we don't need dataset loaders
        # Temporarily disable test loader creation by modifying config
        if 'evaluator_cfg' in self.cfgs:
            # Remove evaluator config to prevent test loader creation
            self.cfgs.pop('evaluator_cfg', None)
        
        # Load model (without dataset loaders for inference)
        try:
            self.model = BaseModel(self.cfgs, training=False)
        except Exception as e:
            if 'dataset' in str(e).lower() or 'json' in str(e).lower():
                # Try with minimal config that avoids dataset loading
                minimal_cfgs = {
                    'model_cfg': self.cfgs.get('model_cfg', {}),
                    'trainer_cfg': {'enable_float16': False},
                    'evaluator_cfg': {'enable_float16': False}
                }
                self.model = BaseModel(minimal_cfgs, training=False)
            else:
                raise
        
        if checkpoint_path:
            self.model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
        self.model.eval()
        
        # Load heatmap generator config
        with open('OpenGait/configs/skeletongait/pretreatment_heatmap.yaml', 'r', encoding='utf-8', errors='ignore') as f:
            heatmap_cfg = yaml.safe_load(f)
        
        # Replace variables
        def replace_variables(data, context=None):
            if context is None:
                context = {}
            if isinstance(data, dict):
                for key, value in data.items():
                    data[key] = replace_variables(value, context)
            elif isinstance(data, list):
                data = [replace_variables(item, context) for item in data]
            elif isinstance(data, str):
                if data.startswith('${') and data.endswith('}'):
                    var_path = data[2:-1].split('.')
                    var_value = context
                    try:
                        for part in var_path:
                            var_value = var_value[part]
                        return var_value
                    except KeyError:
                        raise ValueError(f"Variable {data} not found in context")
            return data
        
        heatmap_cfg = replace_variables(heatmap_cfg, heatmap_cfg)
        
        self.heatmap_transform = GenerateHeatmapTransform(**heatmap_cfg)
        
        # For silhouette alignment
        self.sil_align = HeatmapAlignment(**heatmap_cfg['align_args'])
        
        # History for sequences
        self.track_histories = {}  # track_id: deque of frames
    
    def preprocess_keypoints(self, keypoints, bbox, img_shape):
        """
        Preprocess keypoints to pose heatmap [2, H, W] and silhouette [1, H, W]
        keypoints: (17, 3) COCO17 format
        bbox: (x, y, w, h)
        img_shape: (H, W)
        Returns: (3, img_size, img_size) tensor
        """
        # Prepare pose data for transform: (T=1, V=17, C=3)
        pose_data = keypoints[np.newaxis, ...]  # (1, 17, 3)
        
        # Generate pose heatmap [1, 2, H, W]
        pose_heatmap = self.heatmap_transform(pose_data)[0]  # (2, H, W)
        
        # Generate silhouette
        sil = self.generate_silhouette(bbox, img_shape)
        sil = sil[np.newaxis, ...]  # (1, 1, H, W)
        sil = self.sil_align(sil)[0]  # Align to (1, H, W)
        
        # Concatenate
        combined = np.concatenate([pose_heatmap, sil], axis=0)  # (3, H, W)
        
        return torch.tensor(combined, dtype=torch.float32) / 255.0  # Normalize to 0-1?
    
    def generate_silhouette(self, bbox, img_shape):
        """
        Generate raw silhouette from bbox [1, raw_H, raw_W]
        """
        raw_size = 128  # From config
        sil = np.zeros((raw_size, raw_size), dtype=np.uint8)
        
        # Normalize bbox to raw_size
        x, y, w, h = bbox
        x1 = x / img_shape[1] * raw_size
        y1 = y / img_shape[0] * raw_size
        x2 = (x + w) / img_shape[1] * raw_size
        y2 = (y + h) / img_shape[0] * raw_size
        
        # Fill
        sil[int(y1):int(y2), int(x1):int(x2)] = 255
        
        return sil[np.newaxis, ...]  # (1, H, W)
    
    def add_frame(self, track_id, keypoints, bbox, img_shape):
        """
        Add a frame for a track
        keypoints: (17, 3) COCO17
        """
        frame_data = self.preprocess_keypoints(keypoints, bbox, img_shape)
        
        if track_id not in self.track_histories:
            self.track_histories[track_id] = deque(maxlen=self.seq_len)
        
        self.track_histories[track_id].append(frame_data)
    
    def infer(self, track_id):
        """
        Perform inference for a track
        """
        if track_id not in self.track_histories or len(self.track_histories[track_id]) < self.seq_len:
            return None
        
        # Stack sequence
        seq = torch.stack(list(self.track_histories[track_id]), dim=0)  # (T, 3, H, W)
        seq = seq.unsqueeze(0)  # (1, T, 3, H, W)
        
        with torch.no_grad():
            inputs = [seq, None, None, None, torch.tensor([self.seq_len])]
            outputs = self.model(inputs)
        
        # Return embedding
        embedding = outputs['inference_feat']['embeddings'][0]  # (C,)
        return embedding.cpu().numpy()
    
    def reset_track(self, track_id):
        if track_id in self.track_histories:
            self.track_histories[track_id].clear()

# Example usage
if __name__ == '__main__':
    # Initialize
    inferencer = LiveGaitInference(
    config_path='OpenGait/configs/skeletongait/skeletongait++_CCPG.yaml',
    checkpoint_path='behavioraldetector/OpenGait/output/SkeletonGait-60000.pt'
)
    
    # Simulate live loop
    # Assume keypoints are in COCO17 format
    # For YOLOv11x-pose, it outputs 17 keypoints, so no need to convert
    
    print("Live inference script ready. Integrate with your pose detection pipeline.")

class GaitGallery:
    def __init__(self):
        self.gallery = {}  # id: embedding
    
    def add_person(self, person_id, embedding):
        self.gallery[person_id] = embedding
    
    def identify(self, embedding, threshold=0.5):
        best_id = None
        best_score = -1
        for pid, emb in self.gallery.items():
            score = np.dot(embedding, emb) / (np.linalg.norm(embedding) * np.linalg.norm(emb))
            if score > best_score:
                best_score = score
                best_id = pid
        if best_score > threshold:
            return best_id, best_score
        return None, best_score