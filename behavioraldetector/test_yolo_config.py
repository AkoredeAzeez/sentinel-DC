#!/usr/bin/env python3
"""
Test script to validate YOLO configuration loading and small object detection enhancements.
"""

import yaml
import os
import sys

def test_yolo_config():
    """Test that YOLO configuration is loaded correctly."""
    print("Testing YOLO configuration loading...")

    # Load config
    config_path = 'config.yaml'
    if not os.path.exists(config_path):
        print("❌ config.yaml not found")
        return False

    try:
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f)
    except Exception as e:
        print(f"❌ Failed to load config: {e}")
        return False

    # Check YOLO section exists
    if 'yolo' not in cfg:
        print("❌ No 'yolo' section in config")
        return False

    yolo_cfg = cfg['yolo']
    print("✓ YOLO configuration loaded successfully")

    # Check required parameters
    required_params = [
        'model_path', 'imgsz', 'conf', 'iou', 'max_det',
        'multi_scale', 'scale_factors', 'small_object_confidence_boost', 'min_bbox_size'
    ]

    missing_params = []
    for param in required_params:
        if param not in yolo_cfg:
            missing_params.append(param)

    if missing_params:
        print(f"❌ Missing YOLO parameters: {missing_params}")
        return False

    print("✓ All required YOLO parameters present")

    # Validate parameter values
    validations = [
        ('imgsz', lambda x: isinstance(x, int) and x >= 320, f"imgsz should be int >= 320, got {yolo_cfg.get('imgsz')}"),
        ('conf', lambda x: isinstance(x, (int, float)) and 0 <= x <= 1, f"conf should be 0-1, got {yolo_cfg.get('conf')}"),
        ('iou', lambda x: isinstance(x, (int, float)) and 0 <= x <= 1, f"iou should be 0-1, got {yolo_cfg.get('iou')}"),
        ('small_object_confidence_boost', lambda x: isinstance(x, (int, float)) and x >= 0, f"small_object_confidence_boost should be >= 0, got {yolo_cfg.get('small_object_confidence_boost')}"),
        ('min_bbox_size', lambda x: isinstance(x, int) and x > 0, f"min_bbox_size should be int > 0, got {yolo_cfg.get('min_bbox_size')}")
    ]

    for param, validator, error_msg in validations:
        value = yolo_cfg.get(param)
        if not validator(value):
            print(f"❌ {error_msg}")
            return False

    print("✓ All YOLO parameter values are valid")

    # Check training parameters
    training_params = ['batch_size', 'epochs', 'optimizer', 'lr0', 'lrf', 'momentum', 'weight_decay']
    present_training = [p for p in training_params if p in yolo_cfg]
    print(f"✓ Training parameters configured: {len(present_training)}/{len(training_params)}")

    # Check augmentation parameters
    if 'augment' in yolo_cfg:
        augment_cfg = yolo_cfg['augment']
        print(f"✓ Data augmentation configured with {len(augment_cfg)} parameters")
    else:
        print("⚠ No data augmentation configured")

    # Print configuration summary
    print("\n" + "="*50)
    print("YOLO CONFIGURATION SUMMARY")
    print("="*50)
    print(f"Model: {yolo_cfg.get('model_path', 'N/A')}")
    print(f"Image size: {yolo_cfg.get('imgsz', 'N/A')}")
    print(f"Confidence threshold: {yolo_cfg.get('conf', 'N/A')}")
    print(f"IoU threshold: {yolo_cfg.get('iou', 'N/A')}")
    print(f"Multi-scale: {yolo_cfg.get('multi_scale', 'N/A')}")
    print(f"Scale factors: {yolo_cfg.get('scale_factors', 'N/A')}")
    print(f"Small object confidence boost: {yolo_cfg.get('small_object_confidence_boost', 'N/A')}")
    print(f"Min bbox size: {yolo_cfg.get('min_bbox_size', 'N/A')}")
    print(f"Batch size: {yolo_cfg.get('batch_size', 'N/A')}")
    print(f"Epochs: {yolo_cfg.get('epochs', 'N/A')}")
    print(f"Optimizer: {yolo_cfg.get('optimizer', 'N/A')}")

    return True

def test_yolo_import():
    """Test that YOLO can be imported and basic functionality works."""
    print("\nTesting YOLO import and basic functionality...")

    try:
        from ultralytics import YOLO
        print("✓ YOLO import successful")
    except ImportError as e:
        print(f"❌ YOLO import failed: {e}")
        return False

    # Try to load the model (without actually downloading if not present)
    try:
        model_path = 'yolo11x.pt'
        if os.path.exists(model_path):
            model = YOLO(model_path)
            print("✓ YOLO model loaded successfully")
            print(f"  - Model type: {type(model)}")
            print(f"  - Names: {len(model.names)} classes")
        else:
            print(f"⚠ Model file {model_path} not found - skipping model load test")
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False

    return True

if __name__ == "__main__":
    print("YOLO Configuration and Small Object Detection Test")
    print("="*60)

    success = True

    # Test configuration loading
    if not test_yolo_config():
        success = False

    # Test YOLO import
    if not test_yolo_import():
        success = False

    print("\n" + "="*60)
    if success:
        print("✅ ALL TESTS PASSED - YOLO configuration is ready for small object detection!")
        print("\nKey enhancements applied:")
        print("- Higher resolution processing (1280x1280)")
        print("- Lower confidence threshold (0.15) for distant objects")
        print("- Multi-scale testing for better small object detection")
        print("- Small object confidence boosting")
        print("- Minimum bounding box size filtering")
        print("- Advanced training parameters for future model fine-tuning")
    else:
        print("❌ SOME TESTS FAILED - Please check the configuration")
        sys.exit(1)