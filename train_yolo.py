from ultralytics import YOLO
import os

def main():
    # Initialize YOLO model
    model = YOLO('yolov8x.pt')  # Use YOLOv8 extra-large pretrained weights
    
    # Training configuration for PASCAL VOC 2012 dataset (20 classes)
    config = {
        'data': 'voc2012.yaml',           # PASCAL VOC 2012 (20 classes)
        'epochs': 100,                    # Number of epochs
        'epochs': 10,                     # Number of epochs
        'imgsz': 640,                     # Image size for YOLOv8
        'batch': 8,                       # Reduced batch size to avoid CUDA OOM
        'device': 0,                      # Use GPU 0
        'workers': 4,                     # Reduced workers to avoid multiprocessing issues
        'patience': 50,                   # Early stopping patience
        'save': True,                     # Save checkpoints
        'save_period': 10,                # Save every N epochs
        'cache': False,                   # Disable caching to avoid memory issues
        'lr0': 0.01,                      # Initial learning rate
        'lrf': 0.01,                      # Final learning rate
        'momentum': 0.937,                # SGD momentum/Adam beta1
        'weight_decay': 0.0005,           # Optimizer weight decay
        'warmup_epochs': 3.0,             # Warmup epochs
        'warmup_momentum': 0.8,           # Warmup initial momentum
        'warmup_bias_lr': 0.1,            # Warmup initial bias lr
        'box': 7.5,                       # Box loss gain
        'cls': 0.5,                       # Class loss gain
        'dfl': 1.5,                       # DFL loss gain
        'label_smoothing': 0.0,           # Label smoothing epsilon
        'val': True,                      # Validate during training
        'plots': True,                    # Save plots
        'amp': True,                      # Automatic Mixed Precision (AMP) training
        'fraction': 1.0,                  # Use full dataset
        'profile': False,                 # Profile ONNX and TensorRT speeds during training
    }
    
    print("Starting YOLO v8X training on PASCAL VOC 2012 dataset (20 classes)...")
    print(f"Dataset config: {config['data']}")
    print(f"Training for {config['epochs']} epochs")
    print(f"Image size: {config['imgsz']}")
    print(f"Batch size: {config['batch']}")
    print(f"Device: GPU {config['device']}")
    print(f"Workers: {config['workers']}")
    print("\nNote: Using PASCAL VOC 2012 dataset for training")
    print("Dataset path: D:/MINI Project Phase 1/Object Detection DL/Object DL DATASETS/SO - YOLO/PASCAL VOC 2012 DATASET")
    print("\nThe dataset contains 20 classes as defined in voc2012.yaml")
    print("GPU: NVIDIA GeForce RTX 4080 SUPER (16GB VRAM)")
    print("Optimized for high-performance training!")
    
    # Start training
    try:
        results = model.train(**config)
        
        print("\nTraining completed successfully!")
        print(f"Best model saved at: {results.save_dir}")
        
        # Validate the trained model
        print("\nRunning validation...")
        val_results = model.val()
        
        # Print validation metrics
        print(f"\nValidation Results:")
        print(f"mAP50: {val_results.box.map50:.4f}")
        print(f"mAP50-95: {val_results.box.map:.4f}")
        print(f"Precision: {val_results.box.mp:.4f}")
        print(f"Recall: {val_results.box.mr:.4f}")
        
    except Exception as e:
        print(f"Training failed with error: {e}")
        return False
    
    return True

if __name__ == "__main__":
    main()
