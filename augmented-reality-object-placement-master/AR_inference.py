import cv2
import numpy as np
from PIL import Image
import torch
from transformers import (
    MaskFormerForInstanceSegmentation,
    MaskFormerImageProcessor,
    DetrForObjectDetection,
    DetrImageProcessor
)
from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
import matplotlib.cm as cm
from typing import Dict, Tuple, Optional

def load_models() -> Optional[Dict]:
    """Load all required models OFFLINE with local files"""
    models = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # --- YOLOv8 (Ultralytics) ---
    try:
        print("Loading YOLOv8 (offline)...")
        yolo_path = r"C:\Users\suche\OneDrive\Desktop\Augmented Reality Object Placement\yolov8\yolov8n.pt"
        models['yolo'] = YOLO(yolo_path).to(device)
        print("YOLOv8 loaded successfully (offline)")
    except Exception as e:
        print(f"Error loading YOLO: {str(e)}")
        return None

    # --- MaskFormer (Hugging Face) ---
    try:
        print("Loading MaskFormer (offline)...")
        maskformer_path = r"C:\Users\suche\OneDrive\Desktop\Augmented Reality Object Placement\maskformer-swin-base-coco"
        models['mask_model'] = MaskFormerForInstanceSegmentation.from_pretrained(
            maskformer_path,
            local_files_only=True  # Critical for offline
        ).to(device)
        models['mask_processor'] = MaskFormerImageProcessor.from_pretrained(
            maskformer_path,
            local_files_only=True
        )
        print("MaskFormer loaded successfully (offline)")
    except Exception as e:
        print(f"Error loading MaskFormer: {str(e)}")
        return None

    # --- DETR (Hugging Face) ---
    try:
        print("Loading DETR (offline)...")
        detr_path = r"C:\Users\suche\OneDrive\Desktop\Augmented Reality Object Placement\detr-resnet-50"
        models['detr_model'] = DetrForObjectDetection.from_pretrained(
            detr_path,
            local_files_only=True  # Critical for offline
        ).to(device)
        models['detr_processor'] = DetrImageProcessor.from_pretrained(
            detr_path,
            local_files_only=True
        )
        print("DETR loaded successfully (offline)")
    except Exception as e:
        print(f"Error loading DETR: {str(e)}")
        return None

    return models

def process_image(image_path: str, models: Dict) -> Optional[Dict]:
    """Process image through the pipeline with enhanced processing"""
    try:
        image = Image.open(image_path).convert("RGB")
        img_np = np.array(image)
        print(f"Image loaded: {image.size[0]}x{image.size[1]}")
    except Exception as e:
        print(f"Error loading image: {str(e)}")
        return None

    # -------- Stage 1: YOLO Detection --------
    try:
        print("\nRunning YOLO detection...")
        yolo_results = models['yolo'](img_np, imgsz=640, conf=0.5)[0]
        
        if len(yolo_results.boxes) == 0:
            print("No objects detected by YOLO")
            return None
            
        # Get top 3 detections by confidence
        boxes = yolo_results.boxes.xyxy.cpu().numpy()
        confidences = yolo_results.boxes.conf.cpu().numpy()
        class_ids = yolo_results.boxes.cls.cpu().numpy().astype(int)
        
        # Sort by confidence (descending)
        sorted_indices = np.argsort(confidences)[::-1][:3]
        yolo_detections = []
        
        for idx in sorted_indices:
            x1, y1, x2, y2 = map(int, boxes[idx])
            yolo_detections.append({
                'box': (x1, y1, x2, y2),
                'confidence': confidences[idx],
                'class_id': class_ids[idx],
                'class_name': yolo_results.names[class_ids[idx]]
            })
            
        print(f"YOLO detected {len(yolo_detections)} objects")
        
    except Exception as e:
        print(f"YOLO detection failed: {str(e)}")
        return None

    # -------- Stage 2: MaskFormer Segmentation --------
    mask_results = []
    try:
        print("\nRunning MaskFormer segmentation...")
        for i, det in enumerate(yolo_detections):
            x1, y1, x2, y2 = det['box']
            cropped_img = img_np[y1:y2, x1:x2]
            
            if cropped_img.size == 0:
                print(f"Skipping empty crop for detection {i}")
                continue
                
            seg_image = Image.fromarray(cropped_img).convert("RGB")
            seg_inputs = models['mask_processor'](images=seg_image, return_tensors="pt").to(models['mask_model'].device)
            
            with torch.no_grad():
                seg_outputs = models['mask_model'](**seg_inputs)
            
            if hasattr(seg_outputs, 'class_queries_logits') and hasattr(seg_outputs, 'mask_queries_logits'):
                # Get segmentation mask
                segmentation = models['mask_processor'].post_process_segmentation(
                    seg_outputs, target_size=seg_image.size[::-1]
                )[0].argmax(dim=0).cpu().numpy()
                
                # Get class predictions
                class_logits = seg_outputs.class_queries_logits.softmax(dim=-1)[0]
                class_preds = class_logits.argmax(dim=-1).cpu().numpy()
                
                mask_results.append({
                    'segmentation': segmentation,
                    'class_preds': class_preds,
                    'crop_coords': (x1, y1, x2, y2),
                    'original_size': seg_image.size
                })
                print(f"Segmentation completed for object {i}")
                
    except Exception as e:
        print(f"MaskFormer segmentation failed: {str(e)}")

    # -------- Stage 3: DETR Refinement --------
    try:
        print("\nRunning DETR refinement...")
        detr_inputs = models['detr_processor'](images=image, return_tensors="pt").to(models['detr_model'].device)
        
        with torch.no_grad():
            detr_outputs = models['detr_model'](**detr_inputs)

        target_sizes = torch.tensor([image.size[::-1]]).to(models['detr_model'].device)
        detr_results = models['detr_processor'].post_process_object_detection(
            detr_outputs, target_sizes=target_sizes, threshold=0.5)[0]
            
        print(f"DETR found {len(detr_results['scores'])} objects")
        
    except Exception as e:
        print(f"DETR detection failed: {str(e)}")
        return None

    return {
        'image': image,
        'yolo_detections': yolo_detections,
        'mask_results': mask_results,
        'detr_results': detr_results
    }

def visualize_results(results: Dict, output_path: str = "ar_combined_output.png"):
    """Enhanced visualization with segmentation masks and better layout"""
    if not results:
        return
        
    plt.figure(figsize=(16, 10))
    ax = plt.gca()
    
    # Display original image
    ax.imshow(results['image'])
    
    # Create colormap for segmentation masks
    cmap = ListedColormap(np.random.rand(256, 3))
    
    # -------- Draw YOLO Detections --------
    for det in results['yolo_detections']:
        x1, y1, x2, y2 = det['box']
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            fill=False, color='blue', linewidth=2, linestyle='--'
        )
        ax.add_patch(rect)
        ax.text(
            x1, y1 - 10, 
            f"YOLO: {det['class_name']} ({det['confidence']:.2f})",
            fontsize=10, bbox=dict(facecolor='blue', alpha=0.5)
        )
    
    # -------- Draw MaskFormer Segmentations --------
    for mask in results.get('mask_results', []):
        x1, y1, x2, y2 = mask['crop_coords']
        seg_mask = mask['segmentation']
        
        # Create semi-transparent overlay
        overlay = np.zeros((results['image'].size[1], results['image'].size[0], 4))
        h, w = seg_mask.shape
        overlay[y1:y1+h, x1:x1+w, :3] = cmap(seg_mask % 256)
        overlay[y1:y1+h, x1:x1+w, 3] = (seg_mask > 0) * 0.3  # Alpha channel
        
        ax.imshow(overlay, interpolation='nearest')
    
    # -------- Draw DETR Refinements --------
    if results.get('detr_results'):
        # Sort by score and keep top 5
        scores = results['detr_results']['scores'].cpu().numpy()
        sorted_indices = np.argsort(scores)[::-1][:5]
        
        for i, idx in enumerate(sorted_indices):
            score = results['detr_results']['scores'][idx].item()
            label = results['detr_results']['labels'][idx].item()
            box = results['detr_results']['boxes'][idx].cpu().numpy()
            
            xmin, ymin, xmax, ymax = box
            rect = patches.Rectangle(
                (xmin, ymin), xmax - xmin, ymax - ymin,
                fill=False, color='red', linewidth=2
            )
            ax.add_patch(rect)
            
            # Place label with offset to avoid overlap
            ax.text(
                xmin, ymin - 25 - (i * 20),
                f"DETR: {models['detr_model'].config.id2label[label]} ({score:.2f})",
                fontsize=10, bbox=dict(facecolor='red', alpha=0.5)
            )
    
    plt.axis("off")
    plt.title("Enhanced AR Object Placement Pipeline Results", pad=20, fontsize=14)
    plt.tight_layout()
    
    # Save with metadata
    plt.savefig(
        output_path,
        bbox_inches='tight',
        dpi=300,
        metadata={
            'Software': 'Enhanced AR Pipeline', 
            'Models': 'YOLOv8 + MaskFormer + DETR',
            'Author': 'Your Name'
        }
    )
    print(f"\nResults saved to {output_path}")
    plt.show()

if __name__ == "__main__":
    # Load all models
    print("Initializing models...")
    models = load_models()
    if not models:
        exit("Failed to load one or more models")
    
    # Process image
    image_path = r"C:\Users\suche\OneDrive\Desktop\Augmented Reality Object Placement\gg.jpg"
    print(f"\nProcessing image: {image_path}")
    results = process_image(image_path, models)
    
    # Visualize results
    if results:
        print("\nGenerating visualization...")
        visualize_results(results)