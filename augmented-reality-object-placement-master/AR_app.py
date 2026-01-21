from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from typing import Optional
import tempfile
import os
from PIL import Image
import numpy as np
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
import uuid

app = FastAPI(
    title="AR Object Placement API",
    description="API for object detection and segmentation pipeline using YOLO, MaskFormer and DETR (Offline Version)",
    version="1.0.0"
)

# Global variable to store loaded models
MODELS = {}

@app.on_event("startup")
async def load_models():
    """Load models at startup in offline mode"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    try:
        print("Loading YOLOv8 (offline)...")
        yolo_path = "yolov8n.pt"  # Local path
        MODELS['yolo'] = YOLO(yolo_path).to(device)
        print("YOLOv8 loaded successfully from local file")
    except Exception as e:
        print(f"Error loading YOLO: {str(e)}")
        raise

    try:
        print("Loading MaskFormer (offline)...")
        maskformer_path = "./maskformer-swin-base-coco"  # Local directory
        MODELS['mask_model'] = MaskFormerForInstanceSegmentation.from_pretrained(
            maskformer_path,
            local_files_only=True  # Critical for offline
        ).to(device)
        MODELS['mask_processor'] = MaskFormerImageProcessor.from_pretrained(
            maskformer_path,
            local_files_only=True
        )
        print("MaskFormer loaded successfully from local files")
    except Exception as e:
        print(f"Error loading MaskFormer: {str(e)}")
        raise

    try:
        print("Loading DETR (offline)...")
        detr_path = "./detr-resnet-50"  # Local directory
        MODELS['detr_model'] = DetrForObjectDetection.from_pretrained(
            detr_path,
            local_files_only=True  # Critical for offline
        ).to(device)
        MODELS['detr_processor'] = DetrImageProcessor.from_pretrained(
            detr_path,
            local_files_only=True
        )
        print("DETR loaded successfully from local files")
    except Exception as e:
        print(f"Error loading DETR: {str(e)}")
        raise

async def process_image_file(file: UploadFile):
    """Save uploaded file to temp location"""
    try:
        suffix = os.path.splitext(file.filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            return tmp.name
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File processing error: {str(e)}")

def process_image(image_path: str) -> str:
    """Process image through the pipeline"""
    try:
        image = Image.open(image_path).convert("RGB")
        img_np = np.array(image)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image loading error: {str(e)}")

    # Stage 1: YOLO Detection
    try:
        yolo_results = MODELS['yolo'](img_np, imgsz=640, conf=0.5)[0]
        
        if len(yolo_results.boxes) == 0:
            raise HTTPException(status_code=404, detail="No objects detected by YOLO")
            
        boxes = yolo_results.boxes.xyxy.cpu().numpy()
        confidences = yolo_results.boxes.conf.cpu().numpy()
        class_ids = yolo_results.boxes.cls.cpu().numpy().astype(int)
        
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
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"YOLO detection failed: {str(e)}")

    # Stage 2: MaskFormer Segmentation
    mask_results = []
    try:
        for i, det in enumerate(yolo_detections):
            x1, y1, x2, y2 = det['box']
            cropped_img = img_np[y1:y2, x1:x2]
            
            if cropped_img.size == 0:
                continue
                
            seg_image = Image.fromarray(cropped_img).convert("RGB")
            seg_inputs = MODELS['mask_processor'](images=seg_image, return_tensors="pt").to(MODELS['mask_model'].device)
            
            with torch.no_grad():
                seg_outputs = MODELS['mask_model'](**seg_inputs)
            
            if hasattr(seg_outputs, 'class_queries_logits') and hasattr(seg_outputs, 'mask_queries_logits'):
                segmentation = MODELS['mask_processor'].post_process_segmentation(
                    seg_outputs, target_size=seg_image.size[::-1]
                )[0].argmax(dim=0).cpu().numpy()
                
                mask_results.append({
                    'segmentation': segmentation,
                    'crop_coords': (x1, y1, x2, y2),
                    'original_size': seg_image.size
                })
    except Exception as e:
        print(f"MaskFormer segmentation failed: {str(e)}")

    # Stage 3: DETR Refinement
    try:
        detr_inputs = MODELS['detr_processor'](images=image, return_tensors="pt").to(MODELS['detr_model'].device)
        
        with torch.no_grad():
            detr_outputs = MODELS['detr_model'](**detr_inputs)

        target_sizes = torch.tensor([image.size[::-1]]).to(MODELS['detr_model'].device)
        detr_results = MODELS['detr_processor'].post_process_object_detection(
            detr_outputs, target_sizes=target_sizes, threshold=0.5)[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DETR detection failed: {str(e)}")

    # Generate output image
    return generate_visualization(image, yolo_detections, mask_results, detr_results)

def generate_visualization(image, yolo_detections, mask_results, detr_results) -> str:
    """Generate visualization and return path to saved image"""
    plt.figure(figsize=(16, 10))
    ax = plt.gca()
    ax.imshow(image)
    
    # Colormap for segmentation masks
    cmap = ListedColormap(np.random.rand(256, 3))
    
    # Draw YOLO Detections
    for det in yolo_detections:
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
    
    # Draw MaskFormer Segmentations
    for mask in mask_results:
        x1, y1, x2, y2 = mask['crop_coords']
        seg_mask = mask['segmentation']
        
        overlay = np.zeros((image.size[1], image.size[0], 4))
        h, w = seg_mask.shape
        overlay[y1:y1+h, x1:x1+w, :3] = cmap(seg_mask % 256)
        overlay[y1:y1+h, x1:x1+w, 3] = (seg_mask > 0) * 0.3
        
        ax.imshow(overlay, interpolation='nearest')
    
    # Draw DETR Refinements
    if detr_results:
        scores = detr_results['scores'].cpu().numpy()
        sorted_indices = np.argsort(scores)[::-1][:5]
        
        for i, idx in enumerate(sorted_indices):
            score = detr_results['scores'][idx].item()
            label = detr_results['labels'][idx].item()
            box = detr_results['boxes'][idx].cpu().numpy()
            
            xmin, ymin, xmax, ymax = box
            rect = patches.Rectangle(
                (xmin, ymin), xmax - xmin, ymax - ymin,
                fill=False, color='red', linewidth=2
            )
            ax.add_patch(rect)
            
            ax.text(
                xmin, ymin - 25 - (i * 20),
                f"DETR: {MODELS['detr_model'].config.id2label[label]} ({score:.2f})",
                fontsize=10, bbox=dict(facecolor='red', alpha=0.5)
            )

    plt.axis("off")
    plt.title("AR Object Placement Results", pad=20, fontsize=14)
    plt.tight_layout()
    
    # Save to output directory
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"result_{uuid.uuid4().hex}.png")
    plt.savefig(output_path, bbox_inches='tight', dpi=100)
    plt.close()
    
    return output_path

@app.post("/process-image/", response_class=FileResponse)
async def process_image_endpoint(file: UploadFile = File(...)):
    """
    Process an image through the AR object placement pipeline.
    
    Parameters:
    - file: Upload image file (JPEG/PNG)
    
    Returns:
    - Processed image with detections and segmentations
    """
    try:
        # Save uploaded file
        temp_path = await process_image_file(file)
        
        # Process image
        output_path = process_image(temp_path)
        
        # Clean up
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        return FileResponse(output_path, media_type="image/png")
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "models_loaded": bool(MODELS)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)