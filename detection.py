import os
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights
from ultralytics import YOLO
from PIL import Image, ImageEnhance, ImageDraw, ImageFont
import numpy as np
import cv2

# Suppress PyTorch semaphore leak on macOS: use single-threaded DataLoader
torch.set_num_threads(1)

class ImageEnhancer:
    @staticmethod
    def enhance(img_path, contrast=1.2, sharpness=1.2):
        img = Image.open(img_path).convert('RGB')
        # Enhance Contrast
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(contrast)
        # Enhance Sharpness
        enhancer = ImageEnhance.Sharpness(img)
        img = enhancer.enhance(sharpness)
        return img

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_heatmap(self, input_tensor, class_idx=None):
        self.model.zero_grad()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = torch.argmax(output)
            
        output[0, class_idx].backward()
        
        gradients = self.gradients.data.cpu().numpy()[0]
        activations = self.activations.data.cpu().numpy()[0]
        
        weights = np.mean(gradients, axis=(1, 2))
        heatmap = np.zeros(activations.shape[1:], dtype=np.float32)
        
        for i, w in enumerate(weights):
            heatmap += w * activations[i]
            
        heatmap = np.maximum(heatmap, 0)
        if np.max(heatmap) > 0:
            heatmap /= np.max(heatmap)
            
        return heatmap

class WildlifeDetector:
    def __init__(self, yolo_model_name='yolov8n.pt'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        
        # 1. Initialize YOLOv8 for Object Detection
        # Ultralytics will download the model to the current directory on the first run if not present
        self.yolo = YOLO(yolo_model_name)
        # workers=0 ensures no subprocess DataLoader workers → no semaphore leaks
        self.yolo.overrides['workers'] = 0
        
        # Define relevant animal classes in COCO dataset for YOLO (0-indexed)
        # 14: bird, 15: cat, 16: dog, 17: horse, 18: sheep, 19: cow, 20: elephant, 21: bear, 22: zebra, 23: giraffe
        self.yolo_animal_classes = [14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
        
        # 2. Initialize ResNet50 for Fine-grained Classification
        weights = ResNet50_Weights.DEFAULT
        self.resnet = models.resnet50(weights=weights).to(self.device)
        self.resnet.eval()
        self.categories = weights.meta["categories"]
        self.preprocess = weights.transforms()
        
        # Initialize Grad-CAM on the last convolutional layer of ResNet50
        self.grad_cam = GradCAM(self.resnet, self.resnet.layer4[-1])

    def _get_category(self, label):
        label = label.lower()
        birds = ['bird', 'eagle', 'owl', 'macaw', 'penguin', 'swan', 'duck', 'woodpecker', 'robin', 'finch', 'pelican', 'flamingo']
        insects = ['butterfly', 'moth', 'bee', 'ant', 'beetle', 'fly', 'spider', 'mantis', 'grasshopper', 'dragonfly']
        if any(b in label for b in birds): return 'Bird'
        if any(i in label for i in insects): return 'Insect'
        return 'Animal'

    def detect(self, img_path, output_dir, filename_prefix, enhance_img=False):
        """
        Runs YOLOv8 bounding box detection + ResNet50 classification + Grad-CAM
        Returns: main prediction, top 5 predictions, paths to generated images.
        """
        # Enhance if requested
        if enhance_img:
            img = ImageEnhancer.enhance(img_path)
            # Save a temporary enhanced image to run YOLO on
            enhanced_path = os.path.join(output_dir, f"enhanced_{filename_prefix}")
            img.save(enhanced_path)
            eval_path = enhanced_path
        else:
            img = Image.open(img_path).convert('RGB')
            eval_path = img_path
            
        # 1. YOLOv8 Detection (workers=0 → no subprocess DataLoader → no semaphore leaks)
        results = self.yolo(eval_path, classes=self.yolo_animal_classes, verbose=False, workers=0)
        boxes = results[0].boxes
        
        detected_objects = []
        img_draw = img.copy()
        draw = ImageDraw.Draw(img_draw)
        
        main_crop = None
        
        if len(boxes) > 0:
            # Sort boxes by confidence, pick the most confident one for primary analysis
            boxes_sorted = sorted(boxes, key=lambda x: x.conf[0].item(), reverse=True)
            for box in boxes_sorted:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = box.conf[0].item()
                
                # Crop for ResNet
                crop = img.crop((x1, y1, x2, y2))
                if main_crop is None:
                    main_crop = crop
                
                # Draw Box
                draw.rectangle([x1, y1, x2, y2], outline=(46, 204, 113), width=4)
                # We will draw the label after classification
                
                detected_objects.append({
                    'bbox': (x1, y1, x2, y2),
                    'yolo_conf': conf
                })
        else:
            # Fallback to full image if YOLO finds nothing
            main_crop = img

        # 2. ResNet50 Fine-grained Classification on the main crop
        input_tensor = self.preprocess(main_crop).unsqueeze(0).to(self.device)
        
        # We need gradients for Grad-CAM
        input_tensor.requires_grad = True
        
        with torch.enable_grad():
            output = self.resnet(input_tensor)
            probabilities = F.softmax(output, dim=1)[0]
            
            # Top 5
            top5_prob, top5_catid = torch.topk(probabilities, 5)
            
            top5_results = []
            for i in range(top5_prob.size(0)):
                cat = self.categories[top5_catid[i]]
                prob = top5_prob[i].item() * 100
                top5_results.append({'label': cat.replace('_', ' ').title(), 'probability': prob})
                
            main_label = top5_results[0]['label']
            main_conf = top5_results[0]['probability'] / 100.0
            
            # 3. Generate Grad-CAM Heatmap
            heatmap = self.grad_cam.generate_heatmap(input_tensor, class_idx=top5_catid[0])
            
            # Resize heatmap to match original crop
            heatmap_resized = cv2.resize(heatmap, (main_crop.width, main_crop.height))
            # Convert to colormap
            heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
            heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
            
            # Overlay heatmap onto crop
            crop_np = np.array(main_crop)
            overlay = cv2.addWeighted(crop_np, 0.6, heatmap_color, 0.4, 0)
            overlay_img = Image.fromarray(overlay)
            
            # Save heatmap
            heatmap_filename = f"heatmap_{filename_prefix}"
            heatmap_path = os.path.join(output_dir, heatmap_filename)
            overlay_img.save(heatmap_path)

        # Draw label on the processed image
        if len(detected_objects) > 0:
            x1, y1, x2, y2 = detected_objects[0]['bbox']
            label_text = f"{main_label} ({main_conf*100:.1f}%)"
            
            # Try to load a font, otherwise use default
            try:
                font = ImageFont.truetype("arial.ttf", 20)
            except:
                font = ImageFont.load_default()
                
            # Use textbbox instead of deprecated textsize
            bbox = draw.textbbox((0, 0), label_text, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            draw.rectangle([x1, y1-th-4, x1+tw+4, y1], fill=(46, 204, 113))
            draw.text((x1+2, y1-th-2), label_text, fill=(255, 255, 255), font=font)

        # Save Processed Image
        processed_filename = f"processed_{filename_prefix}"
        processed_path = os.path.join(output_dir, processed_filename)
        img_draw.save(processed_path)
        
        return {
            'main_label': main_label,
            'category': self._get_category(main_label),
            'confidence': main_conf,
            'top5': top5_results,
            'processed_image': processed_filename,
            'heatmap_image': heatmap_filename
        }
