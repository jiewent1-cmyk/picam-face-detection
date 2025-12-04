import sys
import os
# Ensure virtual environment packages take priority over system packages, while preserving system package paths
# Support both conda and venv environments

# First ensure system package paths exist (for system packages like picamera2)
system_packages = [
    '/usr/lib/python3/dist-packages',
    '/usr/local/lib/python3.11/dist-packages',
    '/usr/lib/python3.11/dist-packages'
]
for pkg_path in system_packages:
    if os.path.exists(pkg_path) and pkg_path not in sys.path:
        sys.path.append(pkg_path)

# Then adjust virtual environment package priority
conda_env_path = os.environ.get('CONDA_PREFIX')
if conda_env_path:
    conda_site_packages = os.path.join(conda_env_path, 'lib', 'python3.11', 'site-packages')
    if os.path.exists(conda_site_packages):
        # Put conda environment's site-packages at the front to ensure priority
        if conda_site_packages in sys.path:
            sys.path.remove(conda_site_packages)
        sys.path.insert(0, conda_site_packages)
else:
    venv_site_packages = os.path.join(os.path.dirname(__file__), '.venv', 'lib', 'python3.11', 'site-packages')
    if os.path.exists(venv_site_packages):
        # Put venv environment's site-packages at the front to ensure priority
        if venv_site_packages in sys.path:
            sys.path.remove(venv_site_packages)
        sys.path.insert(0, venv_site_packages)

import cv2
import numpy as np
from picamera2 import Picamera2
import onnxruntime as ort
import time

# Configure OpenCV to use system default backend to avoid Qt plugin issues
import os
if 'DISPLAY' not in os.environ:
    os.environ['DISPLAY'] = ':0'
# Force OpenCV to use GTK backend (more stable on Raspberry Pi)
os.environ['QT_QPA_PLATFORM'] = 'xcb'
cv2.setUseOpenVX(False)

# starts the picam2 camera object and returns it
def initiateCamera():
    camera = Picamera2()
    # set small resolution so we can process faces faster
    # also set format to BGR from the start so we don't have
    # to convert the image ourselves
    cameraConfig = camera.create_video_configuration(
        main={"size": (640,480),
              "format": "BGR888"}
    )
    camera.configure(cameraConfig)
    camera.start()
    return camera


# number has to be in range [0, 15]
def getCatHead(catHeadsImg, number):
    height = 997
    width = 1000
    y = [0, int(height/4-60), int(height/2-60), int(3*height/4-80), int(height-80)]
    x = [0, int(width/4), int(width/2), int(3*width/4), int(width)]
    i = number // 4
    j = number % 4
    smallerImg = catHeadsImg[y[j+0]:y[j+1],x[i+0]:x[i+1],:]
    return smallerImg

# returns a list where pixels that are background are marked as 0 (0x0)
# and foreground pixels are marked as 255 (0xFF)
def createMask(catHeadImg):
    # first convert the image to grayscale for easier processing
    greyCatHeadImg = cv2.cvtColor(catHeadImg, cv2.COLOR_BGR2GRAY)

    # now set up the thresholds for what colors we consider background
    _, threshold = cv2.threshold(greyCatHeadImg, 240, 255, cv2.THRESH_BINARY_INV)

    # now detect contours (shapes)
    # this will be used to find the shape of the cat's face
    # solves the problem of the white inside cat's face being selected for removal as well
    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # the largest contour in the image will be the cat's face
    catHeadContour = max(contours, key=cv2.contourArea)

    # create a mask with the same height and width as the image
    mask = np.zeros_like(greyCatHeadImg)

    # fill the elements in the mask that correspond with the foreground area of the image with white pixels (0xFF)
    cv2.drawContours(mask, [catHeadContour], -1, 255, thickness=cv2.FILLED)

    return mask

class PerformanceMonitor:
    """Performance monitor for tracking and displaying inference performance"""
    def __init__(self, window_size=30, log_file=None):
        self.window_size = window_size
        self.inference_times = []
        self.total_times = []
        self.frame_count = 0  # Inference frame count
        self.all_frame_count = 0  # All frame count (including skipped frames)
        self.all_frame_times = []  # Processing times for all frames (for calculating real FPS)
        self.start_time = time.time()
        self.last_fps_update_time = time.time()
        self.last_fps_frame_count = 0
        self.current_fps = 0.0
        self.log_file = log_file
        self.log_interval = 60  # Log every 60 seconds
        self.last_log_time = time.time()
        self.detection_counts = []  # Record number of faces detected per frame
        self.frame_logs = []  # Store detailed frame logs
        
    def update(self, inference_time, total_time):
        """Update performance data (inference frames)"""
        self.inference_times.append(inference_time)
        self.total_times.append(total_time)
        self.frame_count += 1
        
        # Maintain window size
        if len(self.inference_times) > self.window_size:
            self.inference_times.pop(0)
            self.total_times.pop(0)
    
    def update_frame_time_only(self, total_time):
        """Update skipped frame time (for calculating real FPS)"""
        self.all_frame_times.append(total_time)
        # Maintain window size
        if len(self.all_frame_times) > self.window_size * 2:  # Allow more frames
            self.all_frame_times.pop(0)
    
    def update_all_frames(self):
        """Update all frame count and FPS (called every frame)"""
        self.all_frame_count += 1
        
        # Update FPS every 5 frames (based on actual elapsed time)
        if self.all_frame_count % 5 == 0 or self.all_frame_count <= 10:
            current_time = time.time()
            elapsed = current_time - self.last_fps_update_time
            
            if elapsed > 0.1:  # Update only after at least 0.1 seconds to avoid division by zero and noise
                frames_processed = self.all_frame_count - self.last_fps_frame_count
                self.current_fps = frames_processed / elapsed
                self.last_fps_update_time = current_time
                self.last_fps_frame_count = self.all_frame_count
            elif self.all_frame_count <= 5:
                # Use fast estimation based on average time for first few frames
                if len(self.all_frame_times) > 0:
                    avg_time = np.mean(self.all_frame_times)
                    self.current_fps = 1.0 / avg_time if avg_time > 0.001 else 0.0
    
    def get_stats(self):
        """Get performance statistics"""
        if len(self.inference_times) == 0:
            return {
                'fps': 0.0,
                'avg_inference_ms': 0.0,
                'avg_total_ms': 0.0,
                'min_inference_ms': 0.0,
                'max_inference_ms': 0.0
            }
        
        avg_inference = np.mean(self.inference_times) * 1000  # Convert to milliseconds
        avg_total_ms = np.mean(self.total_times) * 1000  # Convert to milliseconds
        avg_total_seconds = np.mean(self.total_times)  # Keep as seconds
        min_inference = np.min(self.inference_times) * 1000
        max_inference = np.max(self.inference_times) * 1000
        
        # Use FPS based on actual time (more accurate) or FPS based on average time (as fallback)
        if self.current_fps > 0:
            fps = self.current_fps
        else:
            # Fallback: calculate based on average frame time
            fps = 1.0 / avg_total_seconds if avg_total_seconds > 0.001 else 0.0
        
        return {
            'fps': fps,
            'avg_inference_ms': avg_inference,
            'avg_total_ms': avg_total_ms,
            'min_inference_ms': min_inference,
            'max_inference_ms': max_inference
        }
    
    def get_elapsed_time(self):
        """Get total program runtime (seconds)"""
        return time.time() - self.start_time
    
    def log_frame(self, detections_count, timing_info):
        """Log detailed information for a single frame"""
        current_time = time.time()
        frame_log = {
            'frame': self.frame_count,
            'timestamp': current_time - self.start_time,
            'detections': detections_count,
            'inference_time_ms': timing_info['inference_time'] * 1000,
            'preprocess_time_ms': timing_info['preprocess_time'] * 1000,
            'postprocess_time_ms': timing_info['postprocess_time'] * 1000,
            'total_time_ms': timing_info['total_time'] * 1000
        }
        self.frame_logs.append(frame_log)
        self.detection_counts.append(detections_count)
        
        # Periodically save log
        if self.log_file and (current_time - self.last_log_time) >= self.log_interval:
            self.save_log()
            self.last_log_time = current_time
    
    def save_log(self):
        """Save performance log to file"""
        if not self.log_file:
            return
        
        try:
            stats = self.get_stats()
            elapsed_time = self.get_elapsed_time()
            
            with open(self.log_file, 'w', encoding='utf-8') as f:
                # Write header information
                f.write("=" * 80 + "\n")
                f.write("Performance Monitoring Log\n")
                f.write("=" * 80 + "\n")
                f.write(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}\n")
                f.write(f"Total Runtime: {elapsed_time:.2f} seconds\n")
                f.write(f"Total Frames: {self.all_frame_count} (Inference Frames: {self.frame_count})\n")
                f.write("\n")
                
                # Write overall statistics
                f.write("-" * 80 + "\n")
                f.write("Overall Performance Statistics\n")
                f.write("-" * 80 + "\n")
                f.write(f"Average FPS: {stats['fps']:.2f}\n")
                f.write(f"Average Inference Time: {stats['avg_inference_ms']:.2f} ms\n")
                f.write(f"Average Total Processing Time: {stats['avg_total_ms']:.2f} ms\n")
                f.write(f"Min Inference Time: {stats['min_inference_ms']:.2f} ms\n")
                f.write(f"Max Inference Time: {stats['max_inference_ms']:.2f} ms\n")
                f.write("\n")
                
                # Write detection statistics
                if len(self.detection_counts) > 0:
                    f.write("-" * 80 + "\n")
                    f.write("Detection Statistics\n")
                    f.write("-" * 80 + "\n")
                    f.write(f"Average Faces Detected: {np.mean(self.detection_counts):.2f}\n")
                    f.write(f"Max Faces Detected: {int(np.max(self.detection_counts))}\n")
                    f.write(f"Min Faces Detected: {int(np.min(self.detection_counts))}\n")
                    f.write(f"Total Detections: {sum(self.detection_counts)}\n")
                    f.write("\n")
                
                # Write detailed frame logs (last 100 frames)
                if len(self.frame_logs) > 0:
                    f.write("-" * 80 + "\n")
                    f.write("Detailed Frame Logs (Last 100 Frames)\n")
                    f.write("-" * 80 + "\n")
                    f.write(f"{'Frame':<8} {'Time(s)':<10} {'Faces':<8} {'Inference(ms)':<12} {'Preprocess(ms)':<14} {'Postprocess(ms)':<14} {'Total(ms)':<10}\n")
                    f.write("-" * 80 + "\n")
                    
                    recent_logs = self.frame_logs[-100:]  # Only save last 100 frames
                    for log in recent_logs:
                        f.write(f"{log['frame']:<8} {log['timestamp']:<10.2f} {log['detections']:<8} "
                               f"{log['inference_time_ms']:<12.2f} {log['preprocess_time_ms']:<14.2f} "
                               f"{log['postprocess_time_ms']:<14.2f} {log['total_time_ms']:<10.2f}\n")
                    f.write("\n")
                
                # Write inference time distribution statistics
                if len(self.inference_times) > 0:
                    f.write("-" * 80 + "\n")
                    f.write("Inference Time Distribution Statistics\n")
                    f.write("-" * 80 + "\n")
                    inference_ms = np.array(self.inference_times) * 1000
                    f.write(f"Median: {np.median(inference_ms):.2f} ms\n")
                    f.write(f"Standard Deviation: {np.std(inference_ms):.2f} ms\n")
                    f.write(f"25th Percentile: {np.percentile(inference_ms, 25):.2f} ms\n")
                    f.write(f"75th Percentile: {np.percentile(inference_ms, 75):.2f} ms\n")
                    f.write(f"95th Percentile: {np.percentile(inference_ms, 95):.2f} ms\n")
                    f.write("\n")
                
                f.write("=" * 80 + "\n")
                f.write("Log End\n")
                f.write("=" * 80 + "\n")
            
            print(f"Performance log saved to: {self.log_file}")
        except Exception as e:
            print(f"Error saving log: {e}")
    
    def save_final_log(self):
        """Save final log when program exits"""
        if self.log_file:
            self.save_log()

class ONNXDetector:
    """Object detection using ONNX model"""
    def __init__(self, model_path, conf_threshold=0.8, iou_threshold=0.45, sess_options=None, input_size=416):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size  # Lower resolution for better performance (416 is ~2.4x faster than 640)
        
        # Create ONNX Runtime session with optimization options
        providers = ['CPUExecutionProvider']
        if sess_options is None:
            # Default optimization settings
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_options.intra_op_num_threads = 4  # Use multi-threading for acceleration
            sess_options.inter_op_num_threads = 4
            sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        
        self.session = ort.InferenceSession(model_path, sess_options, providers=providers)
        
        # Get input/output information
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
    def preprocess(self, img):
        """Preprocess image: resize, normalize, convert to NCHW format"""
        # Get original image dimensions
        h, w = img.shape[:2]
        self.orig_shape = (h, w)
        
        # Calculate scale factor while maintaining aspect ratio
        scale = min(self.input_size / h, self.input_size / w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        # Resize image (use faster interpolation method)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_NEAREST if scale > 0.9 else cv2.INTER_LINEAR)
        
        # Create padded image (input_size x input_size)
        padded = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        padded[:new_h, :new_w] = resized
        
        # Convert to RGB and normalize to [0, 1] (more efficient method)
        # Operate directly on BGR, then convert, reducing one color conversion
        normalized = padded.astype(np.float32) / 255.0
        # BGR to RGB (reorder channels via indexing)
        normalized_rgb = normalized[:, :, ::-1]  # Reverse channel order BGR->RGB
        
        # Convert to NCHW format (1, 3, input_size, input_size)
        transposed = np.transpose(normalized_rgb, (2, 0, 1))
        batched = np.expand_dims(transposed, axis=0)
        
        return batched, scale, (new_w, new_h)
    
    def postprocess(self, outputs, scale, pad_size, orig_shape):
        """Post-processing: NMS and coordinate transformation"""
        predictions = outputs[0]  # shape: (1, 5, 8400) or (1, num_classes+4, num_boxes)
        
        # Transpose to (8400, 5) format: [x_center, y_center, width, height, confidence]
        predictions = np.transpose(predictions[0], (1, 0))  # (8400, 5)
        
        # Filter low confidence detections
        conf_mask = predictions[:, 4] > self.conf_threshold
        predictions = predictions[conf_mask]
        
        if len(predictions) == 0:
            return []
        
        # Convert coordinates: from center+size to top-left+bottom-right
        # YOLO output coordinates are in input_size x input_size space
        boxes = np.zeros_like(predictions[:, :4])
        boxes[:, 0] = predictions[:, 0] - predictions[:, 2] / 2  # x1
        boxes[:, 1] = predictions[:, 1] - predictions[:, 3] / 2  # y1
        boxes[:, 2] = predictions[:, 0] + predictions[:, 2] / 2  # x2
        boxes[:, 3] = predictions[:, 1] + predictions[:, 3] / 2  # y2
        
        # Scale back to original image size (from input_size x input_size space to original image space)
        boxes = boxes / scale
        
        # Clip to image boundaries
        boxes[:, 0] = np.clip(boxes[:, 0], 0, orig_shape[1])
        boxes[:, 1] = np.clip(boxes[:, 1], 0, orig_shape[0])
        boxes[:, 2] = np.clip(boxes[:, 2], 0, orig_shape[1])
        boxes[:, 3] = np.clip(boxes[:, 3], 0, orig_shape[0])
        
        # Extract confidence scores
        scores = predictions[:, 4]
        
        # Use optimized NMS (try OpenCV's NMSBoxes, fallback to custom implementation if it fails)
        try:
            # OpenCV's NMSBoxes requires [x, y, w, h] format, not [x1, y1, x2, y2]
            boxes_xywh = np.zeros_like(boxes)
            boxes_xywh[:, 0] = boxes[:, 0]  # x
            boxes_xywh[:, 1] = boxes[:, 1]  # y
            boxes_xywh[:, 2] = boxes[:, 2] - boxes[:, 0]  # w
            boxes_xywh[:, 3] = boxes[:, 3] - boxes[:, 1]  # h
            
            # OpenCV's NMSBoxes is usually faster
            indices = cv2.dnn.NMSBoxes(
                boxes_xywh.tolist(), scores.tolist(), 
                self.conf_threshold, self.iou_threshold
            )
            if len(indices) > 0:
                indices = indices.flatten().tolist()
            else:
                indices = []
        except Exception as e:
            # If OpenCV NMS fails, use custom implementation
            indices = self.nms(boxes, scores)
        
        # Return detection results
        results = []
        for idx in indices:
            x1, y1, x2, y2 = boxes[idx]
            conf = scores[idx]
            results.append({
                'box': [int(x1), int(y1), int(x2), int(y2)],
                'confidence': float(conf)
            })
        
        return results
    
    def nms(self, boxes, scores):
        """Simple Non-Maximum Suppression"""
        if len(boxes) == 0:
            return []
        
        # Sort by confidence
        order = scores.argsort()[::-1]
        keep = []
        
        while len(order) > 0:
            # Keep the one with highest confidence
            i = order[0]
            keep.append(i)
            
            if len(order) == 1:
                break
            
            # Calculate IoU
            ious = self.compute_iou(boxes[i], boxes[order[1:]])
            
            # Keep boxes with IoU less than threshold
            mask = ious < self.iou_threshold
            order = order[1:][mask]
        
        return keep
    
    def compute_iou(self, box1, boxes):
        """Calculate IoU"""
        x1 = np.maximum(box1[0], boxes[:, 0])
        y1 = np.maximum(box1[1], boxes[:, 1])
        x2 = np.minimum(box1[2], boxes[:, 2])
        y2 = np.minimum(box1[3], boxes[:, 3])
        
        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        union = area1 + area2 - intersection
        
        return intersection / (union + 1e-6)
    
    def detect(self, img):
        """Detect objects in image"""
        # Preprocess
        input_tensor, scale, pad_size = self.preprocess(img)
        orig_shape = img.shape[:2]
        
        # Inference
        outputs = self.session.run([self.output_name], {self.input_name: input_tensor})
        
        # Post-process
        results = self.postprocess(outputs, scale, pad_size, orig_shape)
        
        return results
    
    def detect_with_timing(self, img):
        """Detect objects in image and return inference timing"""
        # Preprocess
        preprocess_start = time.time()
        input_tensor, scale, pad_size = self.preprocess(img)
        orig_shape = img.shape[:2]
        preprocess_time = time.time() - preprocess_start
        
        # Inference
        inference_start = time.time()
        outputs = self.session.run([self.output_name], {self.input_name: input_tensor})
        inference_time = time.time() - inference_start
        
        # Post-process
        postprocess_start = time.time()
        results = self.postprocess(outputs, scale, pad_size, orig_shape)
        postprocess_time = time.time() - postprocess_start
        
        total_time = preprocess_time + inference_time + postprocess_time
        
        return results, {
            'inference_time': inference_time,
            'preprocess_time': preprocess_time,
            'postprocess_time': postprocess_time,
            'total_time': total_time
        }

def main():
    # start the camera with our needed config
    camera = initiateCamera()

    # get the image that has all the cat heads
    catHeadsImg = cv2.imread("./res/cute-cartoon-kitten-faces.jpg")
    
    # Preload cat head image (avoid repeated getCatHead calls per frame)
    cached_cat_head = getCatHead(catHeadsImg, 0)

    # set up the face detection model (prioritize optimized models)
    # Check model files in priority order
    model_candidates = [
        ("./data/best_int8_optimized.onnx", "Optimized INT8 Quantized Model"),
        ("./data/best_int8.onnx", "INT8 Quantized Model"),
        ("./data/best_simplified.onnx", "Simplified Model"),
        ("./data/best_optimized.onnx", "ONNX Runtime Optimized Model"),
        ("./data/best.onnx", "Standard ONNX Model"),
    ]
    
    model_path = None
    model_name = None
    for path, name in model_candidates:
        if os.path.exists(path):
            model_path = path
            model_name = name
            break
    
    if model_path is None:
        print(f"Error: No ONNX model files found")
        print("Please run: python3 convert_to_onnx.py first")
        return
    
    print(f"Using {model_name}: {model_path}")
    if "optimized" not in model_path and "int8" not in model_path:
        print("Hint: Run python3 optimize_onnx_model.py to generate faster optimized models")
    
    # Create log filename (with timestamp)
    log_filename = f"performance_log_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    log_path = os.path.join(os.path.dirname(__file__), "logs", log_filename)
    
    # Ensure logs directory exists
    logs_dir = os.path.join(os.path.dirname(__file__), "logs")
    if not os.path.exists(logs_dir):
        os.makedirs(logs_dir)
    
    # Optimize ONNX Runtime session settings (deep optimization for Raspberry Pi)
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    
    # Get CPU core count, but use more conservative settings
    import multiprocessing
    cpu_count = multiprocessing.cpu_count()
    # Use 2-3 threads to avoid overhead from too many threads
    num_threads = min(3, cpu_count)
    sess_options.intra_op_num_threads = num_threads
    sess_options.inter_op_num_threads = 1  # Single-threaded inter-op to reduce synchronization overhead
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL  # Sequential execution mode (usually faster on Raspberry Pi)
    
    # Enable memory mode optimization (these usually help)
    sess_options.enable_mem_pattern = True
    sess_options.enable_mem_reuse = True
    
    # Advanced optimization options (for CPU inference)
    try:
        # Enable CPU memory allocator optimization
        sess_options.add_session_config_entry('session.use_device_allocator_for_initializers', '1')
        sess_options.add_session_config_entry('session.enable_cpu_mem_arena', '1')
        # Disable prepacking (may be faster in some cases)
        sess_options.add_session_config_entry('session.disable_prepacking', '0')
    except:
        pass  # Ignore if options are not supported
    
    # Remove process priority settings (may cause issues)
    
    # Create detector with optimization options
    # Note: Model input is fixed at 640x640, cannot reduce resolution
    input_size = 640
    faceDetector = ONNXDetector(model_path, conf_threshold=0.8, sess_options=sess_options, input_size=input_size)
    
    # Frame skipping optimization: process every N frames (improve frame rate)
    # Set to 1 = process every frame, 2 = process every 2 frames (~2x frame rate improvement)
    frame_skip = 2
    frame_counter = 0
    last_detections = []  # Cache detection results from previous frame
    last_timing_info = {'inference_time': 0, 'preprocess_time': 0, 'postprocess_time': 0, 'total_time': 0}
    
    # Initialize performance monitor
    perf_monitor = PerformanceMonitor(window_size=30, log_file=log_path)
    print(f"Performance log will be saved to: {log_path}")
    print(f"Using multi-threading optimization: {sess_options.intra_op_num_threads} threads (total {cpu_count} cores)")
    print(f"Execution mode: Sequential (better for Raspberry Pi)")
    print(f"Input resolution: {input_size}x{input_size}")
    print(f"Frame skip setting: Process every {frame_skip} frames" + (f" (~{frame_skip}x frame rate improvement)" if frame_skip > 1 else " (process every frame)"))
    
    # Remove CPU performance mode settings (avoid unnecessary overhead)
    
    # while loop that will get image from camera and manipulate it if necesarry
    while True:
        # Record total processing time start
        frame_start = time.time()
        
        # get the image from the camera
        img = camera.capture_array()

        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
        # Frame skipping: perform inference every frame_skip frames
        if frame_counter % frame_skip == 0:
            # get the info on the face box (using ONNX inference with timing)
            detections, timing_info = faceDetector.detect_with_timing(img)
            last_detections = detections
            last_timing_info = timing_info
        else:
            # Use detection results from previous frame
            detections = last_detections
            timing_info = last_timing_info
        
        frame_counter += 1

        # draw over the detected face(s)
        for detection in detections:
            x, y, x2, y2 = detection['box']
            width = x2 - x
            height = y2 - y
            # draw a rectangle over detected face
            #cv2.rectangle(img, (x, y), (x2, y2), (255, 0, 0), 5)
            # now place cat head over face
            # Use cached cat head image, only resize
            catHeadImg = cv2.resize(cached_cat_head, (width, height))
            # Create mask (needs to be created each time as size may differ)
            catHeadMask = createMask(catHeadImg)
            # define the pixels that make up the detected face region
            faceArea = img[y:y+height, x:x+width]
            # pixels in the facial area will be replaced by pixels from the cat head image
            # where pixels in the mask are marked as foreground (0xFF)
            faceArea[catHeadMask == 255] = catHeadImg[catHeadMask == 255]
        
        # Calculate total processing time (calculated for every frame, including skipped frames)
        total_frame_time = time.time() - frame_start
        
        # Update all frame count and FPS (called every frame, for calculating real FPS)
        perf_monitor.update_all_frames()
        
        # Update performance monitor
        # For inference frames: record inference time and total time
        # For skipped frames: only record total time (for calculating real FPS)
        if frame_counter % frame_skip == 0:
            # Inference frame: record complete information
            perf_monitor.update(timing_info['inference_time'], total_frame_time)
            # Log frame
            perf_monitor.log_frame(len(detections), timing_info)
        else:
            # Skipped frame: only update total time (for FPS calculation), don't record inference time
            perf_monitor.update_frame_time_only(total_frame_time)
        
        # Get performance statistics
        stats = perf_monitor.get_stats()
        
        # Draw performance information on image
        # Set text parameters
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        color = (0, 255, 0)  # Green
        bg_color = (0, 0, 0)  # Black background
        
        # Prepare text to display
        lines = [
            f"FPS: {stats['fps']:.1f}",
            f"Inference: {stats['avg_inference_ms']:.1f}ms",
            f"Total: {stats['avg_total_ms']:.1f}ms",
            f"Faces: {len(detections)}",
            f"Runtime: {perf_monitor.get_elapsed_time():.0f}s"
        ]
        
        # Draw performance information background (semi-transparent black rectangle)
        # Simplified version: directly draw opaque background (faster)
        cv2.rectangle(img, (10, 10), (250, 10 + len(lines) * 25 + 10), bg_color, -1)
        
        # Draw text
        y_offset = 30
        for i, line in enumerate(lines):
            cv2.putText(img, line, (15, y_offset + i * 25), font, font_scale, color, thickness)
        
        # Draw current frame real-time information (top right corner)
        current_info = [
            f"Current: {timing_info['inference_time']*1000:.1f}ms",
            f"Frame: {total_frame_time*1000:.1f}ms"
        ]
        for i, line in enumerate(current_info):
            text_size = cv2.getTextSize(line, font, 0.5, 1)[0]
            x_pos = img.shape[1] - text_size[0] - 15
            cv2.putText(img, line, (x_pos, 25 + i * 20), font, 0.5, (255, 255, 0), 1)

        # display the final image with detection borders
        # Set window size to standard 640x480 (matches camera resolution)
        cv2.namedWindow("Detected Heads", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Detected Heads", 640, 480)
        cv2.imshow("Detected Heads", img)

        # wait for the window to update
        if cv2.waitKey(1) > -1:
            break

    # free resources
    cv2.destroyAllWindows()
    camera.stop()
    
    # Save final performance log
    print("\nSaving performance log...")
    perf_monitor.save_final_log()
    print("Program ended")

if __name__ == "__main__":
    main()
