import os
import json
import uuid
import torch
import librosa
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from pyannote.audio import Pipeline
import threading
import time
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

# Configuration
UPLOAD_FOLDER = 'uploads'
PROCESSED_FOLDER = 'processed'
ALLOWED_EXTENSIONS = {'mp3', 'wav', 'ogg', 'flac', 'm4a'}
HUGGINGFACE_TOKEN=os.getenv("HUGGINGFACE_TOKEN")

# Create directories if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size

# Global variables for model loading
whisper_model = None
whisper_processor = None
whisper_pipe = None
diarization_pipeline = None
device = None
torch_dtype = None

# Store processing jobs
processing_jobs = {}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_best_gpu():
    """Detect and return the best GPU for computation"""
    if not torch.cuda.is_available():
        return "cpu", torch.float32
    
    num_gpus = torch.cuda.device_count()
    print(f"Found {num_gpus} CUDA device(s):")
    
    gpu_info = []
    for i in range(num_gpus):
        gpu_name = torch.cuda.get_device_name(i)
        gpu_properties = torch.cuda.get_device_properties(i)
        gpu_memory = gpu_properties.total_memory / 1024**3
        
        # Check if it's likely an integrated GPU
        is_integrated = any(keyword in gpu_name.lower() for keyword in [
            'integrated', 'uhd', 'iris', 'intel', 'amd radeon graphics',
            'vega', 'ryzen', 'apu'
        ])
        
        # Check if it's a discrete/external GPU
        is_discrete = any(keyword in gpu_name.lower() for keyword in [
            'geforce', 'quadro', 'tesla', 'titan', 'rtx', 'gtx', 'radeon rx',
            'radeon pro', 'firepro', 'wx', 'vega 64', 'vega 56', 'rx '
        ])
        
        gpu_info.append({
            'index': i,
            'name': gpu_name,
            'memory': gpu_memory,
            'is_integrated': is_integrated,
            'is_discrete': is_discrete,
            'compute_capability': gpu_properties.major * 10 + gpu_properties.minor
        })
        
        print(f"  Device {i}: {gpu_name} ({gpu_memory:.1f} GB, "
              f"CC: {gpu_properties.major}.{gpu_properties.minor}, "
              f"Type: {'Integrated' if is_integrated else 'Discrete' if is_discrete else 'Unknown'})")
    
    # Sort GPUs by priority:
    # 1. Discrete GPUs first (external)
    # 2. Higher memory
    # 3. Higher compute capability
    # 4. Lower device index (fallback)
    def gpu_priority(gpu):
        return (
            gpu['is_discrete'],          # Discrete GPUs first
            not gpu['is_integrated'],    # Non-integrated second
            gpu['memory'],               # Higher memory third
            gpu['compute_capability'],   # Higher compute capability fourth
            -gpu['index']                # Lower index last (negative for descending)
        )
    
    gpu_info.sort(key=gpu_priority, reverse=True)
    selected_gpu = gpu_info[0]
    
    print(f"\nSelected GPU: Device {selected_gpu['index']} - {selected_gpu['name']} "
          f"({selected_gpu['memory']:.1f} GB)")
    
    if selected_gpu['is_integrated']:
        print("  ⚠️  Warning: Using integrated GPU. Performance may be limited.")
    else:
        print("  ✅ Using discrete GPU for optimal performance.")
    
    return f"cuda:{selected_gpu['index']}", torch.float16

def initialize_models():
    """Initialize Whisper and speaker diarization models"""
    global whisper_model, whisper_processor, whisper_pipe, diarization_pipeline, device, torch_dtype
    
    print("Initializing models...")
    
    # GPU detection and setup
    device, torch_dtype = get_best_gpu()
    
    if device == "cpu":
        print("WARNING: No GPU available, using CPU")
        print("  ⚠️  CPU processing will be significantly slower")
        torch_dtype = torch.float32
    else:
        torch.backends.cudnn.benchmark = True
        print("CUDA optimizations enabled")

    # Load Whisper model
    model_id = "openai/whisper-large-v3"
    whisper_model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, 
        torch_dtype=torch_dtype, 
        low_cpu_mem_usage=True, 
        use_safetensors=True
    )
    whisper_model.to(device)
    
    whisper_processor = AutoProcessor.from_pretrained(model_id)
    
    whisper_pipe = pipeline(
        "automatic-speech-recognition",
        model=whisper_model,
        tokenizer=whisper_processor.tokenizer,
        feature_extractor=whisper_processor.feature_extractor,
        torch_dtype=torch_dtype,
        device=device,
        batch_size=16 if torch.cuda.is_available() else 1,
    )
    
    # Load speaker diarization model
    try:
        diarization_pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=HUGGINGFACE_TOKEN
        )
        print("Speaker diarization model loaded successfully")
    except Exception as e:
        print(f"Warning: Could not load speaker diarization model: {e}")
        diarization_pipeline = None
    
    print("Models initialized successfully!")

def process_audio_file(job_id, file_path, filename):
    """Process audio file with Whisper and speaker diarization"""
    try:
        # Update job status
        processing_jobs[job_id]['status'] = 'loading_audio'
        processing_jobs[job_id]['progress'] = 10
        
        # Load audio using librosa
        audio_data, sample_rate = librosa.load(file_path, sr=16000)
        
        # Speaker diarization
        speaker_segments = []
        if diarization_pipeline:
            processing_jobs[job_id]['status'] = 'diarization'
            processing_jobs[job_id]['progress'] = 30
            
            try:
                diarization = diarization_pipeline(file_path)
                
                for turn, _, speaker in diarization.itertracks(yield_label=True):
                    speaker_segments.append({
                        "start": turn.start,
                        "end": turn.end,
                        "speaker": speaker
                    })
                
                print(f"Found {len(set(seg['speaker'] for seg in speaker_segments))} speakers")
            except Exception as e:
                print(f"Speaker diarization failed: {e}")
        
        # Transcription
        processing_jobs[job_id]['status'] = 'transcription'
        processing_jobs[job_id]['progress'] = 60
        
        transcription_result = whisper_pipe(audio_data, return_timestamps="word")
        
        # Process results
        processing_jobs[job_id]['status'] = 'processing_results'
        processing_jobs[job_id]['progress'] = 90
        
        def find_speaker_for_time(timestamp, speaker_segments):
            for segment in speaker_segments:
                if segment["start"] <= timestamp <= segment["end"]:
                    return segment["speaker"]
            return "Unknown"
        
        # Add speaker information to transcription chunks
        enhanced_chunks = []
        for chunk in transcription_result["chunks"]:
            chunk_start = chunk["timestamp"][0]
            chunk_end = chunk["timestamp"][1]
            
            mid_time = (chunk_start + chunk_end) / 2
            speaker = find_speaker_for_time(mid_time, speaker_segments)
            
            enhanced_chunk = {
                "text": chunk["text"],
                "timestamp": chunk["timestamp"],
                "speaker": speaker
            }
            enhanced_chunks.append(enhanced_chunk)
        
        # Create final result
        final_result = {
            "text": transcription_result["text"],
            "chunks": enhanced_chunks,
            "speaker_segments": speaker_segments,
            "speaker_count": len(set(seg['speaker'] for seg in speaker_segments)) if speaker_segments else 1
        }
        
        # Save result
        result_filename = f"{job_id}.json"
        result_path = os.path.join(PROCESSED_FOLDER, result_filename)
        
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(final_result, f, indent=2, ensure_ascii=False)
        
        # Update job status
        processing_jobs[job_id]['status'] = 'completed'
        processing_jobs[job_id]['progress'] = 100
        processing_jobs[job_id]['result_file'] = result_filename
        processing_jobs[job_id]['transcription'] = final_result
        
        print(f"Processing completed for job {job_id}")
        
    except Exception as e:
        print(f"Error processing audio: {e}")
        processing_jobs[job_id]['status'] = 'error'
        processing_jobs[job_id]['error'] = str(e)

@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Handle audio file upload and start processing"""
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400
    
    file = request.files['audio']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        # Generate unique job ID
        job_id = str(uuid.uuid4())
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{job_id}_{filename}")
        file.save(file_path)
        
        # Initialize job status
        processing_jobs[job_id] = {
            'status': 'queued',
            'progress': 0,
            'filename': filename,
            'file_path': file_path
        }
        
        # Start processing in background thread
        thread = threading.Thread(
            target=process_audio_file, 
            args=(job_id, file_path, filename)
        )
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'job_id': job_id,
            'message': 'File uploaded successfully, processing started',
            'status': 'queued'
        }), 200
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/api/status/<job_id>', methods=['GET'])
def get_job_status(job_id):
    """Get processing status for a job"""
    if job_id not in processing_jobs:
        return jsonify({'error': 'Job not found'}), 404
    
    job = processing_jobs[job_id]
    response = {
        'job_id': job_id,
        'status': job['status'],
        'progress': job['progress'],
        'filename': job['filename']
    }
    
    if job['status'] == 'completed':
        response['transcription'] = job['transcription']
    elif job['status'] == 'error':
        response['error'] = job.get('error', 'Unknown error')
    
    return jsonify(response)

@app.route('/api/download/<job_id>', methods=['GET'])
def download_result(job_id):
    """Download the processed transcription JSON"""
    if job_id not in processing_jobs:
        return jsonify({'error': 'Job not found'}), 404
    
    job = processing_jobs[job_id]
    if job['status'] != 'completed':
        return jsonify({'error': 'Job not completed yet'}), 400
    
    result_file = job.get('result_file')
    if not result_file:
        return jsonify({'error': 'Result file not found'}), 404
    
    result_path = os.path.join(PROCESSED_FOLDER, result_file)
    return send_file(result_path, as_attachment=True, download_name=f"transcription_{job_id}.json")

@app.route('/api/audio/<job_id>', methods=['GET'])
def get_audio_file(job_id):
    """Serve the uploaded audio file"""
    if job_id not in processing_jobs:
        return jsonify({'error': 'Job not found'}), 404
    
    job = processing_jobs[job_id]
    file_path = job.get('file_path')
    
    if not file_path or not os.path.exists(file_path):
        return jsonify({'error': 'Audio file not found'}), 404
    
    # Get file extension to determine MIME type
    file_extension = os.path.splitext(file_path)[1].lower()
    mimetype_map = {
        '.mp3': 'audio/mpeg',
        '.wav': 'audio/wav',
        '.ogg': 'audio/ogg',
        '.flac': 'audio/flac',
        '.m4a': 'audio/mp4'
    }
    
    mimetype = mimetype_map.get(file_extension, 'audio/mpeg')
    
    return send_file(file_path, mimetype=mimetype, as_attachment=False)

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    gpu_info = {}
    if torch.cuda.is_available() and device and device != 'cpu':
        current_device = device.replace('cuda:', '')
        device_idx = int(current_device)
        gpu_info = {
            'gpu_available': True,
            'gpu_count': torch.cuda.device_count(),
            'current_gpu': {
                'index': device_idx,
                'name': torch.cuda.get_device_name(device_idx),
                'memory_total': torch.cuda.get_device_properties(device_idx).total_memory / 1024**3,
                'memory_allocated': torch.cuda.memory_allocated(device_idx) / 1024**3,
                'memory_reserved': torch.cuda.memory_reserved(device_idx) / 1024**3,
            }
        }
    else:
        gpu_info = {'gpu_available': False}
    
    return jsonify({
        'status': 'healthy',
        'models_loaded': {
            'whisper': whisper_pipe is not None,
            'diarization': diarization_pipeline is not None
        },
        'device': device,
        'torch_dtype': str(torch_dtype),
        'gpu_info': gpu_info
    })

@app.route('/api/jobs', methods=['GET'])
def list_jobs():
    """List all processing jobs"""
    jobs = []
    for job_id, job_data in processing_jobs.items():
        jobs.append({
            'job_id': job_id,
            'status': job_data['status'],
            'progress': job_data['progress'],
            'filename': job_data['filename']
        })
    
    return jsonify({'jobs': jobs})

if __name__ == '__main__':
    # Initialize models on startup
    initialize_models()
    
    # Run the Flask app
    print("Starting transcription server...")
    print("Upload endpoint: http://localhost:5000/api/upload")
    print("Health check: http://localhost:5000/api/health")
    
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True) 