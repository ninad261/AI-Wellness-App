import React, { useRef, useState, useEffect } from 'react';
import { Camera, CameraOff, Loader } from 'lucide-react';
import { predictEmotion } from '../api/emotionAPI';
import Suggestions from './Suggestions';
import './EmotionDetector.css';

interface EmotionDetectorProps {
  onEmotionDetected?: (emotion: string, confidence: number) => void;
}

const EmotionDetector: React.FC<EmotionDetectorProps> = ({ onEmotionDetected }) => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [emotion, setEmotion] = useState<string>('');
  const [confidence, setConfidence] = useState<number>(0);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [error, setError] = useState<string>('');
  const streamRef = useRef<MediaStream | null>(null);

  const startCamera = async (): Promise<void> => {
    try {
      setError('');
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 }
      });
      
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        streamRef.current = stream;
        setIsStreaming(true);
      }
    } catch (err) {
      setError('Failed to access camera. Please check permissions.');
      console.error('Camera error:', err);
    }
  };

  const stopCamera = (): void => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setIsStreaming(false);
  };

  const captureAndPredict = async (): Promise<void> => {
    if (!videoRef.current || !canvasRef.current) return;

    setIsLoading(true);
    setError('');

    try {
      const canvas = canvasRef.current;
      const video = videoRef.current;
      
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      
      const ctx = canvas.getContext('2d');
      if (!ctx) throw new Error('Could not get canvas context');
      
      ctx.drawImage(video, 0, 0);
      
      const imageData = canvas.toDataURL('image/jpeg');
      const result = await predictEmotion(imageData);
      
      setEmotion(result.emotion);
      setConfidence(result.confidence);
      
      // Call parent callback
      if (onEmotionDetected) {
        onEmotionDetected(result.emotion, result.confidence);
      }
    } catch (err: unknown) {
      const errorMessage = err instanceof Error ? err.message : 'Failed to detect emotion';
      setError(errorMessage);
      console.error('Prediction error:', err);
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, []);

  return (
    <div className="emotion-detector">
      <div className="camera-container">
        <video
          ref={videoRef}
          autoPlay
          playsInline
          className={`video-feed ${!isStreaming ? 'hidden' : ''}`}
        />
        <canvas ref={canvasRef} className="hidden" />
        
        {!isStreaming && (
          <div className="camera-placeholder">
            <CameraOff size={64} />
            <p>Camera is off</p>
          </div>
        )}
      </div>

      <div className="controls">
        {!isStreaming ? (
          <button onClick={startCamera} className="btn-primary">
            <Camera size={20} />
            Start Camera
          </button>
        ) : (
          <>
            <button onClick={stopCamera} className="btn-secondary">
              <CameraOff size={20} />
              Stop Camera
            </button>
            <button
              onClick={captureAndPredict}
              disabled={isLoading}
              className="btn-primary"
            >
              {isLoading ? (
                <>
                  <Loader size={20} className="spinner" />
                  Analyzing...
                </>
              ) : (
                'Detect Emotion'
              )}
            </button>
          </>
        )}
      </div>

      {error && (
        <div className="error-message">
          ⚠️ {error}
        </div>
      )}

      {/* Suggestions shown only in this component */}
      {emotion && !error && (
        <div style={{ marginTop: '2rem' }}>
          <Suggestions emotion={emotion} />
        </div>
      )}
    </div>
  );
};

export default EmotionDetector;