import axios from 'axios';

const API_BASE_URL = 'http://localhost:5000';

export interface EmotionResponse {
  emotion: string;
  confidence: number;
}

export interface ChatResponse {
  response: string;
}

export interface ErrorResponse {
  error: string;
}

// Predict emotion from image
export const predictEmotion = async (imageData: string): Promise<EmotionResponse> => {
  try {
    const response = await axios.post<EmotionResponse>(`${API_BASE_URL}/predict`, {
      image: imageData
    });
    return response.data;
  } catch (error: any) {
    if (error.response?.data?.error) {
      throw new Error(error.response.data.error);
    }
    throw new Error('Failed to predict emotion. Please try again.');
  }
};

// Send chat message
export const sendChatMessage = async (
  message: string,
  emotion?: string
): Promise<ChatResponse> => {
  try {
    const response = await axios.post<ChatResponse>(`${API_BASE_URL}/chat`, {
      message,
      emotion
    });
    return response.data;
  } catch (error: any) {
    if (error.response?.data?.error) {
      throw new Error(error.response.data.error);
    }
    throw new Error('Failed to get response. Please try again.');
  }
};

// Health check
export const checkHealth = async (): Promise<boolean> => {
  try {
    const response = await axios.get(`${API_BASE_URL}/health`);
    return response.data.status === 'healthy';
  } catch (error) {
    return false;
  }
};