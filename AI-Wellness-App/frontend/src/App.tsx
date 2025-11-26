import { useState, useEffect } from 'react';
import { Activity, MessageCircle } from 'lucide-react';
import EmotionDetector from './components/EmotionDetector';
import Chatbot from './components/Chatbot';
import { checkHealth } from './api/emotionAPI';
import './App.css';

type Tab = 'emotion' | 'chat';

const getWellnessTips = (emotion: string): string[] => {
  const tips: { [key: string]: string[] } = {
    happy: [
      'Share your joy with loved ones',
      'Express gratitude in a journal',
      'Engage in creative activities',
      'Help others and spread positivity'
    ],
    sad: [
      'Reach out to a friend or family member',
      'Practice self-compassion',
      'Engage in gentle physical activity',
      'Listen to uplifting music'
    ],
    angry: [
      'Take deep breaths and count to ten',
      'Exercise to release tension',
      'Write down your feelings',
      'Practice progressive muscle relaxation'
    ],
    fearful: [
      'Ground yourself in the present moment',
      'Practice deep breathing exercises',
      'Talk to someone you trust',
      'Challenge negative thoughts'
    ],
    surprised: [
      'Take a moment to process the situation',
      'Share your experience with others',
      'Reflect on what triggered the surprise',
      'Embrace the unexpected positively'
    ],
    neutral: [
      'Practice mindfulness meditation',
      'Set small achievable goals',
      'Connect with nature',
      'Try something new today'
    ],
    disgusted: [
      'Identify the source of discomfort',
      'Practice acceptance techniques',
      'Focus on positive aspects',
      'Engage in cleansing activities'
    ]
  };
  
  return tips[emotion.toLowerCase()] || tips.neutral;
};

function App() {
  const [activeTab, setActiveTab] = useState<Tab>('emotion');
  const [currentEmotion, setCurrentEmotion] = useState<string>('');
  const [emotionConfidence, setEmotionConfidence] = useState<number>(0);
  const [backendStatus, setBackendStatus] = useState<boolean>(false);

  useEffect(() => {
    const checkBackendStatus = async (): Promise<void> => {
      const isHealthy = await checkHealth();
      setBackendStatus(isHealthy);
    };

    checkBackendStatus();
    const interval = setInterval(checkBackendStatus, 30000);

    return () => clearInterval(interval);
  }, []);

  const handleEmotionDetected = (emotion: string, confidence: number) => {
    setCurrentEmotion(emotion);
    setEmotionConfidence(confidence);
  };

  return (
    <div className="app">
      <header className="app-header">
        <div className="header-content">
          <h1>🧘‍♀️ Serene AI</h1>
          <p>Your Personal Wellness Companion</p>
          <div className={`status-indicator ${backendStatus ? 'online' : 'offline'}`}>
            <span className="status-dot"></span>
            {backendStatus ? 'Connected' : 'Disconnected'}
          </div>
        </div>
      </header>

      <div className="app-container">
        <aside className="sidebar">
          <nav className="nav-menu">
            <button
              className={`nav-button ${activeTab === 'emotion' ? 'active' : ''}`}
              onClick={() => setActiveTab('emotion')}
            >
              <Activity size={20} />
              <span>Emotion Detection</span>
            </button>
            <button
              className={`nav-button ${activeTab === 'chat' ? 'active' : ''}`}
              onClick={() => setActiveTab('chat')}
            >
              <MessageCircle size={20} />
              <span>Chatbot</span>
            </button>
          </nav>
        </aside>

        <main className="main-content">
          {!backendStatus && (
            <div className="warning-banner">
              ⚠️ Backend server is not connected. Please make sure the Flask server is running.
            </div>
          )}
          {activeTab === 'emotion' && (
            <EmotionDetector onEmotionDetected={handleEmotionDetected} />
          )}
          {activeTab === 'chat' && <Chatbot currentEmotion={currentEmotion} />}
        </main>

        <aside className="right-panel">
          {currentEmotion && activeTab === 'emotion' && (
            <>
              <div className="emotion-result-panel">
                <h3>Emotion Detected</h3>
                <div className="emotion-display-panel">
                  <span className="emotion-label-panel">{currentEmotion}</span>
                  <span className="confidence-score-panel">
                    {(emotionConfidence * 100).toFixed(1)}% confident
                  </span>
                </div>
              </div>
              <div className="wellness-tips-panel">
                <h3>Wellness Tips</h3>
                <p className="tips-intro">Based on your current emotion</p>
                <div className="tips-list">
                  {getWellnessTips(currentEmotion).map((tip, index) => (
                    <div key={index} className="tip-item">
                      <span className="tip-number">{index + 1}</span>
                      <span className="tip-text">{tip}</span>
                    </div>
                  ))}
                </div>
              </div>
            </>
          )}
          {!currentEmotion && activeTab === 'emotion' && (
            <div className="empty-state">
              <p>Detect your emotion to see personalized wellness tips</p>
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}

export default App;