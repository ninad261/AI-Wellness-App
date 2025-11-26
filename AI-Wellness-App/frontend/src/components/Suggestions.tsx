import React from 'react';
import { Lightbulb } from 'lucide-react';
import './Suggestions.css';

interface SuggestionsProps {
  emotion: string;
}

const Suggestions: React.FC<SuggestionsProps> = ({ emotion }) => {
  const getSuggestions = (emotion: string): string[] => {
    const suggestions: { [key: string]: string[] } = {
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

    const normalizedEmotion = emotion.toLowerCase();
    return suggestions[normalizedEmotion] || suggestions.neutral;
  };

  const tips = getSuggestions(emotion);

  return (
    <div className="suggestions-container">
      <div className="suggestions-header">
        <Lightbulb className="suggestions-icon" />
        <h3>Wellness Tips</h3>
      </div>
      <p className="suggestions-subtitle">
        Based on your current emotion: <span className="emotion-badge">{emotion}</span>
      </p>
      <ul className="suggestions-list">
        {tips.map((tip, index) => (
          <li key={index} className="suggestion-item">
            {tip}
          </li>
        ))}
      </ul>
    </div>
  );
};

export default Suggestions;