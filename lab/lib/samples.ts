// One-click sentences for trying speech in the Lab's focus languages.

export interface Sample {
  language: string;
  label: string;
  text: string;
}

export const SAMPLES: Sample[] = [
  {
    language: "en",
    label: "English",
    text: "The quick brown fox jumps over the lazy dog, and the morning train leaves at half past seven.",
  },
  {
    language: "hi",
    label: "हिन्दी",
    text: "आज मौसम बहुत अच्छा है, इसलिए हम शाम को पार्क में टहलने जाएंगे।",
  },
  {
    language: "kn",
    label: "ಕನ್ನಡ",
    text: "ಬೆಂಗಳೂರಿನಲ್ಲಿ ಇಂದು ಮಳೆ ಬರುವ ಸಾಧ್ಯತೆ ಇದೆ, ಆದ್ದರಿಂದ ಕೊಡೆ ತೆಗೆದುಕೊಂಡು ಹೋಗಿ.",
  },
  {
    language: "ta",
    label: "தமிழ்",
    text: "நாளை காலை பத்து மணிக்கு நூலகத்தில் நாம் சந்திக்கலாம்.",
  },
];
