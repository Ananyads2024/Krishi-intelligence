import React, { createContext, useContext, useState, useEffect } from 'react';
import { getHealth, HealthResponse } from '../api/client';

export type LanguageCode = 'en' | 'hi' | 'mr' | 'ta' | 'te' | 'kn' | 'bn';

export interface LanguageOption {
  code: LanguageCode;
  label: string;
  nativeLabel: string;
}

export const LANGUAGES: LanguageOption[] = [
  { code: 'en', label: 'English', nativeLabel: 'English' },
  { code: 'hi', label: 'Hindi', nativeLabel: 'हिन्दी' },
  { code: 'mr', label: 'Marathi', nativeLabel: 'मराठी' },
  { code: 'ta', label: 'Tamil', nativeLabel: 'தமிழ்' },
  { code: 'te', label: 'Telugu', nativeLabel: 'తెలుగు' },
  { code: 'kn', label: 'Kannada', nativeLabel: 'ಕನ್ನಡ' },
  { code: 'bn', label: 'Bengali', nativeLabel: 'বাংলা' },
];

export const SUPPORTED_CROPS = [
  'tomato',
  'onion',
  'potato',
  'wheat',
  'rice',
  'maize',
  'chilli',
  'cotton',
  'groundnut',
] as const;

export type SupportedCrop = typeof SUPPORTED_CROPS[number];

export interface FarmProfileData {
  farmerName: string;
  village: string;
  district: string;
  state: string;
  primaryCrops: SupportedCrop[];
  soilType: 'red' | 'black' | 'alluvial' | 'sandy loam' | 'other' | '';
  farmSizeAcres: string;
  preferredLanguage: LanguageCode;
}

const DEFAULT_PROFILE: FarmProfileData = {
  farmerName: '',
  village: '',
  district: '',
  state: 'Tamil Nadu',
  primaryCrops: [],
  soilType: '',
  farmSizeAcres: '',
  preferredLanguage: 'en',
};

const STORAGE_KEY = 'krishi_farm_profile';

interface AppContextType {
  activeTab: string;
  setActiveTab: (tab: string) => void;
  language: LanguageCode;
  setLanguage: (lang: LanguageCode) => void;
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: boolean;
  refreshHealth: () => Promise<void>;
  farmProfile: FarmProfileData;
  saveFarmProfile: (data: FarmProfileData) => void;
}

const AppContext = createContext<AppContextType | undefined>(undefined);

export const AppProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [activeTab, setActiveTab] = useState<string>('disease');
  const [language, setLanguageState] = useState<LanguageCode>('en');
  const [farmProfile, setFarmProfileState] = useState<FarmProfileData>(DEFAULT_PROFILE);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState<boolean>(true);
  const [healthError, setHealthError] = useState<boolean>(false);

  // Load saved farm profile from localStorage on mount
  useEffect(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        const parsed: FarmProfileData = JSON.parse(saved);
        setFarmProfileState(parsed);
        if (parsed.preferredLanguage) {
          setLanguageState(parsed.preferredLanguage);
        }
      }
    } catch {
      // Ignore JSON parse errors
    }
  }, []);

  // Save farm profile and synchronize preferred language
  const saveFarmProfile = (data: FarmProfileData) => {
    setFarmProfileState(data);
    if (data.preferredLanguage) {
      setLanguageState(data.preferredLanguage);
    }
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
    } catch {
      // Ignore storage errors
    }
  };

  const setLanguage = (lang: LanguageCode) => {
    setLanguageState(lang);
  };

  const refreshHealth = async () => {
    try {
      const res = await getHealth();
      setHealth(res);
      setHealthError(false);
    } catch {
      setHealth(null);
      setHealthError(true);
    } finally {
      setHealthLoading(false);
    }
  };

  useEffect(() => {
    refreshHealth();
    const interval = setInterval(refreshHealth, 25000);
    return () => clearInterval(interval);
  }, []);

  return (
    <AppContext.Provider
      value={{
        activeTab,
        setActiveTab,
        language,
        setLanguage,
        health,
        healthLoading,
        healthError,
        refreshHealth,
        farmProfile,
        saveFarmProfile,
      }}
    >
      {children}
    </AppContext.Provider>
  );
};

export const useApp = () => {
  const context = useContext(AppContext);
  if (!context) {
    throw new Error('useApp must be used within an AppProvider');
  }
  return context;
};
