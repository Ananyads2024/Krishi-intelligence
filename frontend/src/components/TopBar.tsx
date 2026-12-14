import React from 'react';
import { useApp } from '../context/AppContext';
import { Menu, Activity, AlertCircle, RefreshCw } from 'lucide-react';

interface TopBarProps {
  onMenuClick: () => void;
}

export const TopBar: React.FC<TopBarProps> = ({ onMenuClick }) => {
  const { activeTab, health, healthLoading, healthError, refreshHealth } = useApp();

  const getTabTitle = (tab: string) => {
    switch (tab) {
      case 'disease':
        return 'Disease Detector';
      case 'price':
        return 'Price Forecast';
      case 'advisory':
        return 'Advisory Chat';
      case 'profile':
        return 'Farm Profile';
      default:
        return 'Dashboard';
    }
  };

  const isConnected = !healthError && health !== null;

  return (
    <header className="sticky top-0 z-30 bg-white/95 backdrop-blur border-b border-[#E5E5E0] px-4 md:px-8 py-3.5 flex items-center justify-between">
      <div className="flex items-center gap-3">
        <button
          onClick={onMenuClick}
          className="md:hidden text-[#1C1C1E] p-1.5 rounded-lg hover:bg-black/5"
          aria-label="Open navigation menu"
        >
          <Menu className="w-5 h-5" />
        </button>
        <div>
          <h2 className="text-xl font-bold text-[#1C1C1E] tracking-tight">
            {getTabTitle(activeTab)}
          </h2>
        </div>
      </div>

      <div className="flex items-center gap-3">
        {/* API Status Pill */}
        {healthLoading ? (
          <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-black/5 text-[#6E6E73] text-xs font-medium">
            <RefreshCw className="w-3.5 h-3.5 animate-spin" />
            <span>Checking API...</span>
          </div>
        ) : isConnected ? (
          <div className="flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-[#E8F5EC] border border-[#1A6B3C]/20 text-[#1A6B3C] text-xs font-semibold shadow-xs">
            <span className="w-2 h-2 rounded-full bg-[#1A6B3C] animate-pulse" />
            <span>API connected</span>
            <span className="text-[#1A6B3C]/70 font-normal hidden sm:inline">
              (CNN: {health?.cnn_loaded ? 'Ready' : 'Off'} · Price: {health?.price_models_loaded}/9 · Advisory: {health?.advisory_ready ? 'Ready' : 'Off'})
            </span>
          </div>
        ) : (
          <div className="flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-red-50 border border-red-200 text-red-600 text-xs font-semibold shadow-xs">
            <AlertCircle className="w-3.5 h-3.5 text-red-600" />
            <span>API offline</span>
            <button
              onClick={refreshHealth}
              className="ml-1 text-red-700 underline font-normal hover:text-red-900"
              title="Retry connection"
            >
              Retry
            </button>
          </div>
        )}
      </div>
    </header>
  );
};
