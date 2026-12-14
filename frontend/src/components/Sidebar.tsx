import React from 'react';
import { useApp, LANGUAGES, LanguageCode } from '../context/AppContext';
import { 
  ScanSearch, 
  TrendingUp, 
  MessageSquareText, 
  UserSquare2, 
  Globe2, 
  X
} from 'lucide-react';

interface SidebarProps {
  mobileOpen: boolean;
  setMobileOpen: (open: boolean) => void;
}

export const Sidebar: React.FC<SidebarProps> = ({ mobileOpen, setMobileOpen }) => {
  const { activeTab, setActiveTab, language, setLanguage } = useApp();

  const navItems = [
    {
      id: 'disease',
      label: 'Disease Detector',
      icon: ScanSearch,
    },
    {
      id: 'price',
      label: 'Price Forecast',
      icon: TrendingUp,
    },
    {
      id: 'advisory',
      label: 'Advisory Chat',
      icon: MessageSquareText,
    },
    {
      id: 'profile',
      label: 'Farm Profile',
      icon: UserSquare2,
    },
  ];

  return (
    <>
      {/* Mobile backdrop */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/50 md:hidden"
          onClick={() => setMobileOpen(false)}
        />
      )}

      {/* Sidebar container */}
      <aside
        className={`fixed top-0 bottom-0 left-0 z-50 w-[240px] bg-[#1A6B3C] text-white flex flex-col justify-between transition-transform duration-200 ease-in-out md:translate-x-0 ${
          mobileOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        {/* Brand Header */}
        <div className="p-5 border-b border-[#23884D]/40">
          <div className="flex items-center justify-between">
            <div>
              <h1 className="text-lg font-bold tracking-wider text-white font-sans">
                KRISHI-INTELLIGENCE
              </h1>
              <p className="text-xs text-white/70 mt-0.5 tracking-wide">
                AI farm advisory prototype
              </p>
            </div>
            <button
              onClick={() => setMobileOpen(false)}
              className="md:hidden text-white/80 hover:text-white p-1"
              aria-label="Close navigation"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>

        {/* Navigation Items */}
        <nav className="flex-1 py-4 px-2 space-y-1.5 overflow-y-auto" aria-label="Main Navigation">
          {navItems.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;

            return (
              <button
                key={item.id}
                onClick={() => {
                  setActiveTab(item.id);
                  setMobileOpen(false);
                }}
                className={`w-full flex items-center gap-3.5 px-3.5 py-3 text-sm font-medium rounded-r-lg transition-all text-left ${
                  isActive
                    ? 'bg-[#13512D] text-white border-l-4 border-[#F5A623] shadow-sm'
                    : 'text-white/85 hover:bg-[#23884D]/50 hover:text-white border-l-4 border-transparent'
                }`}
              >
                <Icon
                  className={`w-4 h-4 shrink-0 ${
                    isActive ? 'text-[#F5A623]' : 'text-white/70'
                  }`}
                />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Shared Language Selector */}
        <div className="p-4 border-t border-[#23884D]/40 bg-[#13512D]/40">
          <div className="flex items-center gap-2 mb-2 text-xs font-medium text-white/80">
            <Globe2 className="w-3.5 h-3.5 text-[#F5A623]" />
            <span>App Language</span>
          </div>
          <select
            value={language}
            onChange={(e) => setLanguage(e.target.value as LanguageCode)}
            className="w-full bg-[#13512D] text-white text-xs rounded-lg px-2.5 py-2 border border-[#23884D] focus:outline-none focus:ring-1 focus:ring-[#F5A623] cursor-pointer"
            aria-label="Select app language"
          >
            {LANGUAGES.map((lang) => (
              <option key={lang.code} value={lang.code} className="bg-[#13512D] text-white">
                {lang.label} ({lang.nativeLabel})
              </option>
            ))}
          </select>
        </div>
      </aside>
    </>
  );
};
