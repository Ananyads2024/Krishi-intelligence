import React, { useState } from 'react';
import { useApp } from './context/AppContext';
import { Sidebar } from './components/Sidebar';
import { TopBar } from './components/TopBar';
import { Footer } from './components/Footer';
import { DiseaseDetector } from './components/tabs/DiseaseDetector';
import { PriceForecast } from './components/tabs/PriceForecast';
import { AdvisoryChat } from './components/tabs/AdvisoryChat';
import { FarmProfile } from './components/tabs/FarmProfile';

export const App: React.FC = () => {
  const { activeTab } = useApp();
  const [mobileOpen, setMobileOpen] = useState<boolean>(false);

  const renderActiveTab = () => {
    switch (activeTab) {
      case 'disease':
        return <DiseaseDetector />;
      case 'price':
        return <PriceForecast />;
      case 'advisory':
        return <AdvisoryChat />;
      case 'profile':
        return <FarmProfile />;
      default:
        return <DiseaseDetector />;
    }
  };

  return (
    <div className="min-h-screen bg-[#FAFAF8] text-[#1C1C1E] flex flex-col antialiased">
      {/* Sidebar (fixed on desktop, drawer on mobile) */}
      <Sidebar mobileOpen={mobileOpen} setMobileOpen={setMobileOpen} />

      {/* Main Content Area (offset by 240px on md screens) */}
      <div className="flex-1 flex flex-col md:pl-[240px] transition-all">
        {/* Top Bar with API Health */}
        <TopBar onMenuClick={() => setMobileOpen(true)} />

        {/* Dynamic Tab Body */}
        <main className="flex-1 p-4 md:p-8 overflow-x-hidden">
          {renderActiveTab()}
        </main>

        {/* Global Footer */}
        <Footer />
      </div>
    </div>
  );
};

export default App;
