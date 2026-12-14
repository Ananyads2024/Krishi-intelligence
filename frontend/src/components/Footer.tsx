import React from 'react';

export const Footer: React.FC = () => {
  return (
    <footer className="mt-auto py-4 px-4 md:px-8 border-t border-[#E5E5E0] bg-[#FAFAF8] text-center">
      <p className="text-xs text-[#6E6E73] max-w-4xl mx-auto leading-relaxed">
        Prototype. Advice is based on the TNAU Crop Production Guides (Tamil Nadu, 2020). Confirm doses and chemicals with your local agriculture officer.
      </p>
    </footer>
  );
};
