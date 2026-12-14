import React, { useState } from 'react';
import { 
  useApp, 
  SUPPORTED_CROPS, 
  SupportedCrop, 
  LANGUAGES, 
  LanguageCode, 
  FarmProfileData 
} from '../../context/AppContext';
import { 
  Save, 
  CheckCircle2, 
  ShieldCheck, 
  HardDriveDownload, 
  User, 
  MapPin, 
  Sprout, 
  Layers 
} from 'lucide-react';

export const FarmProfile: React.FC = () => {
  const { farmProfile, saveFarmProfile } = useApp();

  const [formData, setFormData] = useState<FarmProfileData>(farmProfile);
  const [savedSuccess, setSavedSuccess] = useState<boolean>(false);

  // Compute completeness score
  const calculateCompleteness = () => {
    let score = 0;
    const totalFields = 8;

    if (formData.farmerName.trim()) score += 1;
    if (formData.village.trim()) score += 1;
    if (formData.district.trim()) score += 1;
    if (formData.state.trim()) score += 1;
    if (formData.primaryCrops.length > 0) score += 1;
    if (formData.soilType) score += 1;
    if (formData.farmSizeAcres.trim()) score += 1;
    if (formData.preferredLanguage) score += 1;

    return Math.round((score / totalFields) * 100);
  };

  const completeness = calculateCompleteness();

  const handleCropToggle = (crop: SupportedCrop) => {
    setFormData((prev) => {
      const exists = prev.primaryCrops.includes(crop);
      const updatedCrops = exists
        ? prev.primaryCrops.filter((c) => c !== crop)
        : [...prev.primaryCrops, crop];
      return { ...prev, primaryCrops: updatedCrops };
    });
    setSavedSuccess(false);
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    saveFarmProfile(formData);
    setSavedSuccess(true);
    setTimeout(() => setSavedSuccess(false), 4000);
  };

  return (
    <div className="max-w-3xl mx-auto space-y-6">
      {/* Header and Completeness Bar */}
      <div className="bg-white rounded-[16px] p-6 shadow-soft border border-[#E5E5E0] space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 className="text-xl font-bold text-[#1C1C1E]">
              Farm Profile & Preferences
            </h2>
            <p className="text-xs text-[#6E6E73] mt-0.5">
              Personalize your agricultural advisory and price intelligence.
            </p>
          </div>
          <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-[#E8F5EC] border border-[#1A6B3C]/20 text-[#1A6B3C] text-xs font-semibold self-start sm:self-auto">
            <ShieldCheck className="w-4 h-4 text-[#1A6B3C]" />
            <span>Stored only in this browser</span>
          </div>
        </div>

        {/* Completeness Bar */}
        <div className="pt-2">
          <div className="flex justify-between items-center text-xs mb-1.5">
            <span className="font-semibold text-[#1C1C1E]">Profile Completeness</span>
            <span className="font-mono font-bold text-[#1A6B3C]">{completeness}%</span>
          </div>
          <div className="w-full bg-[#FAFAF8] rounded-full h-2.5 overflow-hidden border border-[#E5E5E0]">
            <div
              className="h-full bg-gradient-to-r from-[#1A6B3C] to-[#F5A623] rounded-full transition-all duration-500"
              style={{ width: `${completeness}%` }}
            />
          </div>
        </div>
      </div>

      {/* Main Profile Form */}
      <form onSubmit={handleSubmit} className="bg-white rounded-[16px] p-6 shadow-soft border border-[#E5E5E0] space-y-6">
        {/* Section 1: Farmer & Location */}
        <div className="space-y-4">
          <h3 className="text-sm font-bold text-[#1C1C1E] uppercase tracking-wider flex items-center gap-2 pb-2 border-b border-[#E5E5E0]">
            <User className="w-4 h-4 text-[#1A6B3C]" />
            <span>Farmer Information & Location</span>
          </h3>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-semibold text-[#1C1C1E] mb-1.5">
                Farmer Name
              </label>
              <input
                type="text"
                value={formData.farmerName}
                onChange={(e) => {
                  setFormData({ ...formData, farmerName: e.target.value });
                  setSavedSuccess(false);
                }}
                placeholder="e.g. Ramesh Kumar"
                className="w-full bg-[#FAFAF8] border border-[#D1D1D6] rounded-xl px-3.5 py-2 text-sm text-[#1C1C1E] focus:outline-none focus:ring-2 focus:ring-[#1A6B3C]"
              />
            </div>

            <div>
              <label className="block text-xs font-semibold text-[#1C1C1E] mb-1.5">
                Village / Town
              </label>
              <input
                type="text"
                value={formData.village}
                onChange={(e) => {
                  setFormData({ ...formData, village: e.target.value });
                  setSavedSuccess(false);
                }}
                placeholder="e.g. Pollachi"
                className="w-full bg-[#FAFAF8] border border-[#D1D1D6] rounded-xl px-3.5 py-2 text-sm text-[#1C1C1E] focus:outline-none focus:ring-2 focus:ring-[#1A6B3C]"
              />
            </div>

            <div>
              <label className="block text-xs font-semibold text-[#1C1C1E] mb-1.5">
                District
              </label>
              <input
                type="text"
                value={formData.district}
                onChange={(e) => {
                  setFormData({ ...formData, district: e.target.value });
                  setSavedSuccess(false);
                }}
                placeholder="e.g. Coimbatore"
                className="w-full bg-[#FAFAF8] border border-[#D1D1D6] rounded-xl px-3.5 py-2 text-sm text-[#1C1C1E] focus:outline-none focus:ring-2 focus:ring-[#1A6B3C]"
              />
            </div>

            <div>
              <label className="block text-xs font-semibold text-[#1C1C1E] mb-1.5">
                State
              </label>
              <input
                type="text"
                value={formData.state}
                onChange={(e) => {
                  setFormData({ ...formData, state: e.target.value });
                  setSavedSuccess(false);
                }}
                className="w-full bg-[#FAFAF8] border border-[#D1D1D6] rounded-xl px-3.5 py-2 text-sm text-[#1C1C1E] focus:outline-none focus:ring-2 focus:ring-[#1A6B3C]"
              />
            </div>
          </div>
        </div>

        {/* Section 2: Farm Specifications */}
        <div className="space-y-4">
          <h3 className="text-sm font-bold text-[#1C1C1E] uppercase tracking-wider flex items-center gap-2 pb-2 border-b border-[#E5E5E0]">
            <Sprout className="w-4 h-4 text-[#1A6B3C]" />
            <span>Crops & Soil</span>
          </h3>

          <div>
            <label className="block text-xs font-semibold text-[#1C1C1E] mb-2">
              Primary Crops (Multi-select)
            </label>
            <div className="flex flex-wrap gap-2">
              {SUPPORTED_CROPS.map((crop) => {
                const isSelected = formData.primaryCrops.includes(crop);
                return (
                  <button
                    key={crop}
                    type="button"
                    onClick={() => handleCropToggle(crop)}
                    className={`px-3 py-1.5 rounded-xl text-xs font-medium capitalize transition-all cursor-pointer ${
                      isSelected
                        ? 'bg-[#1A6B3C] text-white border border-[#1A6B3C] shadow-xs'
                        : 'bg-[#FAFAF8] text-[#1C1C1E] border border-[#D1D1D6] hover:border-[#1A6B3C]'
                    }`}
                  >
                    {crop} {isSelected ? '✓' : '+'}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-2">
            <div>
              <label className="block text-xs font-semibold text-[#1C1C1E] mb-1.5">
                Soil Type
              </label>
              <select
                value={formData.soilType}
                onChange={(e) => {
                  setFormData({ ...formData, soilType: e.target.value as any });
                  setSavedSuccess(false);
                }}
                className="w-full bg-[#FAFAF8] border border-[#D1D1D6] rounded-xl px-3.5 py-2 text-sm text-[#1C1C1E] focus:outline-none focus:ring-2 focus:ring-[#1A6B3C] cursor-pointer"
              >
                <option value="">Select soil classification</option>
                <option value="red">Red Soil</option>
                <option value="black">Black Soil (Regur)</option>
                <option value="alluvial">Alluvial Soil</option>
                <option value="sandy loam">Sandy Loam</option>
                <option value="other">Other / Mixed</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold text-[#1C1C1E] mb-1.5">
                Farm Size (Acres)
              </label>
              <input
                type="number"
                step="0.1"
                min="0"
                value={formData.farmSizeAcres}
                onChange={(e) => {
                  setFormData({ ...formData, farmSizeAcres: e.target.value });
                  setSavedSuccess(false);
                }}
                placeholder="e.g. 3.5"
                className="w-full bg-[#FAFAF8] border border-[#D1D1D6] rounded-xl px-3.5 py-2 text-sm text-[#1C1C1E] focus:outline-none focus:ring-2 focus:ring-[#1A6B3C]"
              />
            </div>
          </div>
        </div>

        {/* Section 3: Advisory Language */}
        <div className="space-y-4">
          <h3 className="text-sm font-bold text-[#1C1C1E] uppercase tracking-wider flex items-center gap-2 pb-2 border-b border-[#E5E5E0]">
            <Layers className="w-4 h-4 text-[#1A6B3C]" />
            <span>Preferred Communication Language</span>
          </h3>

          <div>
            <label className="block text-xs font-semibold text-[#1C1C1E] mb-1.5">
              Preferred Language
            </label>
            <select
              value={formData.preferredLanguage}
              onChange={(e) => {
                setFormData({ ...formData, preferredLanguage: e.target.value as LanguageCode });
                setSavedSuccess(false);
              }}
              className="w-full sm:w-1/2 bg-[#FAFAF8] border border-[#D1D1D6] rounded-xl px-3.5 py-2 text-sm text-[#1C1C1E] focus:outline-none focus:ring-2 focus:ring-[#1A6B3C] cursor-pointer"
            >
              {LANGUAGES.map((lang) => (
                <option key={lang.code} value={lang.code}>
                  {lang.label} ({lang.nativeLabel})
                </option>
              ))}
            </select>
            <p className="text-[11px] text-[#6E6E73] mt-1">
              Saving updates both this profile and the global app language.
            </p>
          </div>
        </div>

        {/* Save Button & Confirmation */}
        <div className="pt-4 border-t border-[#E5E5E0] flex flex-col sm:flex-row items-center justify-between gap-4">
          <button
            type="submit"
            className="w-full sm:w-auto inline-flex items-center justify-center gap-2 px-6 py-2.5 rounded-xl bg-[#1A6B3C] hover:bg-[#13512D] text-white font-medium text-sm shadow-sm transition-colors cursor-pointer"
          >
            <Save className="w-4 h-4 text-[#F5A623]" />
            <span>Save Profile Changes</span>
          </button>

          {savedSuccess && (
            <div className="flex items-center gap-2 text-xs font-semibold text-[#1A6B3C] bg-[#E8F5EC] px-3.5 py-1.5 rounded-full border border-[#1A6B3C]/20 animate-fade-in">
              <CheckCircle2 className="w-4 h-4 text-[#1A6B3C]" />
              <span>Profile successfully saved to browser storage!</span>
            </div>
          )}
        </div>
      </form>
    </div>
  );
};
