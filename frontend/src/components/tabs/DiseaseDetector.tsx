import React, { useState, useRef, useEffect } from 'react';
import { useApp } from '../../context/AppContext';
import { 
  predictDisease, 
  advisoryChat, 
  DiseasePredictResponse, 
  AdvisoryChatResponse 
} from '../../api/client';
import { 
  UploadCloud, 
  AlertTriangle, 
  CheckCircle2, 
  FileText, 
  Loader2, 
  RotateCcw,
  Sparkles,
  ShieldAlert
} from 'lucide-react';

export const DiseaseDetector: React.FC = () => {
  const { language } = useApp();
  const [dragActive, setDragActive] = useState<boolean>(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState<string | null>(null);
  
  // Loading and error states
  const [predicting, setPredicting] = useState<boolean>(false);
  const [predictError, setPredictError] = useState<string | null>(null);
  const [result, setResult] = useState<DiseasePredictResponse | null>(null);

  // Advisory state
  const [advisoryLoading, setAdvisoryLoading] = useState<boolean>(false);
  const [advisoryResult, setAdvisoryResult] = useState<AdvisoryChatResponse | null>(null);
  const [advisoryError, setAdvisoryError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);

  // Helper to format class name: replace '___' and '_' with spaces
  const formatClassName = (name: string) => {
    return name.replace(/___/g, ' - ').replace(/_/g, ' ');
  };

  // Check if class is healthy
  const isHealthyClass = (className: string) => {
    return className.toLowerCase().includes('healthy');
  };

  // Check if crop prefix is supported for advisory (Tomato, Potato, Corn_(maize))
  const isCropSupportedForAdvisory = (className: string) => {
    return (
      className.startsWith('Tomato') ||
      className.startsWith('Potato') ||
      className.startsWith('Corn_(maize)')
    );
  };

  const handleFileSelect = (file: File) => {
    setPredictError(null);
    setResult(null);
    setAdvisoryResult(null);
    setAdvisoryError(null);

    // Validate size (max 10 MB)
    if (file.size > 10 * 1024 * 1024) {
      setPredictError('Image file size exceeds 10 MB. Please choose a smaller image.');
      return;
    }

    // Validate type (JPG or PNG)
    if (!file.type.match(/^image\/(jpeg|png)$/i) && !file.name.match(/\.(jpe?g|png)$/i)) {
      setPredictError('Only JPG and PNG images are supported.');
      return;
    }

    setSelectedFile(file);
    const reader = new FileReader();
    reader.onload = (e) => {
      setImagePreview(e.target?.result as string);
    };
    reader.readAsDataURL(file);
  };

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  };

  const handleClear = () => {
    setSelectedFile(null);
    setImagePreview(null);
    setResult(null);
    setPredictError(null);
    setAdvisoryResult(null);
    setAdvisoryError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  // Submit image for diagnosis
  const handleAnalyze = async () => {
    if (!imagePreview) return;

    setPredicting(true);
    setPredictError(null);
    setResult(null);
    setAdvisoryResult(null);
    setAdvisoryError(null);

    try {
      const predRes = await predictDisease(imagePreview);
      setResult(predRes);

      // Check top-1 prediction
      if (predRes.predictions && predRes.predictions.length > 0) {
        const top1 = predRes.predictions[0].class_name;
        if (!isHealthyClass(top1) && isCropSupportedForAdvisory(top1)) {
          // Automatically call advisory endpoint
          fetchAdvisory(top1);
        }
      }
    } catch (err: any) {
      setPredictError(err.message || 'Failed to analyze crop leaf image.');
    } finally {
      setPredicting(false);
    }
  };

  // Fetch advisory for the top-1 disease
  const fetchAdvisory = async (diseaseClass: string) => {
    setAdvisoryLoading(true);
    setAdvisoryError(null);
    try {
      const advRes = await advisoryChat({
        disease_class: diseaseClass,
        language: language,
      });
      setAdvisoryResult(advRes);
    } catch (err: any) {
      setAdvisoryError(err.message || 'Unable to retrieve agronomic advisory for this disease.');
    } finally {
      setAdvisoryLoading(false);
    }
  };

  // Re-fetch advisory if global language changes and we already have a top-1 diagnosis
  useEffect(() => {
    if (result && result.predictions && result.predictions.length > 0) {
      const top1 = result.predictions[0].class_name;
      if (!isHealthyClass(top1) && isCropSupportedForAdvisory(top1)) {
        fetchAdvisory(top1);
      }
    }
  }, [language]);

  const top1Class = result?.predictions?.[0]?.class_name;
  const isHealthy = top1Class ? isHealthyClass(top1Class) : false;
  const isSupportedCrop = top1Class ? isCropSupportedForAdvisory(top1Class) : false;

  return (
    <div className="space-y-6 max-w-5xl mx-auto">
      {/* Intro Header */}
      <div>
        <h2 className="text-xl font-bold text-[#1C1C1E]">Crop Leaf Disease Diagnosis</h2>
        <p className="text-sm text-[#6E6E73] mt-1">
          Upload a high-resolution photo of a single crop leaf to detect diseases, view Grad-CAM visual attention, and receive official TNAU management protocols.
        </p>
      </div>

      {/* Upload Box Card */}
      <div className="bg-white rounded-[16px] p-6 shadow-soft border border-[#E5E5E0]">
        {!imagePreview ? (
          <div
            onDragEnter={handleDrag}
            onDragLeave={handleDrag}
            onDragOver={handleDrag}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            className={`border-2 border-dashed rounded-[14px] p-8 md:p-12 text-center cursor-pointer transition-colors ${
              dragActive 
                ? 'border-[#1A6B3C] bg-[#E8F5EC]/50' 
                : 'border-[#D1D1D6] hover:border-[#1A6B3C] bg-[#FAFAF8]'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/jpeg,image/png"
              className="hidden"
              onChange={(e) => {
                if (e.target.files && e.target.files[0]) {
                  handleFileSelect(e.target.files[0]);
                }
              }}
            />
            <div className="w-14 h-14 mx-auto rounded-full bg-[#1A6B3C]/10 flex items-center justify-center text-[#1A6B3C] mb-4">
              <UploadCloud className="w-7 h-7" />
            </div>
            <p className="text-base font-semibold text-[#1C1C1E]">
              Click to browse or drag and drop leaf photo
            </p>
            <p className="text-xs text-[#6E6E73] mt-1.5">
              Supports JPG, JPEG, PNG (maximum 10 MB)
            </p>
          </div>
        ) : (
          <div className="space-y-4">
            <div className="flex items-center justify-between pb-3 border-b border-[#E5E5E0]">
              <div className="flex items-center gap-2">
                <FileText className="w-4 h-4 text-[#1A6B3C]" />
                <span className="text-sm font-medium text-[#1C1C1E] truncate max-w-xs md:max-w-md">
                  {selectedFile?.name || 'Uploaded Leaf Image'}
                </span>
                <span className="text-xs text-[#6E6E73]">
                  ({((selectedFile?.size || 0) / (1024 * 1024)).toFixed(2)} MB)
                </span>
              </div>
              <button
                onClick={handleClear}
                className="flex items-center gap-1.5 text-xs text-[#6E6E73] hover:text-[#1C1C1E] px-2.5 py-1 rounded-md hover:bg-black/5"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Replace Image</span>
              </button>
            </div>

            <div className="flex flex-col sm:flex-row items-center justify-between gap-4">
              <div className="w-40 h-40 rounded-[12px] overflow-hidden bg-black/5 border border-[#E5E5E0] shrink-0">
                <img
                  src={imagePreview}
                  alt="Leaf preview"
                  className="w-full h-full object-cover"
                />
              </div>

              <div className="flex-1 w-full flex flex-col justify-center space-y-2">
                <p className="text-sm text-[#6E6E73]">
                  Ready to analyze with KRISHI CNN model. Diagnostic results include top-3 class probabilities and Grad-CAM saliency.
                </p>
                <div>
                  <button
                    onClick={handleAnalyze}
                    disabled={predicting}
                    className="inline-flex items-center gap-2 px-6 py-2.5 rounded-xl bg-[#1A6B3C] hover:bg-[#13512D] text-white font-medium text-sm shadow-sm transition-colors disabled:opacity-50 cursor-pointer"
                  >
                    {predicting ? (
                      <>
                        <Loader2 className="w-4 h-4 animate-spin text-[#F5A623]" />
                        <span>Diagnosing Leaf...</span>
                      </>
                    ) : (
                      <>
                        <Sparkles className="w-4 h-4 text-[#F5A623]" />
                        <span>Run Disease Diagnosis</span>
                      </>
                    )}
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}

        {predictError && (
          <div className="mt-4 p-4 rounded-xl bg-red-50 border border-red-200 text-red-700 text-xs flex items-start gap-2.5">
            <AlertTriangle className="w-4 h-4 shrink-0 text-red-600 mt-0.5" />
            <div className="flex-1">
              <span className="font-semibold">Analysis Failed:</span> {predictError}
            </div>
          </div>
        )}
      </div>

      {/* Results Section */}
      {result && (
        <div className="space-y-6">
          {/* Low Confidence Warning */}
          {result.low_confidence && (
            <div className="p-4 rounded-[16px] bg-amber-50 border border-amber-300 text-amber-900 shadow-soft flex items-start gap-3">
              <ShieldAlert className="w-5 h-5 shrink-0 text-[#F5A623] mt-0.5" />
              <div>
                <p className="font-semibold text-sm text-[#1C1C1E]">
                  Low confidence
                </p>
                <p className="text-xs text-amber-800 mt-0.5">
                  This model only recognises 14 crops from leaf photos; the result may be wrong.
                </p>
              </div>
            </div>
          )}

          {/* Predictions and Grad-CAM Grid */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* Top-3 Predictions Card */}
            <div className="bg-white rounded-[16px] p-6 shadow-soft border border-[#E5E5E0] flex flex-col justify-between">
              <div>
                <h3 className="text-sm font-bold text-[#1C1C1E] uppercase tracking-wider mb-4">
                  Top-3 Predicted Classes
                </h3>
                <div className="space-y-4">
                  {result.predictions.map((item, idx) => {
                    const pct = (item.probability * 100).toFixed(1);
                    const isTop = idx === 0;

                    return (
                      <div key={idx} className="space-y-1.5">
                        <div className="flex justify-between items-baseline text-xs">
                          <span className={`font-semibold capitalize truncate max-w-[220px] ${
                            isTop ? 'text-[#1A6B3C]' : 'text-[#1C1C1E]'
                          }`}>
                            {idx + 1}. {formatClassName(item.class_name)}
                          </span>
                          <span className="font-mono font-medium text-[#1C1C1E]">
                            {pct}%
                          </span>
                        </div>
                        <div className="w-full bg-[#FAFAF8] rounded-full h-2.5 overflow-hidden border border-[#E5E5E0]">
                          <div
                            className={`h-full rounded-full transition-all duration-500 ${
                              isTop ? 'bg-[#1A6B3C]' : 'bg-[#D1D1D6]'
                            }`}
                            style={{ width: `${Math.max(item.probability * 100, 2)}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              <div className="mt-6 pt-4 border-t border-[#E5E5E0] text-xs text-[#6E6E73]">
                Model: KRISHI MobileNetV3 CNN · 38 PlantVillage classes
              </div>
            </div>

            {/* Side-by-side Image & Grad-CAM Card */}
            <div className="bg-white rounded-[16px] p-6 shadow-soft border border-[#E5E5E0]">
              <h3 className="text-sm font-bold text-[#1C1C1E] uppercase tracking-wider mb-4">
                Visual Explanation (Grad-CAM)
              </h3>
              <div className="grid grid-cols-2 gap-3">
                <div className="space-y-1.5 text-center">
                  <div className="aspect-square rounded-xl overflow-hidden bg-black/5 border border-[#E5E5E0]">
                    {imagePreview && (
                      <img
                        src={imagePreview}
                        alt="Original leaf"
                        className="w-full h-full object-cover"
                      />
                    )}
                  </div>
                  <span className="text-[11px] font-medium text-[#6E6E73]">
                    Original Leaf
                  </span>
                </div>
                <div className="space-y-1.5 text-center">
                  <div className="aspect-square rounded-xl overflow-hidden bg-black/5 border border-[#E5E5E0]">
                    {result.heatmap_base64 && (
                      <img
                        src={`data:image/png;base64,${result.heatmap_base64}`}
                        alt="Grad-CAM heatmap"
                        className="w-full h-full object-cover"
                      />
                    )}
                  </div>
                  <span className="text-[11px] font-medium text-[#1A6B3C]">
                    Grad-CAM Heatmap
                  </span>
                </div>
              </div>
              <p className="text-[11px] text-[#6E6E73] mt-3 text-center">
                Warm highlights indicate the regions most responsible for the model's top prediction.
              </p>
            </div>
          </div>

          {/* Automatic Advisory Management Section */}
          <div>
            {isHealthy ? (
              /* Case 1: Healthy Leaf */
              <div className="bg-[#E8F5EC] border border-[#1A6B3C]/30 rounded-[16px] p-6 shadow-soft">
                <div className="flex items-start gap-3.5">
                  <div className="p-2 bg-[#1A6B3C] text-white rounded-xl shrink-0">
                    <CheckCircle2 className="w-5 h-5" />
                  </div>
                  <div>
                    <h3 className="text-base font-bold text-[#1A6B3C]">
                      No disease detected
                    </h3>
                    <p className="text-sm text-[#1C1C1E] mt-1">
                      The leaf sample appears healthy. Maintain standard agronomic practices, balanced irrigation, and routine field scouting.
                    </p>
                  </div>
                </div>
              </div>
            ) : isSupportedCrop ? (
              /* Case 2: Disease on Tomato, Potato or Maize -> Advisory Card */
              <div className="space-y-4">
                {advisoryLoading && (
                  <div className="bg-white rounded-[16px] p-8 shadow-soft border border-[#E5E5E0] text-center">
                    <Loader2 className="w-6 h-6 animate-spin text-[#1A6B3C] mx-auto mb-2" />
                    <p className="text-sm font-medium text-[#1C1C1E]">
                      Retrieving verified management guidance from TNAU Crop Production Guide...
                    </p>
                  </div>
                )}

                {advisoryError && (
                  <div className="p-4 rounded-[16px] bg-red-50 border border-red-200 text-red-700 text-xs flex items-center gap-2.5">
                    <AlertTriangle className="w-4 h-4 shrink-0 text-red-600" />
                    <span>{advisoryError}</span>
                  </div>
                )}

                {advisoryResult && (
                  advisoryResult.specific_guidance === false ? (
                    /* specific_guidance is false -> Amber card with message and no other advice */
                    <div className="bg-amber-50 border border-amber-300 rounded-[16px] p-6 shadow-soft">
                      <div className="flex items-start gap-3">
                        <AlertTriangle className="w-5 h-5 text-[#F5A623] shrink-0 mt-0.5" />
                        <div className="space-y-3">
                          <h3 className="text-base font-bold text-amber-900">
                            Management Notice
                          </h3>
                          <p className="text-sm text-amber-950 leading-relaxed whitespace-pre-line">
                            {advisoryResult.answer}
                          </p>
                          {advisoryResult.disclaimer && (
                            <p className="text-xs text-amber-800/80 pt-2 border-t border-amber-200 italic">
                              {advisoryResult.disclaimer}
                            </p>
                          )}
                        </div>
                      </div>
                    </div>
                  ) : (
                    /* specific_guidance is true / normal -> Recommended management card */
                    <div className="bg-white rounded-[16px] p-6 shadow-soft border border-[#E5E5E0] space-y-4">
                      <div className="flex items-center justify-between pb-3 border-b border-[#E5E5E0]">
                        <h3 className="text-base font-bold text-[#1C1C1E] flex items-center gap-2">
                          <span className="w-2 h-4 rounded-sm bg-[#1A6B3C]" />
                          <span>Recommended management</span>
                        </h3>
                        <span className="text-xs px-2.5 py-1 rounded-full bg-[#E8F5EC] text-[#1A6B3C] font-semibold">
                          TNAU Grounded
                        </span>
                      </div>

                      {/* Advisory Text with markdown bold rendering */}
                      <div className="text-sm text-[#1C1C1E] leading-relaxed whitespace-pre-line">
                        {advisoryResult.answer.split('\n').map((line, lIdx) => {
                          // Simple bold parser for **text**
                          const parts = line.split(/(\*\*.*?\*\*)/g);
                          return (
                            <p key={lIdx} className="mb-2">
                              {parts.map((p, pIdx) => {
                                if (p.startsWith('**') && p.endsWith('**')) {
                                  return (
                                    <strong key={pIdx} className="font-semibold text-[#1C1C1E]">
                                      {p.slice(2, -2)}
                                    </strong>
                                  );
                                }
                                return <span key={pIdx}>{p}</span>;
                              })}
                            </p>
                          );
                        })}
                      </div>

                      {/* Source Chips */}
                      {advisoryResult.sources && advisoryResult.sources.length > 0 && (
                        <div className="pt-3 border-t border-[#E5E5E0]">
                          <span className="text-xs font-semibold text-[#6E6E73] block mb-2">
                            Referenced TNAU Passages:
                          </span>
                          <div className="flex flex-wrap gap-1.5">
                            {advisoryResult.sources.map((src, sIdx) => (
                              <span
                                key={sIdx}
                                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-[#FAFAF8] border border-[#E5E5E0] text-[11px] font-medium text-[#1C1C1E]"
                                title={`Relevance score: ${src.score}`}
                              >
                                <span className="font-semibold text-[#1A6B3C]">{src.label}</span>
                                <span className="text-[#6E6E73]">·</span>
                                <span className="truncate max-w-[140px]">{src.source}</span>
                                <span className="text-[#6E6E73]">·</span>
                                <span className="text-[#6E6E73]">p. {src.pages}</span>
                              </span>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Disclaimer */}
                      {advisoryResult.disclaimer && (
                        <div className="p-3 rounded-xl bg-amber-50/70 border border-amber-200/80 text-xs text-amber-900 leading-normal">
                          <span className="font-semibold">Disclaimer: </span>
                          {advisoryResult.disclaimer}
                        </div>
                      )}
                    </div>
                  )
                )}
              </div>
            ) : (
              /* Case 3: Other crops */
              <div className="bg-[#FAFAF8] border border-[#E5E5E0] rounded-[16px] p-5 shadow-soft text-center">
                <p className="text-sm font-medium text-[#6E6E73]">
                  Advice is available only for tomato, potato and maize leaf diseases.
                </p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
