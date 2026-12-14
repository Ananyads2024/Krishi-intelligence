import React, { useState, useEffect, useRef } from 'react';
import { useApp, SUPPORTED_CROPS } from '../../context/AppContext';
import { advisoryChat, SourceItem } from '../../api/client';
import { 
  Send, 
  Bot, 
  User, 
  HelpCircle, 
  AlertCircle, 
  CheckCircle, 
  Loader2, 
  Sparkles 
} from 'lucide-react';

interface ChatMessage {
  id: string;
  sender: 'farmer' | 'assistant';
  text: string;
  crop?: string | null;
  refused?: boolean;
  refusal_reason?: string | null;
  sources?: SourceItem[];
  disclaimer?: string;
  timestamp: string;
}

const EXAMPLE_QUESTIONS = [
  'Which variety and seed rate for tomato?',
  'What fertilizer dose for wheat?',
  'How should ripe tomatoes be stored?',
  'How to control late blight in potato?',
];

export const AdvisoryChat: React.FC = () => {
  const { language, farmProfile } = useApp();
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [inputText, setInputText] = useState<string>('');
  const [selectedCrop, setSelectedCrop] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Auto pre-select from farm profile's first primary crop if saved
  useEffect(() => {
    if (farmProfile.primaryCrops && farmProfile.primaryCrops.length > 0 && !selectedCrop) {
      setSelectedCrop(farmProfile.primaryCrops[0]);
    }
  }, [farmProfile.primaryCrops]);

  // Scroll to bottom when messages update
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  const handleSend = async (questionToSend?: string) => {
    const q = (questionToSend || inputText).trim();
    if (!q || loading) return;

    if (q.length > 500) {
      setErrorMessage('Question exceeds the 500 character limit.');
      return;
    }

    setErrorMessage(null);

    const userMessage: ChatMessage = {
      id: Date.now().toString(),
      sender: 'farmer',
      text: q,
      crop: selectedCrop || null,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    };

    setMessages((prev) => [...prev, userMessage]);
    setInputText('');
    setLoading(true);

    try {
      const response = await advisoryChat({
        question: q,
        crop: selectedCrop || undefined,
        language: language,
      });

      const assistantMessage: ChatMessage = {
        id: (Date.now() + 1).toString(),
        sender: 'assistant',
        text: response.answer,
        crop: response.crop,
        refused: response.refused,
        refusal_reason: response.refusal_reason,
        sources: response.sources,
        disclaimer: response.disclaimer,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      };

      setMessages((prev) => [...prev, assistantMessage]);
    } catch (err: any) {
      const friendlyError = err.message || 'We encountered an issue retrieving agronomic advice. Please try again.';
      setErrorMessage(friendlyError);

      const errorMessageObj: ChatMessage = {
        id: (Date.now() + 1).toString(),
        sender: 'assistant',
        text: friendlyError,
        refused: true,
        refusal_reason: 'error',
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      };
      setMessages((prev) => [...prev, errorMessageObj]);
    } finally {
      setLoading(false);
    }
  };

  const getRefusalHint = (reason?: string | null) => {
    if (reason === 'crop_not_specified_or_unsupported') {
      return 'Supported crops: tomato, onion, potato, wheat, rice, maize, chilli, cotton, groundnut.';
    }
    if (reason === 'no_storage_information' || reason === 'not_in_knowledge_base') {
      return 'This guide does not cover that; please ask your local agriculture officer.';
    }
    return null;
  };

  // Render markdown bold and line breaks safely
  const renderFormattedText = (text: string) => {
    return text.split('\n').map((line, lIdx) => {
      const parts = line.split(/(\*\*.*?\*\*)/g);
      return (
        <p key={lIdx} className="mb-1.5 last:mb-0">
          {parts.map((p, pIdx) => {
            if (p.startsWith('**') && p.endsWith('**')) {
              return (
                <strong key={pIdx} className="font-semibold text-inherit">
                  {p.slice(2, -2)}
                </strong>
              );
            }
            return <span key={pIdx}>{p}</span>;
          })}
        </p>
      );
    });
  };

  return (
    <div className="max-w-4xl mx-auto flex flex-col h-[calc(100vh-170px)] min-h-[550px] space-y-4">
      {/* Top Header & Crop Filter */}
      <div className="bg-white rounded-[16px] p-4 shadow-soft border border-[#E5E5E0] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-bold text-[#1C1C1E]">
            Grounded Agronomic Chatbot
          </h2>
          <p className="text-xs text-[#6E6E73]">
            Curated answers grounded exclusively in TNAU Crop Production Guides.
          </p>
        </div>

        {/* Optional Crop Dropdown */}
        <div className="flex items-center gap-2">
          <label htmlFor="advisory-crop" className="text-xs font-semibold text-[#1C1C1E] whitespace-nowrap">
            Focus Crop:
          </label>
          <select
            id="advisory-crop"
            value={selectedCrop}
            onChange={(e) => setSelectedCrop(e.target.value)}
            className="bg-[#FAFAF8] border border-[#D1D1D6] text-[#1C1C1E] text-xs font-medium rounded-xl px-3 py-1.5 shadow-xs focus:outline-none focus:ring-2 focus:ring-[#1A6B3C] cursor-pointer capitalize"
          >
            <option value="">Auto-detect from my question</option>
            {SUPPORTED_CROPS.map((c) => (
              <option key={c} value={c} className="capitalize">
                {c}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Chat Messages Area */}
      <div className="flex-1 bg-white rounded-[16px] p-4 md:p-6 shadow-soft border border-[#E5E5E0] overflow-y-auto space-y-4">
        {messages.length === 0 ? (
          <div className="h-full flex flex-col items-center justify-center text-center p-6 space-y-4">
            <div className="w-12 h-12 rounded-full bg-[#1A6B3C]/10 flex items-center justify-center text-[#1A6B3C]">
              <Bot className="w-6 h-6" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-[#1C1C1E]">
                Welcome to Krishi Advisory
              </h3>
              <p className="text-xs text-[#6E6E73] max-w-md mt-1">
                Ask questions regarding seed rates, fertilizer doses, pest and disease controls, or storage practices for supported crops.
              </p>
            </div>

            {/* Example Questions Grid */}
            <div className="w-full max-w-lg pt-2">
              <span className="text-[11px] font-semibold text-[#6E6E73] uppercase tracking-wider block mb-2.5">
                Suggested Questions
              </span>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-left">
                {EXAMPLE_QUESTIONS.map((q, idx) => (
                  <button
                    key={idx}
                    onClick={() => handleSend(q)}
                    className="p-2.5 rounded-xl border border-[#E5E5E0] bg-[#FAFAF8] hover:border-[#1A6B3C] hover:bg-[#E8F5EC]/40 text-xs font-medium text-[#1C1C1E] transition-all text-left flex items-start gap-2 group cursor-pointer"
                  >
                    <Sparkles className="w-3.5 h-3.5 text-[#F5A623] shrink-0 mt-0.5 group-hover:scale-110 transition-transform" />
                    <span>{q}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          messages.map((msg) => {
            const isFarmer = msg.sender === 'farmer';

            if (isFarmer) {
              return (
                <div key={msg.id} className="flex justify-end">
                  <div className="max-w-[80%] md:max-w-[70%] bg-[#F5A623] text-white rounded-2xl rounded-tr-none px-4 py-3 shadow-xs space-y-1">
                    <p className="text-sm leading-relaxed whitespace-pre-wrap">
                      {msg.text}
                    </p>
                    <div className="text-[10px] text-white/80 text-right">
                      {msg.timestamp}
                    </div>
                  </div>
                </div>
              );
            }

            // Assistant Message
            const hint = getRefusalHint(msg.refusal_reason);

            return (
              <div key={msg.id} className="flex justify-start">
                <div
                  className={`max-w-[85%] md:max-w-[80%] rounded-2xl rounded-tl-none p-4 space-y-3 shadow-soft ${
                    msg.refused
                      ? 'bg-amber-50/90 border-l-4 border-[#F5A623] text-amber-950'
                      : 'bg-white border-l-4 border-[#1A6B3C] border border-[#E5E5E0] text-[#1C1C1E]'
                  }`}
                >
                  <div className="flex items-center justify-between pb-1 border-b border-black/5 text-[11px]">
                    <span className="font-bold flex items-center gap-1.5 text-[#1A6B3C]">
                      <Bot className="w-3.5 h-3.5 text-[#1A6B3C]" />
                      <span>Krishi Advisory</span>
                    </span>
                    <span className="text-[#6E6E73]">{msg.timestamp}</span>
                  </div>

                  {/* Body */}
                  <div className="text-sm leading-relaxed">
                    {renderFormattedText(msg.text)}
                  </div>

                  {/* Friendly Refusal Hint */}
                  {msg.refused && hint && (
                    <div className="p-2.5 rounded-lg bg-amber-100/60 border border-amber-200 text-xs text-amber-900 font-medium">
                      {hint}
                    </div>
                  )}

                  {/* Source Chips */}
                  {msg.sources && msg.sources.length > 0 && (
                    <div className="pt-2 border-t border-black/5">
                      <span className="text-[11px] font-semibold text-[#6E6E73] block mb-1.5">
                        Source Passages:
                      </span>
                      <div className="flex flex-wrap gap-1.5">
                        {msg.sources.map((src, sIdx) => (
                          <span
                            key={sIdx}
                            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[#FAFAF8] border border-[#E5E5E0] text-[10px] font-medium text-[#1C1C1E]"
                            title={`Relevance score: ${src.score}`}
                          >
                            <span className="font-bold text-[#1A6B3C]">{src.label}</span>
                            <span>·</span>
                            <span className="truncate max-w-[120px]">{src.source}</span>
                            <span>·</span>
                            <span>p. {src.pages}</span>
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Disclaimer */}
                  {msg.disclaimer && (
                    <div className="text-[10px] text-[#6E6E73] italic pt-1 border-t border-black/5">
                      {msg.disclaimer}
                    </div>
                  )}
                </div>
              </div>
            );
          })
        )}

        {/* Typing Dots Indicator */}
        {loading && (
          <div className="flex justify-start">
            <div className="bg-white border-l-4 border-[#1A6B3C] border border-[#E5E5E0] rounded-2xl rounded-tl-none px-4 py-3 shadow-soft flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-[#1A6B3C] animate-bounce" />
              <span className="w-2 h-2 rounded-full bg-[#1A6B3C] animate-bounce [animation-delay:0.2s]" />
              <span className="w-2 h-2 rounded-full bg-[#1A6B3C] animate-bounce [animation-delay:0.4s]" />
              <span className="text-xs text-[#6E6E73] font-medium ml-2">Consulting TNAU Guide...</span>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Example Question Chips Bar */}
      {messages.length > 0 && (
        <div className="flex items-center gap-1.5 overflow-x-auto pb-1 text-xs no-scrollbar">
          <span className="text-[#6E6E73] text-[11px] whitespace-nowrap font-medium">Try:</span>
          {EXAMPLE_QUESTIONS.map((q, idx) => (
            <button
              key={idx}
              onClick={() => handleSend(q)}
              className="px-2.5 py-1 rounded-full bg-white border border-[#E5E5E0] hover:border-[#1A6B3C] text-[11px] font-medium text-[#1C1C1E] whitespace-nowrap shadow-2xs hover:bg-[#E8F5EC]/30 cursor-pointer"
            >
              {q}
            </button>
          ))}
        </div>
      )}

      {/* Input Area */}
      <div className="bg-white rounded-[16px] p-3 shadow-soft border border-[#E5E5E0]">
        <div className="flex items-end gap-2">
          <textarea
            value={inputText}
            onChange={(e) => {
              if (e.target.value.length <= 500) {
                setInputText(e.target.value);
              }
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                handleSend();
              }
            }}
            placeholder="Ask a question about crop management, diseases, doses or practices..."
            rows={2}
            className="flex-1 resize-none bg-transparent text-sm text-[#1C1C1E] placeholder:text-[#6E6E73]/70 focus:outline-none p-1.5"
          />
          <div className="flex flex-col items-end gap-1.5 shrink-0">
            <span className="text-[10px] text-[#6E6E73] font-mono">
              {inputText.length}/500
            </span>
            <button
              onClick={() => handleSend()}
              disabled={!inputText.trim() || loading}
              className="p-2.5 rounded-xl bg-[#1A6B3C] hover:bg-[#13512D] text-white disabled:opacity-40 transition-colors shadow-xs cursor-pointer"
              aria-label="Send message"
            >
              <Send className="w-4 h-4 text-[#F5A623]" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
