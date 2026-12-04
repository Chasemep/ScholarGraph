import React from 'react'
import { Send, Sparkles, ShieldCheck } from 'lucide-react'
import Button from '../../components/ui/Button'

export default function QueryInput({
  input,
  setInput,
  onSubmit,
  isLoading,
  selectedPaperIds = [],
  chatMode = 'general',
  onChangeChatMode,
}) {
  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      onSubmit(e)
    }
  }

  return (
    <form onSubmit={onSubmit} className="p-4 border-t border-[#27272a] bg-[#09090b]">
      <div className="rounded-2xl bg-[#18181b] border border-[#3f3f46]/80 focus-within:border-[#6366f1] focus-within:ring-2 focus-within:ring-[#6366f1]/25 shadow-[0_8px_30px_rgb(0,0,0,0.45)] transition p-3.5">
        <textarea
          rows={2}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask a question about your papers..."
          disabled={isLoading}
          className="w-full bg-transparent resize-none text-sm text-[#f4f4f5] placeholder-[#a1a1aa] leading-relaxed focus:outline-none min-h-[52px]"
        />
        <div className="flex flex-wrap items-center justify-between gap-2 pt-2 mt-1 border-t border-[#27272a]/80">
          <div className="flex items-center gap-2 flex-wrap">
            {/* 2-Mode Chat Switcher: General vs Paper-Only (Strict Grounded) */}
            {onChangeChatMode && (
              <div
                role="group"
                aria-label="Chat grounding mode"
                className="inline-flex items-center p-0.5 rounded-lg bg-[#09090b] border border-[#27272a]"
              >
                <button
                  type="button"
                  onClick={() => onChangeChatMode('general')}
                  title="General Mode: Answers any question using your papers when relevant, and highlights ungrounded general knowledge in amber."
                  className={`px-2 py-1 rounded-md text-[11px] font-medium flex items-center gap-1 transition cursor-pointer ${
                    chatMode === 'general'
                      ? 'bg-amber-500/20 text-amber-200 border border-amber-500/40'
                      : 'text-[#a1a1aa] hover:text-[#f4f4f5] border border-transparent'
                  }`}
                >
                  <Sparkles className="w-3 h-3" />
                  <span>General</span>
                </button>
                <button
                  type="button"
                  onClick={() => onChangeChatMode('grounded')}
                  title="Paper-Only Mode: Strictly grounded in your uploaded PDFs only — zero ungrounded information. Recommended for direct extraction from papers."
                  className={`px-2 py-1 rounded-md text-[11px] font-medium flex items-center gap-1 transition cursor-pointer ${
                    chatMode === 'grounded'
                      ? 'bg-emerald-500/20 text-emerald-200 border border-emerald-500/40'
                      : 'text-[#a1a1aa] hover:text-[#f4f4f5] border border-transparent'
                  }`}
                >
                  <ShieldCheck className="w-3 h-3" />
                  <span>Paper-Only</span>
                </button>
              </div>
            )}

            {selectedPaperIds && selectedPaperIds.length > 0 && (
              <span className="text-[11px] px-2 py-0.5 rounded-md bg-[#6366f1]/15 text-[#818cf8] border border-[#6366f1]/30 font-medium">
                {selectedPaperIds.length} paper(s)
              </span>
            )}
          </div>
          <Button
            type="submit"
            disabled={isLoading || !input.trim()}
            variant="primary"
            size="sm"
            className="flex items-center gap-1.5"
          >
            <Send className="w-3.5 h-3.5" />
            <span>Ask</span>
          </Button>
        </div>
      </div>
    </form>
  )
}

