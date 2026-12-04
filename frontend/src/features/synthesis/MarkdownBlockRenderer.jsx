import React from 'react'
import { renderMathSegment } from '../../utils/mathRenderer'

/**
 * Moves any inline [paper_id, Page X] citations accidentally placed inside $$...$$ display math
 * outside the closing $$ so KaTeX display math never gets split in half by CITATION_REGEX.
 */
function moveCitationsOutsideDisplayMath(rawContent) {
  if (!rawContent || !rawContent.includes('$$')) return rawContent
  const citRe = /\s*\[(?:(?:paper_[a-zA-Z0-9_-]+,\s*)?(?:Pages?|p\.?)\s*\d+(?:\s*[-–,]\s*(?:Pages?|p\.?)?\s*\d+)*\s*;?)+\]/gi
  return rawContent.replace(/\$\$([\s\S]+?)\$\$/g, (full, inner) => {
    const found = inner.match(citRe)
    if (!found) return full
    const cleanInner = inner.replace(citRe, '').trim()
    return `$$\n${cleanInner}\n$$ ${found.map((c) => c.trim()).join(' ')}`
  })
}

/**
 * Normalizes multiline {{ungrounded}}...{{/ungrounded}} blocks so that markdown block
 * splitting (headings, lists, paragraphs) preserves ungrounded highlighting on every line.
 */
function normalizeUngroundedBlocks(rawContent) {
  if (!rawContent) return rawContent
  const mathSafe = moveCitationsOutsideDisplayMath(rawContent)
  if (!mathSafe.includes('{{ungrounded}}')) return mathSafe
  return mathSafe.replace(/\{\{ungrounded\}\}([\s\S]*?)\{\{\/ungrounded\}\}/gi, (_m, inner) => {
    return inner
      .split('\n')
      .map((line) => {
        const trimmed = line.trim()
        if (!trimmed) return line
        // Preserve leading markdown heading or bullet markers outside the inline span
        const prefixMatch = line.match(/^(\s*(?:#{1,4}\s+|[*\-•]\s+|\d+\.\s+))(.*)$/)
        if (prefixMatch) {
          return `${prefixMatch[1]}{{ungrounded}}${prefixMatch[2].trim()}{{/ungrounded}}`
        }
        return `{{ungrounded}}${line}{{/ungrounded}}`
      })
      .join('\n')
  })
}

/**
 * Parses markdown into structured semantic blocks (Headings, Tables, Lists, Rules, Paragraphs)
 * while delegating inline math ($...$, $$...$$), ungrounded spans, and citation tokens to renderers.
 */
export function MarkdownBlockRenderer({
  content = '',
  citations = [],
  onSelectCitation,
  registerPaperId,
}) {
  if (!content) return null

  const hasUngrounded = /\{\{ungrounded\}\}/i.test(content)
  const normalizedContent = normalizeUngroundedBlocks(content)

  // Pre-split the text into raw line groups
  const lines = normalizedContent.split('\n')
  const blocks = []
  let i = 0

  while (i < lines.length) {
    const line = lines[i]
    const trimmed = line.trim()

    // 1. Blank line -> skip
    if (!trimmed) {
      i++
      continue
    }

    // 2. Horizontal rule: --- or ***
    if (/^(\-{3,}|\*{3,})$/.test(trimmed)) {
      blocks.push({ type: 'hr' })
      i++
      continue
    }

    // 3. Headings: #, ##, ###, ####
    const headingMatch = line.match(/^(#{1,4})\s+(.+)$/)
    if (headingMatch) {
      blocks.push({
        type: 'heading',
        level: headingMatch[1].length,
        text: headingMatch[2].trim(),
      })
      i++
      continue
    }

    // 4. Markdown Table: starts with '|' and contains '|'
    if (line.includes('|') && trimmed.startsWith('|')) {
      const tableLines = []
      while (i < lines.length && lines[i].includes('|') && lines[i].trim().startsWith('|')) {
        tableLines.push(lines[i].trim())
        i++
      }
      if (tableLines.length >= 2) {
        const headerRow = tableLines[0]
          .slice(1, -1)
          .split('|')
          .map((c) => c.trim())
        const dataRows = tableLines
          .slice(2)
          .map((row) =>
            row
              .slice(1, -1)
              .split('|')
              .map((c) => c.trim())
          )
          .filter((row) => row.some((cell) => cell.length > 0))

        blocks.push({
          type: 'table',
          headers: headerRow,
          rows: dataRows,
        })
        continue
      }
    }

    // 5. Bullet List items: starts with * or - or •
    if (/^\s*([*\-•]|\d+\.)\s+/.test(line)) {
      const listItems = []
      while (i < lines.length && /^\s*([*\-•]|\d+\.)\s+/.test(lines[i])) {
        const rawItem = lines[i].replace(/^\s*([*\-•]|\d+\.)\s+/, '').trim()
        listItems.push(rawItem)
        i++
      }
      blocks.push({
        type: 'list',
        items: listItems,
      })
      continue
    }

    // 6. Regular Paragraph or display math block
    const paraLines = [line]
    i++
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].trim().startsWith('|') &&
      !/^(#{1,4})\s+/.test(lines[i]) &&
      !/^(\-{3,}|\*{3,})$/.test(lines[i].trim()) &&
      !/^\s*([*\-•]|\d+\.)\s+/.test(lines[i])
    ) {
      paraLines.push(lines[i])
      i++
    }

    blocks.push({
      type: 'paragraph',
      text: paraLines.join('\n'),
    })
  }

  return (
    <div className="space-y-3.5 text-[13.5px] text-[#e4e4e7] leading-7">
      {blocks.map((block, bIdx) => {
        const key = `block-${bIdx}`

        if (block.type === 'hr') {
          return <hr key={key} className="my-4 border-[#27272a]" />
        }

        if (block.type === 'heading') {
          const contentEl = renderInlineSegmentWithCitations(
            block.text,
            citations,
            onSelectCitation,
            registerPaperId,
            `${key}-h`
          )
          if (block.level === 1) {
            return (
              <h1 key={key} className="text-lg font-bold text-[#f4f4f5] tracking-tight mt-5 mb-2">
                {contentEl}
              </h1>
            )
          }
          if (block.level === 2) {
            return (
              <h2 key={key} className="text-base font-semibold text-[#f4f4f5] tracking-tight mt-4 mb-2">
                {contentEl}
              </h2>
            )
          }
          if (block.level === 3) {
            return (
              <h3 key={key} className="text-sm font-semibold text-[#818cf8] tracking-tight mt-4 mb-1.5 flex items-center gap-1.5">
                <span className="w-1.5 h-1.5 rounded-full bg-[#6366f1]" />
                {contentEl}
              </h3>
            )
          }
          return (
            <h4 key={key} className="text-[13.5px] font-semibold text-[#e4e4e7] mt-3 mb-1">
              {contentEl}
            </h4>
          )
        }

        if (block.type === 'table') {
          return (
            <div key={key} className="my-4 overflow-x-auto rounded-xl border border-[#27272a] bg-[#18181b]/60 shadow-sm">
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-[#27272a] bg-[#18181b]">
                    {block.headers.map((h, hIdx) => (
                      <th
                        key={`${key}-th-${hIdx}`}
                        className="py-2.5 px-3.5 font-semibold text-[#f4f4f5] uppercase tracking-wider text-[11px] whitespace-nowrap"
                      >
                        {renderInlineSegmentWithCitations(
                          h,
                          citations,
                          onSelectCitation,
                          registerPaperId,
                          `${key}-th-${hIdx}`
                        )}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#27272a]/60">
                  {block.rows.map((row, rIdx) => (
                    <tr
                      key={`${key}-tr-${rIdx}`}
                      className="hover:bg-[#27272a]/20 transition-colors"
                    >
                      {row.map((cell, cIdx) => (
                        <td
                          key={`${key}-td-${rIdx}-${cIdx}`}
                          className="py-2 px-3.5 text-[#d4d4d8] leading-relaxed align-top"
                        >
                          {renderInlineSegmentWithCitations(
                            cell,
                            citations,
                            onSelectCitation,
                            registerPaperId,
                            `${key}-td-${rIdx}-${cIdx}`
                          )}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )
        }

        if (block.type === 'list') {
          return (
            <ul key={key} className="space-y-1.5 my-2 pl-2">
              {block.items.map((item, lIdx) => (
                <li key={`${key}-li-${lIdx}`} className="flex items-start gap-2">
                  <span className="text-[#818cf8] mt-1 shrink-0 text-xs">•</span>
                  <div className="flex-1 leading-relaxed">
                    {renderInlineSegmentWithCitations(
                      item,
                      citations,
                      onSelectCitation,
                      registerPaperId,
                      `${key}-li-${lIdx}`
                    )}
                  </div>
                </li>
              ))}
            </ul>
          )
        }

        // Paragraph
        return (
          <div key={key} className="leading-relaxed whitespace-pre-line">
            {renderInlineSegmentWithCitations(
              block.text,
              citations,
              onSelectCitation,
              registerPaperId,
              key
            )}
          </div>
        )
      })}

      {hasUngrounded && (
        <div className="mt-2 pt-2 border-t border-amber-500/15 flex items-center gap-2 text-[11px] text-[#a1a1aa]">
          <span className="inline-block w-2.5 h-2.5 rounded-sm bg-amber-400/20 border border-amber-400/30 shrink-0" />
          <span>
            Subtle amber highlights indicate <strong className="text-amber-200/90 font-medium">ungrounded</strong> general knowledge not explicitly stated in your uploaded PDFs — hover any highlighted text for details.
          </span>
        </div>
      )}
    </div>
  )
}

/**
 * Splits a text slice on {{ungrounded}}...{{/ungrounded}} markers, wrapping ungrounded segments
 * in a clearly highlighted amber span with an interactive hover tooltip stating "Ungrounded".
 */
function renderWithUngroundedHighlights(
  textSlice,
  citations,
  onSelectCitation,
  registerPaperId,
  prefixKey
) {
  if (!textSlice) return null
  if (!/\{\{ungrounded\}\}/i.test(textSlice)) {
    return renderCitationsAndMath(textSlice, citations, onSelectCitation, registerPaperId, prefixKey)
  }

  const UNGROUNDED_RE = /\{\{ungrounded\}\}([\s\S]*?)\{\{\/ungrounded\}\}/gi
  const out = []
  let lastIdx = 0
  let m

  while ((m = UNGROUNDED_RE.exec(textSlice)) !== null) {
    if (m.index > lastIdx) {
      const before = textSlice.slice(lastIdx, m.index)
      out.push(
        <React.Fragment key={`${prefixKey}-ug-pre-${lastIdx}`}>
          {renderCitationsAndMath(before, citations, onSelectCitation, registerPaperId, `${prefixKey}-ug-pre-${lastIdx}`)}
        </React.Fragment>
      )
    }
    const ungroundedText = m[1]
    out.push(
      <span
        key={`${prefixKey}-ug-${m.index}`}
        data-testid="ungrounded-highlight"
        title="Ungrounded: not explicitly stated in your uploaded PDFs"
        className="relative group inline bg-amber-400/[0.08] hover:bg-amber-400/[0.16] text-[#e4e4e7] px-1 py-0.5 rounded-sm transition-colors cursor-help"
      >
        {renderMathSegment(ungroundedText, `${prefixKey}-ug-math-${m.index}`)}
        <span
          role="tooltip"
          className="pointer-events-none opacity-0 group-hover:opacity-100 transition-opacity duration-150 absolute left-1/2 -translate-x-1/2 bottom-full mb-1.5 z-50 w-max max-w-[260px] px-2.5 py-1 rounded-md bg-[#18181b] border border-amber-400/60 text-amber-200 text-[11px] font-medium shadow-xl whitespace-normal text-center leading-snug"
        >
          Ungrounded — not explicitly stated in your uploaded PDFs
        </span>
      </span>
    )
    lastIdx = UNGROUNDED_RE.lastIndex
  }

  if (lastIdx < textSlice.length) {
    const tail = textSlice.slice(lastIdx)
    out.push(
      <React.Fragment key={`${prefixKey}-ug-tail-${lastIdx}`}>
        {renderCitationsAndMath(tail, citations, onSelectCitation, registerPaperId, `${prefixKey}-ug-tail-${lastIdx}`)}
      </React.Fragment>
    )
  }
  return out
}

/**
 * Parses inline ungrounded markers and citations within an arbitrary block text slice.
 */
function renderInlineSegmentWithCitations(
  textSlice,
  citations = [],
  onSelectCitation,
  registerPaperId,
  prefixKey
) {
  return renderWithUngroundedHighlights(textSlice, citations, onSelectCitation, registerPaperId, prefixKey)
}

const CITATION_STOPWORDS = new Set([
  'the', 'and', 'for', 'are', 'with', 'that', 'this', 'from', 'have', 'been',
  'into', 'such', 'also', 'their', 'which', 'where', 'when', 'what', 'how',
  'can', 'was', 'were', 'has', 'not', 'but', 'its', 'our', 'they', 'them',
  'these', 'those', 'than', 'then', 'more', 'most', 'some', 'each', 'both',
  'between', 'using', 'used', 'use', 'based', 'paper', 'model', 'models',
  'study', 'show', 'shows', 'shown', 'results', 'approach', 'method',
])

const LATEX_TO_UNICODE = [
  [/\\alpha\b/g, ' α '],
  [/\\beta\b/g, ' β '],
  [/\\gamma\b/g, ' γ '],
  [/\\delta\b/g, ' δ '],
  [/\\epsilon\b|\\varepsilon\b/g, ' ε '],
  [/\\eta\b/g, ' η '],
  [/\\theta\b/g, ' θ '],
  [/\\lambda\b/g, ' λ '],
  [/\\mu\b/g, ' μ '],
  [/\\nu\b/g, ' ν '],
  [/\\xi\b/g, ' ξ '],
  [/\\pi\b/g, ' π '],
  [/\\rho\b/g, ' ρ '],
  [/\\sigma\b/g, ' σ '],
  [/\\tau\b/g, ' τ '],
  [/\\phi\b/g, ' φ '],
  [/\\psi\b/g, ' ψ '],
  [/\\omega\b/g, ' ω '],
  [/\\sum\b/g, ' ∑ '],
  [/\\neq\b/g, ' ≠ '],
  [/\\leq\b/g, ' ≤ '],
  [/\\geq\b/g, ' ≥ '],
]

function normalizeMathForMatching(raw = '') {
  let s = raw
  for (const [rx, rep] of LATEX_TO_UNICODE) {
    s = s.replace(rx, rep)
  }
  s = s.replace(
    /\\(?:frac|left|right|quad|qquad|text|mathrm|mathbf|bar|tilde|hat|vec|dot|overline|underline|big|Big|langle|rangle)\b/g,
    ' '
  )
  s = s.replace(/([A-Za-z]{1,2})_\{?([A-Za-z0-9]{1,3})\}?/g, '$1$2')
  return s.replace(/[{}^\\$]/g, ' ')
}

function extractFocusedClaimContext(textSlice, matchIndex) {
  let win = textSlice.slice(Math.max(0, matchIndex - 340), matchIndex).trimEnd()
  if (!win) return ''
  // If citation directly follows a display math block, match on that exact equation
  if (/\$\$(?:\s*\(\d+\))?\s*$/.test(win)) {
    const dispMatch = win.match(/\$\$[\s\S]+?\$\$(?:\s*\(\d+\))?\s*$/)
    if (dispMatch) return dispMatch[0]
  }
  // Otherwise trim after the previous citation bracket so prior sentences don't bleed in
  const lastClose = win.lastIndexOf(']')
  if (lastClose >= 0 && win.length - lastClose > 28) {
    win = win.slice(lastClose + 1).replace(/^[\s.,:;\-]+/, '')
  }
  const lines = win.split('\n').map((l) => l.trim()).filter(Boolean)
  if (lines.length > 0 && lines[lines.length - 1].length >= 28) {
    return lines[lines.length - 1]
  }
  return win.slice(-260)
}

function scoreClaimAgainstCandidate(claimContext, cand) {
  const fullText = cand.match_text || cand.snippet || ''
  if (!claimContext || !fullText) return 0

  const claimLower = claimContext.toLowerCase()
  const chunkLower = fullText.toLowerCase()

  const proseWithoutLatex = claimLower.replace(/\\[a-z]+/g, '')
  const isDisplayMath =
    claimContext.includes('$$') ||
    (/\\(?:frac|sum|alpha|beta|tau|xi|sigma|langle|bar|tilde)/.test(claimContext) &&
      (proseWithoutLatex.match(/\b[a-z]{4,}\b/g) || []).length <= 6)

  // 1. Stopword-filtered content word overlap against FULL chunk text
  const ctxWords = new Set(
    (claimLower.match(/[a-z0-9]{3,}/g) || []).filter((w) => !CITATION_STOPWORDS.has(w))
  )
  const chunkWords = new Set(
    (chunkLower.match(/[a-z0-9]{3,}/g) || []).filter((w) => !CITATION_STOPWORDS.has(w))
  )
  let score = 0
  for (const w of ctxWords) {
    if (chunkWords.has(w)) {
      score += w.length >= 6 ? 1.5 : 1.0
    }
  }

  // 2. Exact numeric / percentage / benchmark matches (e.g. 80.5%, 7.7%, 28.4)
  const ctxNums = new Set(
    (claimLower.match(/\b\d+(?:\.\d+)?%?\b/g) || []).filter(
      (n) => n.replace('%', '').length >= 2 || n.includes('.') || n.includes('%')
    )
  )
  const chunkNums = new Set(
    (chunkLower.match(/\b\d+(?:\.\d+)?%?\b/g) || []).filter(
      (n) => n.replace('%', '').length >= 2 || n.includes('.') || n.includes('%')
    )
  )
  for (const n of ctxNums) {
    if (chunkNums.has(n)) score += 2.5
  }

  // 3. Equation tag matching: (1), (2), (3)
  const ctxEqTags = new Set(
    Array.from(claimContext.matchAll(/\((\d{1,2})\)/g), (m) => m[1])
  )
  const chunkEqTags = new Set(
    Array.from(fullText.matchAll(/\((\d{1,2})\)/g), (m) => m[1])
  )
  if (ctxEqTags.size > 0) {
    let eqHits = 0
    for (const tag of ctxEqTags) {
      if (chunkEqTags.has(tag)) eqHits += 1
    }
    if (eqHits > 0) score += 5.0 * eqHits
    else if (chunkEqTags.size > 0) score -= 2.0
  }

  // 4. Math / LaTeX-to-PDF identifier & Greek/operator matching
  const normClaim = normalizeMathForMatching(claimContext)
  const normChunk = normalizeMathForMatching(fullText)
  const getMathIds = (s) => {
    const ids = new Set(s.toLowerCase().match(/\b(?:d[a-z]{1,2}|[a-z][ijkn0-9]{1,2}|[a-z]{1,2}ij)\b/g) || [])
    const syms = s.match(/[αβγδεηθλμνξπρστφψω∑Σ≠≤≥×=]/g) || []
    for (const sym of syms) ids.add(sym)
    return ids
  }
  const claimMath = getMathIds(normClaim)
  const chunkMath = getMathIds(normChunk)
  let mathHits = 0
  for (const tok of claimMath) {
    if (chunkMath.has(tok)) mathHits += 1
  }
  score += (isDisplayMath ? 2.5 : 0.75) * mathHits

  if (isDisplayMath) {
    const symCount = (fullText.match(/[αβγδεηθλμνξπρστφψω∑Σ≠≤≥×=]/g) || []).length
    const hasEq = fullText.includes('=') && (symCount >= 2 || chunkEqTags.size > 0 || chunkLower.includes('dt'))
    if (hasEq) score += 4.0
    else if (/^\s*(?:remark|after a brief|where\s+[αβγτξ])/.test(chunkLower)) score -= 3.0
  }

  // 5. Explicit section alignment (e.g. "abstract" in claim -> section === "Abstract")
  const secLower = (cand.section || '').trim().toLowerCase()
  if (secLower === 'abstract' && claimLower.includes('abstract')) score += 3.0
  else if (secLower === 'conclusion' && claimLower.includes('conclusion')) score += 2.0

  // 6. Penalize Figure/Table captions when claim doesn't reference a figure or table
  if (
    /^(?:(?:relu\s+)*|(?:\d+\s+)*)(?:figure|fig\.|table)\s*\d+[\s.:]/i.test(fullText.trim()) &&
    !/\b(?:fig(?:ure|\.)?|table)\b/.test(claimLower)
  ) {
    score -= 3.0
  }

  return score
}

function renderCitationsAndMath(
  textSlice,
  citations = [],
  onSelectCitation,
  registerPaperId,
  prefixKey
) {
  if (!textSlice) return null

  const CITATION_REGEX =
    /\[((?:[a-zA-Z0-9_-]+,\s*(?:Pages?|p\.?)\s*\d+(?:\s*[-–,]\s*(?:Pages?|p\.?)?\s*\d+)*\s*[;,]?\s*)+)\]|(?:\b(paper_[a-zA-Z0-9_-]+|[a-zA-Z0-9]+_[a-zA-Z0-9_-]+)\s*·\s*p\.?\s*(\d+))/gi

  const parts = []
  let lastIndex = 0
  let match

  const matchesPaperId = (candPaperId, rawPaperId) => {
    const normalized = rawPaperId.startsWith('paper_') ? rawPaperId : `paper_${rawPaperId}`
    const stripped = rawPaperId.replace(/^paper_/, '')
    return (
      candPaperId === rawPaperId ||
      candPaperId === normalized ||
      candPaperId?.replace(/^paper_/, '') === stripped
    )
  }

  const buildCitationPayload = (rawPaperId, pageNum, contextBefore = '') => {
    const samePageMatches = citations.filter(
      (c) => matchesPaperId(c.paper_id, rawPaperId) && Number(c.page) === pageNum
    )

    if (samePageMatches.length === 1) {
      return samePageMatches[0]
    }
    if (samePageMatches.length > 1) {
      // Pick the exact chunk on this page whose full text (and math symbols) best matches the citing claim
      let best = samePageMatches[0]
      let bestScore = -Infinity
      for (const cand of samePageMatches) {
        const score = scoreClaimAgainstCandidate(contextBefore, cand)
        if (score > bestScore) {
          bestScore = score
          best = cand
        }
      }
      return best
    }

    // Never reuse a different page's bounding box on pageNum — navigate to pageNum without a bogus box
    const samePaper = citations.find((c) => matchesPaperId(c.paper_id, rawPaperId))
    const resolvedPaperId =
      samePaper?.paper_id ||
      (rawPaperId.startsWith('paper_') ? rawPaperId : `paper_${rawPaperId}`)
    return {
      paper_id: resolvedPaperId,
      paper_title: samePaper?.paper_title || rawPaperId,
      page: pageNum,
      section: null,
      bbox: null,
    }
  }

  while ((match = CITATION_REGEX.exec(textSlice)) !== null) {
    if (match.index > lastIndex) {
      const slice = textSlice.slice(lastIndex, match.index)
      parts.push(
        <React.Fragment key={`${prefixKey}-seg-${lastIndex}`}>
          {renderMathSegment(slice, `${prefixKey}-seg-${lastIndex}`)}
        </React.Fragment>
      )
    }

    const localContext = extractFocusedClaimContext(textSlice, match.index)

    if (match[1]) {
      // Bracketed group: [paper_a, Page 1; paper_b, Page 2] (or comma-separated [paper_a, Page 1, paper_b, Page 2])
      const normalizedGroup = match[1].replace(/\s*,\s*(?=paper_[a-zA-Z0-9_-]+\s*,)/gi, '; ')
      const items = normalizedGroup
        .split(';')
        .map((s) => s.trim())
        .filter(Boolean)

      items.forEach((item, itIdx) => {
        const m = item.match(/^([a-zA-Z0-9_-]+),\s*(.*)$/)
        if (!m) return
        const rawPaperId = m[1]
        const pagesStr = m[2]
        const refNum = registerPaperId(rawPaperId)
        let pageNums = (pagesStr.match(/\d+/g) || []).map((s) => parseInt(s, 10))
        const range = pagesStr.match(/(\d+)\s*[-–]\s*(?:Pages?|p\.?)?\s*(\d+)/i)
        if (range && pageNums.length === 2) {
          const [a, b] = [parseInt(range[1], 10), parseInt(range[2], 10)]
          if (b >= a && b - a <= 10) pageNums = Array.from({ length: b - a + 1 }, (_, i) => a + i)
        }

        pageNums.forEach((pageNum, pIdx) => {
          const citationPayload = buildCitationPayload(rawPaperId, pageNum, localContext)

          parts.push(
            <button
              key={`${prefixKey}-cit-${rawPaperId}-${pageNum}-${match.index}-${itIdx}-${pIdx}`}
              type="button"
              onClick={() => onSelectCitation(citationPayload)}
              className="inline-flex items-center mx-0.5 px-1.5 py-0.5 rounded text-[11px] font-mono font-medium bg-[#6366f1]/15 text-[#818cf8] border border-[#6366f1]/30 hover:bg-[#6366f1]/25 hover:text-[#a5b4fc] hover:border-[#6366f1]/60 transition cursor-pointer align-super leading-none"
              title={`[${refNum}] ${citationPayload.paper_title} — Page ${pageNum} (Click to open in PDF Reader)`}
            >
              [{refNum}, p.{pageNum}]
            </button>
          )
        })
      })
    } else {
      // Bare format: paper_a · p.2
      const rawPaperId = match[2]
      const pageNum = parseInt(match[3], 10)
      const refNum = registerPaperId(rawPaperId)
      const citationPayload = buildCitationPayload(rawPaperId, pageNum, localContext)

      parts.push(
        <button
          key={`${prefixKey}-cit-bare-${rawPaperId}-${pageNum}-${match.index}`}
          type="button"
          onClick={() => onSelectCitation(citationPayload)}
          className="inline-flex items-center mx-0.5 px-1.5 py-0.5 rounded text-[11px] font-mono font-medium bg-[#6366f1]/15 text-[#818cf8] border border-[#6366f1]/30 hover:bg-[#6366f1]/25 hover:text-[#a5b4fc] hover:border-[#6366f1]/60 transition cursor-pointer align-super leading-none"
        >
          [{refNum}, p.{pageNum}]
        </button>
      )
    }

    lastIndex = CITATION_REGEX.lastIndex
  }

  if (lastIndex < textSlice.length) {
    const tail = textSlice.slice(lastIndex)
    parts.push(
      <React.Fragment key={`${prefixKey}-tail-${lastIndex}`}>
        {renderMathSegment(tail, `${prefixKey}-tail-${lastIndex}`)}
      </React.Fragment>
    )
  }

  return parts
}

export default MarkdownBlockRenderer

