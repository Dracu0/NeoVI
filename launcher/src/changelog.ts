/**
 * Pure, XSS-safe Markdown-subset formatter and shader-cache impact classifier
 * for GitHub release notes (`UpdateInfo.notes`).
 */

export type CacheImpact = 'rebuild' | 'none' | 'unknown'

function escapeHtml(text: string): string {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;')
}

function formatInline(raw: string): string {
  let html = escapeHtml(raw)
  html = html.replace(/`([^`\n]+)`/g, '<code>$1</code>')
  html = html.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>')
  return html
}

/** Detects whether release notes announce a shader-cache rebuild. */
export function detectCacheImpact(notes: string | undefined | null): CacheImpact {
  const text = (notes ?? '').trim()
  if (!text) return 'unknown'
  if (/(?:full shader[- ]cache impact|rebuilds? the shader cache|one-time shader (?:translation|re-translation|rebuild)|forces? a .*shader .*rebuild)/i.test(text)) {
    return 'rebuild'
  }
  if (/(?:no shader (?:cache )?rebuild|zero shader rebuild|preserves? (?:existing )?shader caches?|cache-safe)/i.test(text)) {
    return 'none'
  }
  return 'unknown'
}

/** Renders a bounded, XSS-safe HTML snippet from Markdown release notes. */
export function renderReleaseNotesHtml(notes: string | undefined | null, maxLines = 48): string {
  const raw = (notes ?? '').replaceAll('\r\n', '\n').trim()
  if (!raw) return ''
  const lines = raw.split('\n').slice(0, maxLines)
  const out: string[] = []
  let inList = false
  const closeList = () => {
    if (inList) {
      out.push('</ul>')
      inList = false
    }
  }
  for (const line of lines) {
    const trimmed = line.trim()
    if (!trimmed) {
      closeList()
      continue
    }
    const heading = /^#{1,4}\s+(.+)$/.exec(trimmed)
    if (heading) {
      closeList()
      out.push(`<h4 class="notes-heading">${formatInline(heading[1])}</h4>`)
      continue
    }
    const quote = /^>\s+(.+)$/.exec(trimmed)
    if (quote) {
      closeList()
      out.push(`<p class="notes-callout">${formatInline(quote[1])}</p>`)
      continue
    }
    const bullet = /^[-*]\s+(.+)$/.exec(trimmed)
    if (bullet) {
      if (!inList) {
        out.push('<ul class="notes-list">')
        inList = true
      }
      out.push(`<li>${formatInline(bullet[1])}</li>`)
      continue
    }
    closeList()
    out.push(`<p class="notes-para">${formatInline(trimmed)}</p>`)
  }
  closeList()
  return out.join('')
}
