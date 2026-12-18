import assert from 'node:assert/strict'
import test from 'node:test'
import { detectCacheImpact, renderReleaseNotesHtml } from '../src/changelog.ts'

test('detectCacheImpact classifies rebuild vs cache-safe release notes', () => {
  assert.equal(detectCacheImpact('> First launch rebuilds the shader cache and warm pipeline manifest.'), 'rebuild')
  assert.equal(detectCacheImpact('Zero shader rebuild required for this release.'), 'none')
  assert.equal(detectCacheImpact('Minor launcher UI polish.'), 'unknown')
  assert.equal(detectCacheImpact(''), 'unknown')
})

test('renderReleaseNotesHtml formats safe Markdown and escapes raw HTML/scripts', () => {
  const md = [
    '## Highlights',
    '> First launch rebuilds the shader cache.',
    '- **Fast path:** updated `shadow.rs` & <script>alert(1)</script>',
  ].join('\n')
  const html = renderReleaseNotesHtml(md)
  assert.match(html, /<h4 class="notes-heading">Highlights<\/h4>/)
  assert.match(html, /<p class="notes-callout">First launch rebuilds the shader cache\.<\/p>/)
  assert.match(html, /<li><strong>Fast path:<\/strong> updated <code>shadow\.rs<\/code> &amp; &lt;script&gt;alert\(1\)&lt;\/script&gt;<\/li>/)
  assert.ok(!html.includes('<script>'))
})
