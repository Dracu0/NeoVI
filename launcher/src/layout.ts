import { icons, settingsTabs } from './controls'
import { t } from './i18n'
import type { Tab, SettingsTab } from './types'
import { esc } from './ui'

const tx = (label: string) => esc(t(label))

function glyph(paths: string): string {
  return `<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">${paths}</svg>`
}

export const symbols = {
  display: glyph('<rect x="2" y="4" width="20" height="14" rx="2"/><path d="M12 18v3m-4 0h8"/>'),
  controls: glyph('<path d="M8 6h8c3 0 4 3 5 8s-1 7-5 2H8c-4 5-6 3-5-2S5 6 8 6Z"/><path d="M6 11h4m-2-2v4m7-1h.1m2-2h.1"/>'),
  speed: glyph('<path d="M3 17a10 10 0 1 1 18 0M12 14l5-6"/><circle cx="12" cy="14" r="1.6"/>'),
  frames: glyph('<rect x="7" y="3" width="14" height="13" rx="2"/><path d="M3 8v11a2 2 0 0 0 2 2h11"/>'),
  expand: glyph('<path d="M9 4H4v5m11-5h5v5M4 15v5h5m6 0h5v-5M4 4l6 6m4 4 6 6"/>'),
  chip: glyph('<rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 2v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3M9 19v3m6-3v3M9 9h6v6H9z"/>'),
  sliders: glyph('<path d="M3 7h3m4 0h11M3 17h11m4 0h3"/><circle cx="8" cy="7" r="2"/><circle cx="16" cy="17" r="2"/>'),
}

const mark = `<svg viewBox="0 0 48 32" aria-hidden="true" fill="currentColor">
  <path d="M0 30 9 2h9l8 16 5-16h8l-9 28h-9l-8-16-5 16Z"/>
  <path d="M34 30 43 2h5l-9 28Z" fill="var(--fg)"/></svg>`

const TABS: { id: Tab; label: string; icon: string }[] = [
  { id: 'Play', label: 'Play', icon: icons.play },
  { id: 'Setup', label: 'PC Setup', icon: icons.setup },
  { id: 'Settings', label: 'Settings', icon: icons.settings },
  { id: 'Mods', label: 'Mods', icon: icons.mods },
  { id: 'Runtimes', label: 'Runtimes', icon: icons.runtimes },
  { id: 'Console', label: 'Console', icon: icons.console },
]

const categories: Record<SettingsTab, string> = {
  graphics: symbols.display, upscaling: symbols.frames, keybinds: symbols.controls,
  game: icons.folder, advanced: symbols.sliders,
}

export function settingsLayout(active: SettingsTab): string {
  return `<div class="settings-shell">
    <aside class="categories">
      <div class="category-nav" role="tablist" aria-orientation="vertical" aria-label="${tx('Settings categories')}">
        ${settingsTabs.map(({ id, label }) => `
          <button type="button" class="category" role="tab" id="category-${id}" aria-controls="settings-content"
            data-settings-tab="${id}" aria-selected="${active === id}">${categories[id]}<span>${tx(label)}</span></button>`).join('')}
      </div>
      <div class="category-tools">
        <span class="sync-pill" id="settings-sync-pill" role="status"></span>
        <button type="button" class="link-btn quiet" id="reset-tab-btn" data-action="reset-tab">
          ${icons.revert}<span>${tx('Reset tab')}</span>
        </button>
      </div>
    </aside>
    <div class="settings-content" id="settings-content" role="tabpanel"></div>
  </div>`
}

export function launcherLayout(tab: Tab, version: string): string {
  const tabs = TABS.map(item => `
    <button type="button" class="nav-item" id="tab-${item.id}" role="tab" aria-label="${tx(item.label)}"
      data-tab="${item.id}" title="${tx(item.label)}" aria-controls="pane" aria-selected="${item.id === tab}">
      ${item.icon}<span class="nav-label">${tx(item.label)}</span>
      ${item.id === 'Runtimes' ? '<span class="nav-pill" id="nav-badge-runtimes" hidden></span>' : ''}
      ${item.id === 'Setup' ? '<span class="nav-pill" id="nav-badge-setup" hidden></span>' : ''}
      ${item.id === 'Console' ? '<span class="dot live" id="nav-dot-console" hidden></span>' : ''}
    </button>`).join('')

  return `
    <div class="app-frame" id="app-frame">
      <header class="titlebar" data-tauri-drag-region>
        <div class="brand" data-tauri-drag-region title="NeoVI ${tx('by Dracu0')}" aria-label="NeoVI">${mark}</div>
        <nav class="primary-nav" role="tablist" aria-label="${tx('Primary views')}">${tabs}</nav>
        <div class="drag-space" data-tauri-drag-region></div>
        <button type="button" class="palette-shortcut" id="palette-shortcut" data-action="open-palette"
          aria-haspopup="dialog" aria-controls="palette-drawer" aria-expanded="false"
          title="${tx('Palette Studio')}" aria-label="${tx('Palette Studio')}">${icons.palette}</button>
        <div class="win-controls" role="group" aria-label="${tx('Window controls')}">
          <button type="button" class="win-btn" data-action="win-min" title="${tx('Minimize')}" aria-label="${tx('Minimize window')}">${icons.winMin}</button>
          <button type="button" class="win-btn" id="win-max-btn" data-action="win-max" title="${tx('Maximize')}" aria-label="${tx('Maximize window')}">${icons.winMax}</button>
          <button type="button" class="win-btn close" data-action="win-close" title="${tx('Close')}" aria-label="${tx('Close window')}">${icons.winClose}</button>
        </div>
      </header>

      <main class="canvas" id="canvas" data-view="${tab}">
        <div class="canvas-inner">
          <div class="update-banner" id="update-banner" role="region" aria-label="${tx('NeoVI update')}" hidden></div>
          <div class="notice" id="notice" role="status" hidden></div>
          <header class="page-head">
            <div class="page-identity">
              <div class="wordmark" dir="ltr" aria-label="NeoVI">NEO<span>VI</span></div>
              <h1 class="page-title" id="topbar-title">${tx('Initializing…')}</h1>
              <p class="page-meta" id="topbar-meta"></p>
            </div>
            <div class="launch-actions">
              <button type="button" class="btn primary btn-launch" id="topbar-launch" data-action="topbar-launch" disabled>
                ${icons.play}<span>${tx('Play')}</span>
              </button>
              <button type="button" class="btn prepare" data-process="shaders" disabled>
                ${icons.shaders}<span>${tx('Prepare Shaders')}</span>
              </button>
            </div>
          </header>
          <div id="pane" role="tabpanel"></div>
        </div>
      </main>

      <footer class="actionbar">
        <button type="button" class="foot-status" data-action="rail-status" title="${tx('Show details')}">
          <span class="dot" id="rail-status-dot"></span>
          <span class="rail-status-text" id="rail-status-text" aria-live="polite">${tx('Initializing…')}</span>
          <span class="live-chip" id="topbar-live-chip" hidden><span id="topbar-live-label"></span></span>
        </button>
        <button type="button" class="project-link" data-action="open-link" data-link="github"
          title="${tx('Open NeoVI on GitHub')}" aria-label="${tx('GitHub')}">${icons.repo}<span>${tx('GitHub')}</span></button>
        <button type="button" class="project-link" data-action="open-link" data-link="issues"
          title="${tx('Report an issue on GitHub')}" aria-label="${tx('Report Bug')}">${icons.issues}<span>${tx('Report Bug')}</span></button>
        <button type="button" class="rail-update-btn" id="rail-update-btn" data-action="check-update" title="${tx('Check for updates on GitHub')}">
          <span class="rail-update-ver">v${esc(version)}</span><span class="rail-update-label">${tx('Check updates')}</span>
        </button>
      </footer>
    </div>

    <div class="drawer-backdrop" id="drawer-backdrop"></div>
    <aside class="palette-drawer" id="palette-drawer" role="dialog" aria-modal="true" aria-label="${tx('Palette Studio')}" aria-hidden="true" inert>
      <div class="drawer-head">
        <span class="drawer-head-title">${icons.palette}<span>${tx('Palette Studio')}</span></span>
        <button type="button" class="btn sm icon-only ghost" data-action="close-palette" aria-label="${tx('Close Palette Studio')}">${icons.close}</button>
      </div>
      <div class="drawer-body" id="palette-drawer-body"></div>
      <div class="drawer-foot">
        <button type="button" class="btn sm" id="palette-reset-btn" data-action="palette-reset">${tx('Reset')}</button>
        <button type="button" class="btn sm primary" data-action="palette-copy">${icons.copy}<span>${tx('Copy CSS Tokens')}</span></button>
      </div>
    </aside>`
}
