"use client";

import { useState } from "react";
import { useEditorStore } from "@/lib/editor-store";
import { COLOUR_PALETTE, DEFAULT_COLOURS } from "@/lib/settings";
import { useExport, useFeatureCoverage } from "@/lib/hooks";
import { UploadButton } from "./UploadButton";
import { Slider } from "./Slider";

export function EditorPanel() {
  const [scaleUniformly, setScaleUniformly] = useState(false);
  const settings = useEditorStore((s) => s.settings);
  const updateSettings = useEditorStore((s) => s.updateSettings);
  const setVerticalExaggeration = useEditorStore((s) => s.setVerticalExaggeration);

  const exportMut = useExport();
  const coverage = useFeatureCoverage(settings);

  return (
    <aside className="w-[320px] shrink-0 border-l border-line bg-canvas h-full flex flex-col">
      <div className="px-6 py-5 border-b border-line">
        <h1 className="text-base font-medium tracking-tightish">ProjectContour</h1>
      </div>

      <div className="flex-1 overflow-y-auto px-6 py-5 space-y-6">
        <section className="space-y-3">
          <h2 className="text-xs uppercase tracking-wider text-muted">Route</h2>
          <UploadButton />
          {settings && (
            <div className="space-y-4 pt-2">
              <Slider
                label="Route width"
                value={settings.route.widthMm}
                min={0.4}
                max={scaleUniformly ? 5 : 6}
                step={0.1}
                unit="mm"
                onChange={(widthMm) =>
                  updateSettings((s) => ({ ...s, route: { ...s.route, widthMm, ...(scaleUniformly ? { heightAboveTerrainMm: widthMm } : {}) } }))
                }
              />
              <Slider
                label="Height above terrain"
                value={settings.route.heightAboveTerrainMm}
                min={scaleUniformly ? 0.4 : 0.2}
                max={5}
                step={0.1}
                unit="mm"
                onChange={(heightAboveTerrainMm) =>
                  updateSettings((s) => ({ ...s, route: { ...s.route, heightAboveTerrainMm, ...(scaleUniformly ? { widthMm: heightAboveTerrainMm } : {}) } }))
                }
              />
              <label className="flex items-center gap-2 text-sm">
                <input type="checkbox" checked={scaleUniformly} className="accent-accent"
                  onChange={(event) => {
                    const linked = event.target.checked;
                    setScaleUniformly(linked);
                    if (linked) updateSettings((s) => {
                      const size = Math.min(5, Math.max(0.4, s.route.widthMm));
                      return { ...s, route: { ...s.route, widthMm: size, heightAboveTerrainMm: size } };
                    });
                  }} />
                Uniform scale
              </label>
            </div>
          )}
        </section>

        {settings && (
          <>
            <Divider />

            <section className="space-y-4">
              <h2 className="text-xs uppercase tracking-wider text-muted">Landscape</h2>
              <Slider
                label="Terrain exaggeration"
                value={settings.terrain.verticalExaggeration}
                min={0.5}
                max={5}
                step={0.05}
                onChange={setVerticalExaggeration}
              />
              <label className="flex items-center gap-2 text-sm">
                <input type="checkbox" className="accent-accent" checked={settings.biomes.snow?.enabled ?? false}
                  onChange={e => updateSettings(s => ({ ...s, biomes: { ...s.biomes, snow: { snowline: s.biomes.snow?.snowline ?? .72, enabled: e.target.checked } } }))} />
                Snow cap
              </label>
              {settings.biomes.snow?.enabled && <>
                <Slider label="Snowline" value={Math.round(settings.biomes.snow.snowline * 100)} min={0} max={100} step={1} unit="%"
                  onChange={value => updateSettings(s => ({ ...s, biomes: { ...s.biomes, snow: { ...s.biomes.snow, snowline: value / 100 } } }))} />
                <p className="text-xs text-muted">Stylised snow. Snowline is relative to the landscape’s height.</p>
              </> }
              {([['woodland', 'Woodland'], ['rock', 'Rock'], ['roads', 'Roads'], ['buildings', 'Buildings']] as const).filter(([key]) => coverage.data?.[key] === true).map(([key, label]) => (
                <label key={key} className="flex items-center gap-2 text-sm">
                  <input type="checkbox" className="accent-accent" checked={settings.biomes[key]?.enabled ?? false}
                    onChange={e => { const enabled = e.target.checked; updateSettings(s => ({ ...s, biomes: { ...s.biomes, [key]: { enabled } } })); }} />
                  {label}
                </label>
              ))}
              {coverage.isError && <button type="button" className="text-xs text-muted underline"
                onClick={() => void coverage.refetch()}>Retry map feature check</button>}
            </section>

            <Divider />

            <section className="space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-xs uppercase tracking-wider text-muted">Colours</h2>
                <button type="button" className="text-xs text-muted hover:text-ink"
                  onClick={() => updateSettings((s) => ({ ...s, style: { ...s.style, colours: { ...DEFAULT_COLOURS } } }))}>
                  Reset
                </button>
              </div>
              {(["route", "terrain", "base", "water", "woodland", "rock", "snow", "roads", "buildings"] as const).filter((part) => {
                if (part === "terrain") return true;
                if (part === "base") return settings.plinth.enabled;
                if (part === "route") return settings.route.enabled;
                if (part === "snow") return settings.biomes.snow.enabled && settings.biomes.snow.snowline < 1;
                return settings.biomes[part].enabled && coverage.data?.[part] === true;
              }).map((part) => {
                const colour = settings.style.colours?.[part] ?? DEFAULT_COLOURS[part];
                return (
                  <fieldset key={part} className="space-y-2">
                    <legend className="text-sm capitalize">{part}</legend>
                    <div className="grid grid-cols-8 gap-2">
                      {COLOUR_PALETTE.map(({ name, value }) => (
                        <button key={value} type="button"
                          aria-label={`${part}: ${name}`} aria-pressed={colour.toUpperCase() === value}
                          title={`${name} ${value}`}
                          className={`h-7 w-7 rounded-full border border-line focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ink ${colour.toUpperCase() === value ? "ring-2 ring-ink ring-offset-2 ring-offset-canvas" : "hover:ring-1 hover:ring-ink hover:ring-offset-2"}`}
                          style={{ backgroundColor: value }}
                          onClick={() => updateSettings((s) => ({ ...s, style: { ...s.style,
                            colours: { ...DEFAULT_COLOURS, ...s.style.colours, [part]: value },
                          } }))} />
                      ))}
                    </div>
                  </fieldset>
                );
              })}
            </section>

            <Divider />

            <section className="space-y-3">
              <h2 className="text-xs uppercase tracking-wider text-muted">Export</h2>
              <button
                type="button"
                onClick={() => exportMut.mutate(settings, { onSuccess: triggerDownload })}
                disabled={exportMut.isPending}
                className="w-full px-4 py-2 text-sm tracking-tightish rounded-md border border-line bg-canvas text-ink hover:border-ink transition-colors disabled:opacity-50"
              >
                {exportMut.isPending ? "Preparing…" : "Download STL kit"}
              </button>
              {exportMut.isError && (
                <p className="text-xs text-accentRoute">{(exportMut.error as Error).message}</p>
              )}
            </section>
          </>
        )}
      </div>
    </aside>
  );
}

function Divider() {
  return <div className="border-t border-line" />;
}

function triggerDownload(blob: Blob) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "contour-kit.zip";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
