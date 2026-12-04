import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Clapperboard, Film, Gauge, MonitorPlay, Sparkles, Wand2 } from 'lucide-react';
import { Badge } from '@/components/ui/Badge';
import { Button } from '@/components/ui/Button';
import { Card } from '@/components/ui/Card';
import { Field, Select, Textarea } from '@/components/ui/Input';
import { useGenerateAnime } from '@/lib/hooks/useGenerate';
import { useAppStore } from '@/lib/store';
import type { Quality } from '@/lib/types';
import { useHealth } from '@/lib/hooks/useHealth';

const STARTER_STORY = `A young swordswoman travels through a quiet Japanese village during a spring evening. Cherry blossom petals drift through the lantern-lit street as she hears a distant sound, turns toward it, and begins to run. Use expressive hand-drawn 2D anime acting, carefully composed cinematic shots, detailed painted backgrounds, dramatic but readable action, and consistent character design throughout.`;

export function MovieStudio() {
  const [title, setTitle] = useState('The Last Sakura');
  const [story, setStory] = useState(STARTER_STORY);
  const [quality, setQuality] = useState<Quality>('high');
  const [fps, setFps] = useState(24);
  const navigate = useNavigate();
  const generateAnime = useGenerateAnime();
  const health = useHealth();
  const backendReady = Boolean(health.data);
  const pushToast = useAppStore((s) => s.pushToast);
  const setActiveJob = useAppStore((s) => s.setActiveJob);

  async function onGenerate() {
    if (!backendReady) {
      pushToast({ kind: 'error', title: 'Generation backend not connected', body: 'The web preview is live, but the AI backend is not connected yet. Configure the GPU API URL before starting a render.' });
      return;
    }
    if (!story.trim()) {
      pushToast({ kind: 'error', title: 'Story required', body: 'Add a story or scene description before generating.' });
      return;
    }
    try {
      const job = await generateAnime.mutateAsync({
        text: `Movie title: ${title.trim() || 'Untitled Anime Film'}\n\nVisual direction: Japanese hand-drawn 2D anime film, sakuga-inspired key animation, expressive character acting, clean linework, painted cinematic backgrounds, deliberate camera language, consistent character appearance.\nAspect ratio: 16:9 landscape.\nStory:\n${story.trim()}`,
        quality,
        target_resolution: '720p',
        target_fps: fps,
        width: 832,
        height: 480,
      });
      setActiveJob(job.job_id);
      pushToast({ kind: 'info', title: 'Movie generation queued', body: `Job ${job.job_id.slice(0, 8)}…` });
      navigate(`/generate/${job.job_id}`);
    } catch (error) {
      pushToast({ kind: 'error', title: 'Could not start generation', body: String(error) });
    }
  }

  return (
    <div className="p-8 flex flex-col gap-6 max-w-[1180px]">
      <header className="flex items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 mb-2">
            <Badge status="running">SAKUGA WORKSPACE</Badge>
            <span className="text-[11px] text-fg-hint">16:9 · Landscape</span>
          </div>
          <h1 className="text-[28px]">Anime Movie Studio</h1>
          <p className="text-fg-hint text-[13px] mt-1 max-w-[680px]">
            Build a scene-driven anime film with a sakuga-inspired visual direction and a high-quality generation preset.
          </p>
        </div>
        <div className="hidden sm:flex items-center gap-2 rounded-lg border border-border-subtle bg-bg-surface px-3 py-2 text-[11px] text-fg-2">
          <MonitorPlay size={16} className="text-pink" />
          16:9 Landscape locked
        </div>
      </header>

      <Card className="relative overflow-hidden border-pink/20" style={{ background: 'linear-gradient(120deg, rgba(255,107,157,0.10), rgba(108,143,255,0.08))' }}>
        <div className="flex flex-col lg:flex-row items-start lg:items-center justify-between gap-5 p-2">
          <div className="max-w-[620px]">
            <div className="flex items-center gap-2 text-pink text-[11px] font-semibold uppercase tracking-[0.18em]">
              <Sparkles size={14} /> Director's workspace
            </div>
            <h2 className="font-display text-[22px] font-bold text-fg-1 mt-2">From story idea to anime sequence</h2>
            <p className="text-fg-2 text-[13px] mt-2 leading-relaxed">
              Start with a story and send it to the connected generation engine. Scene breakdown, character consistency and final assembly depend on the configured backend.
              Keep each scene descriptive: action, emotion, setting and camera movement.
            </p>
          </div>
          <div className="grid grid-cols-2 gap-2 w-full lg:w-[280px]">
            <div className="rounded-lg border border-border-subtle bg-bg-base/70 p-3">
              <Film size={17} className="text-pink mb-2" />
              <div className="text-[12px] font-semibold text-fg-1">Movie format</div>
              <div className="text-[11px] text-fg-hint mt-1">16:9 landscape</div>
            </div>
            <div className="rounded-lg border border-border-subtle bg-bg-base/70 p-3">
              <Gauge size={17} className="text-blue mb-2" />
              <div className="text-[12px] font-semibold text-fg-1">Quality preset</div>
              <div className="text-[11px] text-fg-hint mt-1">High · slower render</div>
            </div>
          </div>
        </div>
      </Card>

      <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_300px] gap-4">
        <Card padded={false} className="overflow-hidden">
          <div className="flex items-center justify-between px-4 py-3 border-b border-border-faint bg-bg-deep">
            <div className="flex items-center gap-2 text-[12px] font-semibold text-fg-1">
              <Clapperboard size={15} className="text-pink" /> Film brief
            </div>
            <span className="text-[10px] text-fg-hint font-mono">STORY INPUT</span>
          </div>
          <div className="p-4 flex flex-col gap-4">
            <Field label="Movie title">
              <input value={title} onChange={(e) => setTitle(e.target.value)} placeholder="Give your anime film a title" className="w-full bg-bg-deep border border-border-subtle rounded-md text-fg-1 placeholder:text-fg-3 px-3 py-2 text-[14px] focus:border-pink focus:outline-none" />
            </Field>
            <Field label="Story / screenplay idea" hint="Describe what happens, who is present, the emotions, environment and important movements.">
              <Textarea value={story} onChange={(e) => setStory(e.target.value)} rows={15} className="min-h-[320px] font-body leading-7" placeholder="Write your anime story here…" />
            </Field>
            <div className="flex items-center justify-between gap-3 pt-1">
              <span className="text-[11px] text-fg-hint">{story.trim().length.toLocaleString()} characters</span>
              <Button onClick={onGenerate} disabled={!backendReady || generateAnime.isPending || !story.trim()} size="lg" glow iconLeft={<Wand2 size={15} />}>
                {generateAnime.isPending ? 'Queuing movie…' : backendReady ? 'Generate anime movie' : 'Backend not connected'}
              </Button>
            </div>
          </div>
        </Card>

        <div className="flex flex-col gap-4">
          <Card>
            <div className="flex items-center justify-between gap-3 mb-3">
              <h3 className="text-[13px] font-semibold text-fg-1">Render settings</h3>
              <Badge status={backendReady ? 'completed' : 'failed'}>{backendReady ? 'API connected' : 'API offline'}</Badge>
            </div>
            {!backendReady && <p className="text-[11px] text-fg-hint mb-3 leading-relaxed">Frontend preview is live. Connect a compatible GPU backend using the VITE_API_URL environment variable to enable generation.</p>}
            <div className="flex flex-col gap-3">
              <Field label="Quality">
                <Select value={quality} onChange={(e) => setQuality(e.target.value as Quality)}>
                  <option value="high">High · maximum quality preset</option>
                  <option value="standard">Standard</option>
                  <option value="draft">Draft · preview</option>
                </Select>
              </Field>
              <Field label="Aspect ratio">
                <div className="rounded-md border border-pink/30 bg-pink/5 px-3 py-2 text-[13px] text-fg-1 flex items-center justify-between">
                  <span>16:9 Landscape</span><Badge status="completed">Locked</Badge>
                </div>
              </Field>
              <Field label="Native generation bucket">
                <div className="rounded-md border border-border-subtle bg-bg-deep px-3 py-2 text-[13px] text-fg-1">
                  832 × 480 <span className="text-fg-hint text-[11px]">· native Wan render</span>
                </div>
              </Field>
              <Field label="Final export">\n                <div className="rounded-md border border-border-subtle bg-bg-deep px-3 py-2 text-[13px] text-fg-1">1920 × 1080 · 16:9 MP4</div>\n              </Field>\n              <Field label="Output frame rate">
                <Select value={fps} onChange={(e) => setFps(Number(e.target.value))}>
                  <option value={24}>24 FPS · cinematic</option>
                  <option value={30}>30 FPS · smoother</option>
                </Select>
              </Field>
            </div>
          </Card>

          <Card>
            <h3 className="text-[13px] font-semibold text-fg-1 mb-2">Visual direction</h3>
            <div className="flex flex-wrap gap-1.5">
              {['Hand-drawn 2D', 'Sakuga-inspired', 'Painted backgrounds', 'Expressive acting', 'Cinematic camera'].map((tag) => (
                <span key={tag} className="rounded-full border border-border-subtle bg-bg-deep px-2.5 py-1 text-[10px] text-fg-2">{tag}</span>
              ))}
            </div>
            <p className="text-[11px] text-fg-hint mt-3 leading-relaxed">
              These are prompt directions, not a guarantee of hand-drawn studio animation. Actual results depend on the installed model, LoRAs and GPU backend.
            </p>
          </Card>

          <Card className="border-blue/20">
            <div className="flex items-center gap-2 text-[12px] font-semibold text-fg-1">
              <Sparkles size={15} className="text-blue" /> Render pipeline
            </div>
            <ol className="mt-3 flex flex-col gap-2 text-[11px] text-fg-2">
              <li>01 · Story decomposition</li>
              <li>02 · Character-conditioned shots</li>
              <li>03 · Wan video generation</li>
              <li>04 · Quality post-processing</li>
              <li>05 · Movie assembly</li>\n              <li>06 · 1080p 16:9 H.264 export</li>
            </ol>
          </Card>
        </div>
      </div>
    </div>
  );
}
