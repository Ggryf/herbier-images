"""Génère les bruitages et musiques du jeu avec Stable Audio Open Small (modèle open source).

Utilisé par .github/workflows/sons.yml. Le modèle est sous « Stability AI Community License »
(gratuit, usage commercial permis sous 1 M$ de revenus annuels) : il faut un jeton Hugging Face
(HF_TOKEN) d'un compte qui a accepté cette licence.
  python tools/sons/generate.py --shard 0 --of 2 --out out
"""
import argparse, json, os, time
import numpy as np
import torch
import soundfile as sf
from einops import rearrange
from stable_audio_tools import get_pretrained_model
from stable_audio_tools.inference.generation import generate_diffusion_cond

ap = argparse.ArgumentParser()
ap.add_argument('--shard', type=int, default=0)
ap.add_argument('--of', type=int, default=1)
ap.add_argument('--out', default='out')
ap.add_argument('--only', default='', help='ids séparés par des virgules (vide = tout)')
ap.add_argument('--seeds', default='', help='graines séparées par des virgules (vide = celles de prompts.json)')
ap.add_argument('--offset', default='', help='numéro de la première variante')
a = ap.parse_args()

cfg = json.load(open(os.path.join(os.path.dirname(__file__), 'prompts.json'), encoding='utf-8'))
only = [x for x in a.only.split(',') if x] or cfg.get('only')
off = int(a.offset) if a.offset else cfg.get('variant_offset', 0)
seeds = [int(x) for x in a.seeds.split(',') if x] or cfg['seeds']
# Chaque (son, graine) est une tâche ; les tâches sont réparties entre les machines
jobs = [(it, v, seed) for it in cfg['items'] if not only or it['id'] in only
        for v, seed in enumerate(seeds, start=off)]
jobs = [j for i, j in enumerate(jobs) if i % a.of == a.shard]
os.makedirs(os.path.join(a.out, 'final'), exist_ok=True)
torch.set_num_threads(os.cpu_count() or 2)

model, mc = get_pretrained_model(cfg['model'])
model = model.to('cpu').eval()
sr, size = mc['sample_rate'], mc['sample_size']
step_len = getattr(model, 'min_input_length', 2048) or 2048

def size_for(seconds):
    """Ne calcule que la durée utile (+ 0,5 s de marge) au lieu des 11 s complètes : bien plus rapide."""
    n = int((seconds + 0.5) * sr)
    return min(size, -(-n // step_len) * step_len)

def trim(x, seconds, music):
    """Coupe le silence final, ajoute un fondu, normalise ; une musique devient une boucle sans couture."""
    n = int(seconds * sr)
    x = x[:, :n]
    if music:
        # Coupe le silence de fin (morceau plus court que prévu) avant de boucler
        w = int(0.05 * sr)
        env = np.array([np.abs(x[:, i:i + w]).mean() for i in range(0, x.shape[1] - w, w)])
        loud = np.where(env > env.max() * 0.08)[0]
        if len(loud):
            x = x[:, :min(x.shape[1], (loud[-1] + 1) * w + int(0.4 * sr))]
        cf = int(0.8 * sr)  # fondu enchaîné fin -> début pour boucler
        fade = np.linspace(0, 1, cf)
        head = x[:, :cf] * fade + x[:, -cf:] * (1 - fade)
        x = np.concatenate([head, x[:, cf:-cf]], axis=1)
    else:
        env = np.abs(x).max(axis=0)
        loud = np.where(env > env.max() * 0.02)[0]
        if len(loud):
            x = x[:, max(0, loud[0] - int(0.005 * sr)):min(x.shape[1], loud[-1] + int(0.05 * sr))]
        f = min(x.shape[1], int(0.04 * sr))
        x[:, -f:] *= np.linspace(1, 0, f)
        x = x.mean(axis=0, keepdims=True)  # mono : plus léger
    peak = np.abs(x).max() or 1
    return x / peak * 0.89

report = []
for it, v, seed in jobs:
    t = time.time()
    torch.manual_seed(seed)
    cond = [{'prompt': it['prompt'], 'seconds_total': it['seconds']}]
    with torch.inference_mode():  # pas de calcul de gradients : beaucoup moins de mémoire
        out = generate_diffusion_cond(model, steps=cfg['steps'], cfg_scale=1.0, conditioning=cond,
                                      sample_size=size_for(it['seconds']), sampler_type='pingpong', device='cpu', seed=seed)
    x = rearrange(out, 'b d n -> d (b n)').to(torch.float32).cpu().numpy()
    x = trim(x, it['seconds'], it['kind'] == 'musique')
    name = f"{it['id']}-{v}"
    ogg = os.path.join(a.out, 'final', name + '.ogg')
    sf.write(ogg, x.T.astype(np.float32), sr, format='OGG', subtype='VORBIS')
    rms = float(np.sqrt((x ** 2).mean()))
    report.append({'name': name, 'seconds': round(x.shape[1] / sr, 2), 'rms': round(rms, 4), 'kb': os.path.getsize(ogg) // 1024})
    print(name, report[-1], f'{time.time() - t:.0f} s', flush=True)
    # Rapport réécrit après chaque son : rien n'est perdu si la machine s'arrête en route
    json.dump(report, open(os.path.join(a.out, 'final', f'rapport-{a.shard}.json'), 'w'), indent=1)
